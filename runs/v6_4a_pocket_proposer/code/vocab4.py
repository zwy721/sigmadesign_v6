"""Index only the two authorized linker caches. No test-dev structure is materialized."""
from base4 import *
from split4 import tagged,write_csv
from collections import Counter,defaultdict
from rdkit import Chem
from rdkit.Chem import Descriptors,rdMolDescriptors as rdmd,rdFingerprintGenerator as gen,Crippen
from sigmadesign6.chemistry import sites
from sigmadesign5 import templates as tpl
import reader,gzip,csv,zlib,pickle,torch,numpy as np
M=2183
def bank4():
    assert sha(PRE/'BARE_REFS.json')=='175ff4921e9f907f7bd5bf67e79488471fb4d0fa2bb4ef659ad83660636003a9'
    assert sha(Path(reader.__file__))=='d4d916f5326caa15698d30a3d709f9b330d1d8cc2921f40dc4d19b7701dd6ae7'
    bk=reader.load_bank(B,PRE)
    assert len(bk.bodies)==M and '920/C1CCCCCCCCC1' not in bk.bodies
    assert all(b['single_only'] and not b['x'][:,9].any() for b in bk.bodies.values())
    return bk
def static(bank,keys):
    owners=[];directions=defaultdict(list);caps=[];base=0;offsets=[]
    for j,k in enumerate(keys):
        b=bank.body(k);m=bank.reference_mol(k)
        offsets.append(base);caps.append([a.GetTotalNumHs() for a in m.GetAtoms()])
        anchors=np.repeat(b['site'].numpy(),np.diff(b['offsets'])).astype(np.int32)
        owners.extend([j]*len(anchors))
        lengths=(b['tip']-b['q'][anchors]).norm(dim=1).numpy()
        assert np.isfinite(lengths).all() and m.GetNumAtoms()==len(b['q'])
        present={d for pat in b['patterns'] for d in pat}
        for d,(bond,l,r) in enumerate(b['codes'].tolist()):
            if bond==1 and d in present and caps[j][anchors[d]]>0:
                directions[l,r].append((d+base,lengths[d]))
        base+=len(anchors)
    # Same reciprocal codes and FP32 length tolerance as tpl.legal_options, including self-pairs.
    matrix=np.zeros((M,M),bool);live=np.zeros(base,bool)
    own=np.asarray(owners,np.int32)
    for a,b in sorted(directions):
        other=directions.get((b,a))
        if not other:continue
        ri=np.array([u for u,v in other]);rd=np.array([v for u,v in other],np.float32)
        for start in range(0,len(directions[a,b]),128):
            block=directions[a,b][start:start+128]
            li=np.array([u for u,v in block]);ld=np.array([v for u,v in block],np.float32)
            p,q=np.nonzero(np.abs(ld[:,None]-rd)<=tpl.LENGTH_TOLERANCE)
            matrix[own[li[p]],own[ri[q]]]=True
            live[li[p]]=True
    assert np.array_equal(matrix.T,matrix)
    g=gen.GetMorganGenerator(radius=2,fpSize=256,includeChirality=False)
    features=[];degrees=[];heavy=[]
    for i,k in enumerate(keys):
        m=bank.reference_mol(k)
        b=bank.body(k)
        a=np.repeat(b['site'].numpy(),np.diff(b['offsets'])).astype(np.int32)
        def degree(pat):
            cnt=Counter(a[d] for d in set(pat) if live[offsets[i]+d])
            return sum(min(caps[i][u],v) for u,v in cnt.items())
        deg=max(map(degree,b['patterns']),default=0)
        assert bool(deg)==bool(matrix[i].any())
        degrees.append(deg)
        n=m.GetNumHeavyAtoms()
        heavy.append(n)
        q=b['q'].float()
        z=[n,Descriptors.MolWt(m),rdmd.CalcNumRings(m),rdmd.CalcNumAromaticRings(m),
           rdmd.CalcNumHBD(m),rdmd.CalcNumHBA(m),rdmd.CalcTPSA(m),Crippen.MolLogP(m),Chem.GetFormalCharge(m),
           float(torch.cdist(q,q).max()),float((q-q.mean(0)).norm(dim=1).max()),
           len({a[d] for d in range(len(a)) if live[offsets[i]+d]}),deg,sum(n for _,_,n,_ in sites(m,set()))]
        features.append([*z,*g.GetFingerprintAsNumPy(m).tolist()])
    v=np.array(features,dtype='f4')
    assert np.isfinite(v).all() and v.shape==(M,270)
    return dict(feat=v,heavy=np.asarray(heavy,np.int64),degree=np.asarray(degrees,np.int64),compatible=matrix)
def tab(part):
    with gzip.open(R/(part+'.csv.gz'),'rt') as f:return list(csv.DictReader(f))
def index(part,tokens,forbid):
    cd=part in ('train','val_select')
    db=reader.connect(B,'cd_linker_bare' if cd else 'geom_linker')
    drop=Counter();freq=Counter();scaffold=Counter();parents=set();items=[];n=0
    def source():
        if cd:
            for x in tab(part):
                r=reader.get_example(db,x['original'],int(x['id']))
                assert (r['id'],r['parent'],r['pocket_sha256'],r['n'],tagged(r['murcko']),r['inchi14'])==(
                    int(x['id']),int(x['parent']),x['pocket'],int(x['n']),x['scaffold'],x['inchi14'])
                yield r
        else:
            split=part.split('_')[1]
            for i,p,st,k,v in db.execute('SELECT id,parent,scaffold,n,payload FROM examples WHERE split=? ORDER BY id',(split,)):
                r=pickle.loads(zlib.decompress(v))
                assert (i,p,st,k,split)==(r['id'],r['parent'],r['murcko'],r['n'],r['split'])
                yield r
    hist=Counter()
    for r in source():
        n+=1
        keys=r['keys'];k=r['n'];hist[k]+=1
        sc=tagged(r['murcko']);ik=r['inchi14']
        reasons=[]
        if k<2:reasons.append('N<2')
        if k>10:reasons.append('N>10')
        if r['quarantined'] or not r['full_hit'] or any(x not in tokens for x in keys):reasons.append('inactive')
        if not(k==len(keys)==len(r['edges'])+1 and not r['x'][:,9].any()):reasons.append('quality')
        if not cd:
            if sc in forbid['scaffold']:reasons.append('excluded_scaffold')
            if ik in forbid['inchi14']:reasons.append('excluded_parent')
        if reasons:
            drop.update(reasons)
            continue
        assert len(ik)==14
        bag=[tokens[t] for t in keys];freq.update(bag);scaffold[sc]+=1;parents.add(ik)
        items.append(dict(id=r['id'],parent=r['parent'],inchi14=ik,scaffold=sc,bag=bag))
    db.close()
    if cd:assert n==len(items),'Unexpected quality exclusion would invalidate frozen split'
    if not items:raise Blocked(part+' empty after filtering')
    return items,freq,set(scaffold),parents,dict(rows=n,raw_N=hist,kept=len(items),removed=n-len(items),drop_rate=1-len(items)/n,
           reasons_nonexclusive=drop,unique_scaffolds=len(scaffold),unique_inchi14=len(parents),N=Counter(len(x['bag']) for x in items))
def run():
    assert not torch.cuda.is_initialized() and assets()==read('INPUT_LOCK.json')
    split=read('POCKET_SPLIT_AUDIT.json')
    assert all(sha(R/n)==h for n,h in split['digests'].items())
    deny={k:set(w) for k,w in read('tmp/deny.json').items()}
    for part in ['val_select','test_dev']:
        for x in tab(part):
            for k in deny:deny[k].add(x[k])
    bank=bank4()
    keys=sorted(bank.bodies);tokens={k:j for j,k in enumerate(keys)}
    nums=static(bank,keys)
    sets={};freq={};sc={};ik={};sizes={}
    for part in ['train','val_select','geom_train','geom_val']:
        if (R/'ERROR.json').exists():raise SystemExit('Other gate stopped')
        sets[part],freq[part],sc[part],ik[part],sizes[part]=index(part,tokens,deny)
        print(part,sizes[part],flush=True)
    order=sorted(range(M),key=lambda j:(-int(nums['heavy'][j]),-freq['train'][j],j))
    rank=np.argsort(order);nums['rank']=rank
    assert np.array_equal(rank[order],np.arange(M))
    train_sc=sc['train']|sc['geom_train'];train_ik=ik['train']|ik['geom_train']
    gf=Counter(x['scaffold'] for x in sets['geom_train'])
    unseen={};digests={}
    for s,xs in sets.items():
        train='train' if s=='val_select' else 'geom_train' if s=='geom_val' else s
        for row in xs:
            row['bag']=' '.join(str(j) for j in sorted(row['bag'],key=rank.__getitem__))
            if s=='geom_train':row['weight']=min(1.,5./gf[row['scaffold']])
            if s=='geom_val':row['unseen_scaffold']=int(row['scaffold'] not in gf)
            if s=='val_select':
                row.update(pocket_unseen=1,parent_unseen=int(row['inchi14'] not in train_ik),double_unseen=int(row['scaffold'] not in train_sc))
        write_csv(s+'_tokens.csv.gz',xs)
        digests[s]=sha(R/(s+'_tokens.csv.gz'))
        if s in ('val_select','geom_val'):
            unseen[s]=dict(unknown_tokens=sum(c for j,c in freq[s].items() if not freq[train][j]),token_total=sum(freq[s].values()),
              type_coverage=len(set(freq[s])&set(freq[train]))/len(freq[s]),labels=len(freq[s]))
    extra={}
    for part in ('val_select','test_dev'):
        xs=tab(part)
        extra[part]={}
        for k,fn in [('pocket_unseen',lambda x:True),('parent_unseen',lambda x:x['inchi14'] not in train_ik),
            ('canonical_parent_unseen',lambda x:x['identity'] not in cd_train_id and x['inchi14'] not in ik['geom_train']),
            ('double_unseen',lambda x:x['scaffold'] not in train_sc)]:
            if k=='canonical_parent_unseen':cd_train_id={x['identity'] for x in tab('train')}
            u=[x for x in xs if fn(x)]
            extra[part][k]=dict(pairs=len(u),pockets=len({x['pocket'] for x in u}),canonical_parents=len({x['identity'] for x in u}))
    nval=sum(x['unseen_scaffold'] for x in sets['geom_val'])
    if not nval:raise Blocked('Empty GEOM unseen-scaffold validation')
    np.savez_compressed(R/'core_static.npz',**nums)
    with np.load(R/'core_static.npz') as buf:assert all(np.array_equal(buf[k],v) for k,v in nums.items())
    vocab=[dict(id=j,key=k,rank=int(rank[j]),heavy=int(nums['heavy'][j]),max_deg=int(nums['degree'][j]),
                **{s:f[j] for s,f in freq.items()}) for j,k in enumerate(keys)]
    write_csv('vocabulary.csv.gz',vocab)
    stats={s:dict(tokens=sum(f.values()),zero=M-len(f),one_to_five=sum(v<=5 for v in f.values()),
                  six_to_50=sum(5<v<=50 for v in f.values()),over_50=sum(v>50 for v in f.values())) for s,f in freq.items()}
    doc=dict(active=M,quarantine='920/C1CCCCCCCCC1',mapping='ID=class except BOS 2183, EOS 2184 maps to class 2183, PAD 2185 ignored',
             sorted_by='-heavy,-CD train count,id',vocabulary_sha=sha(R/'vocabulary.csv.gz'),static_sha=sha(R/'core_static.npz'),
             features='heavy MW rings aromatic_rings HBD HBA TPSA logP formal_charge span_A radius_A available_anchor_atoms max_deg decoratable_directions Morgan256_r2_achiral',
             compatible=dict(shape=[M,M],symmetric=True,ordered=int(nums['compatible'].sum()),diagonal=int(nums['compatible'].trace()),
             max_degree=Counter(nums['degree'].tolist()),length_tolerance_A=tpl.LENGTH_TOLERANCE),frequency=stats,coverage=unseen,
             labels_sha=digests,corpora=sizes,geom_unseen_validation=nval,CD_exposure_against_combined_train=extra,
             K=5,weight_sha=digest([x['weight'] for x in sets['geom_train']]),ge_exclusion='official and held-out InChIKey14 and achiral Murcko union. Both GEOM splits.',
             test_labels='sealed until FINAL_SELECTION')
    write('VOCAB_AUDIT.json',doc)
    print('done',stats,nval,extra,flush=True)
if __name__=='__main__':execute('0-vocabulary',run)
