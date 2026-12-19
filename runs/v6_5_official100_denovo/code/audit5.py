"""CPU-only split provenance. No reference structure is deserialized by generation."""
from common5 import *
from split4 import ids,tagged,protein,L,T,reader,defaultdict
from exposure4 import FIX,ROUTE,lru_cache
import numpy as np
import io,zlib,re
def load_table(part):return gzrows(part)

def exposure(test):
    with gzip.open(L/'library/parents.jsonl.gz') as f:
        allpar={x['graph_id']:x['canonical'] for x in map(json.loads,f)}
    with (T/'pairs.csv').open() as f:
        pair={int(x['id']):(int(x['graph']),x['pocket_sha256']) for x in csv.DictReader(f)}
    @lru_cache(None)
    def identity(g):
        sm=allpar[g];ik,sc=ids(sm)
        return dict(parent=tagged(sm),scaffold=tagged(sc),inchi14=ik)
    def group(index,lookup):
        o={k:set() for k in ('pocket','parent','scaffold','inchi14')}
        for i in index:
            g,h=lookup[i]
            if h:o['pocket'].add(h)
            for a,b in identity(g).items():o[a].add(b)
        return o
    def proposer(xs):
        return {k:{r['identity' if k=='parent' else k] for r in xs} for k in ('pocket','parent','scaffold','inchi14')}
    def geom(xs):
        return {k:{r[k] for r in xs} for k in ('scaffold','inchi14')}
    def statuses(x,domain=None,ge=False,complete=True):
        y={}
        for k in ('pocket','parent','scaffold','inchi14'):
            if ge and k=='pocket':y[k]='not_applicable';continue
            if domain is None:y[k]='unknown';continue
            if ge and k=='parent':
                y[k]='unknown' if x['inchi14'] in domain['inchi14'] else 'clean'
                continue
            value=x['identity' if k=='parent' else k]
            y[k]='exposed' if value in domain[k] else 'clean' if complete else 'unknown'
        return y
    # C0 actual draws from all three stages, plus identifiable historical dev use.
    logs=read(ROUTE/'LINEAGE.json')['stages']
    ix=set();trace={}
    for phase in ('original','template','edge'):
        stage=logs[phase];seen=[]
        for name,h in stage['logs'].items():
            path=V/name
            assert sha(path)==h
            with path.open() as f:
                for x in map(json.loads,f):
                    if x.get('updated',True):seen.extend(x.get('inputs',x)['ids'])
        assert len(seen)==stage['visits']
        ix.update(seen)
        trace[phase]=dict(visits=len(seen),unique=len(set(seen)),sha=digest(seen))
    meta=reader.connect(FIX,'frames')
    hashes=dict(meta.execute('select id,psha from frames'))
    meta.close()
    ledger=L/'replay_inputs/library_r1/pairs.jsonl.gz'
    with gzip.open(ledger) as f:lookup={r['pair_id']:(r['graph_id'],hashes.get(r['pair_id'])) for r in map(json.loads,f)}
    assert all(lookup[i]==v for i,v in pair.items())
    c0=group(ix,lookup)
    missing=sum(not lookup[i][1] for i in ix)
    cfg=read(LINK/'CONFIG.json')
    cd=reader.connect(B,'cd_linker_bare');ge=reader.connect(B,'geom_linker')
    cx=reader.sample_index(cd,'train');gx=reader.sample_index(ge,'train')
    assert [x[0] for x in reader.sample_index(cd,'val')]==cfg['validation_ids']['c']
    w=np.array([x[3] for x in gx]);cdf=np.cumsum(w)/w.sum()
    sampled=defaultdict(set)
    for phase,name,last in ((1,'v6_2c_linker_c1',21000),(2,'v6_2d_linker_c1b',16000)):
        rng=np.random.default_rng(20261217+phase)
        k=0 if phase==1 else 7
        drops=0
        with (CACHE/name/'training.jsonl').open() as f:
            for step in range(1,last+1):
                v=json.loads(next(f));ii=rng.integers(len(cx),size=k)
                drops+=int((rng.random(k)<.05).sum())
                assert (v['step'],v['stage'],v['cd_drops'])==(step,phase,drops)
                sampled['cd'].update(cx[j][0] for j in ii)
                sampled['ge'].update(gx[j][0] for j in np.searchsorted(cdf,rng.random(8-k)))
                rng.random(8);rng.random(8)
        trace[name]=dict(through_step=last,matched_cumulative_drops=drops)
    with (ARM/'train_A.jsonl').open() as f:
        for step,row in enumerate(map(json.loads,f),1):
            assert step==row['step']
            sampled['arm'].update(row['ids'])
    assert step==20000
    assert sha(B/'cd_coverage.csv')=='02651624591d31cfb7d5e60d41be2745e2b14e08d92ec4a63b0d9b3cde66818e'
    with (B/'cd_coverage.csv').open() as f:
        deco_val={int(x['id']) for x in csv.DictReader(f) if x['split']=='val' and int(x['deco'])}
    def ge_meta(part,selection):
        for i in sorted(selection):
            t=reader.get_example(ge,part,int(i))
            yield dict(scaffold=tagged(t['murcko']),inchi14=t['inchi14'])
    gtrain=geom(ge_meta('train',sampled['ge']))
    gval=geom(ge_meta('val',cfg['validation_ids']['g']))
    cd.close();ge.close()
    pools={'SigmaDock_train':None,'SigmaDock_selection':None,'C0_train':c0,'C0_selection':None,
      'C1b_CD_train':group(sampled['cd'],pair),'C1b_GEOM_train':gtrain,
      'C1b_CD_selection':group(cfg['validation_ids']['c'],pair),'C1b_GEOM_selection':gval,
      'Deco_ArmA_train':group(sampled['arm'],pair),'Deco_ArmA_selection':group(deco_val,pair),
      'Proposer_CD_train':proposer(load_table('train')),'Proposer_GEOM_train':geom(load_table('geom_train_tokens')),
      'Proposer_CD_selection':proposer(load_table('val_select')),'Proposer_GEOM_selection':geom(load_table('geom_val_tokens')),
      'template_CD_candidate_inventory':group(pair,pair),'template_CD_donors':None,'template_GEOM_donors':None,'preexisting_protocol_selection':None}

    with gzip.open(ledger) as f:
        targets={r['pair_id']:protein(r['pocket']) for r in map(json.loads,f)}
    for name,indices in [('C0_train',ix),('C1b_CD_train',sampled['cd']),('C1b_CD_selection',cfg['validation_ids']['c']),
                         ('Deco_ArmA_train',sampled['arm']),('Deco_ArmA_selection',deco_val)]:
        for j,k in enumerate(('target','pdb')):pools[name][k]={targets[q][j] for q in indices}
    for phase,part in [('train','train'),('selection','val_select')]:
        vals=gzrows(part)
        for k in ('target','pdb'):pools['Proposer_CD_'+phase][k]={x[k] for x in vals}
    keys=('pocket','parent','inchi14','scaffold','target','pdb')
    def flags(x,d,name):
        a=statuses(x,d,'GEOM' in name,True)
        if name=='C0_train' and missing and a['pocket']=='clean':a['pocket']='unknown'
        for k in ('target','pdb'):
            a[k]=('exposed' if x[k] in d[k] else 'clean') if d and k in d else ('not_applicable' if 'GEOM' in name else 'unknown')
        return a
    audited=[]
    train=[k for k in pools if k.endswith('_train') and k!='SigmaDock_train']
    known=[k for k,d in pools.items() if k.endswith('_selection') and d]
    for x in test:
        rows={k:flags(x,d,k) for k,d in pools.items()}
        def clean(names):
            return all(rows[n][k]=='clean' for n in names for k in ('parent','inchi14','scaffold'))
        for n in ('Proposer_CD_train','Proposer_GEOM_train'):
            for k in ('pocket','parent','inchi14'):
                assert rows[n][k] in ('clean','not_applicable'),(x['id'],n,k,'leakage')
        audited.append(dict(**x,components=rows,strict=clean(train),strict_including_known_selection=clean(train+known)))
    summary={k:{dim:Counter(row['components'][k][dim] for row in audited) for dim in keys} for k in pools}
    groups={'all':list(range(100))}
    for label in ['missing23','multi73','single4']:
        groups[label]=[x['id'] for x in audited if x['historical']==label]
    for label in ['strict','strict_including_known_selection']:
        groups[label]=[x['id'] for x in audited if x[label]]
    assert [len(groups[k]) for k in ('multi73','single4','missing23')]==[73,4,23]
    assert trace==oldread('EXPOSURE_AUDIT.json')['logs']
    doc=dict(test_n=100,groups=groups,training_dimensions=['parent','inchi14','scaffold'],required_training=train,known_selection=known,
        scope={'4a-B':['Proposer_CD_train','Proposer_GEOM_train'],'R1_CD_Reg':['Proposer_CD_train']},
        definitions='parent = identity = SHA256 canonical stereo SMILES. Nonmatch on GEOM InChIKey14 rules out exact identity. Murcko without stereo incl empty, SHA256. Target = first two path fields. PDB = receptor stem. Training affiliation independent of pocket dropout.',
        limitations=oldread('EXPOSURE_AUDIT.json')['limitations'][:3],logs=trace,C0_missing_pocket_ids=missing,
        visits_unique={k:len(v) for k,v in sampled.items()},summary=summary,per_pocket=audited)
    write('EXPOSURE_OFFICIAL100.json',doc)
    state('0-audit',f"提议器训练重合检查通过，旧后端与提议器训练均严格双未见 {len(groups['strict'])} 例")

def audit():
    import torch
    from sigmadesign5.connection_data import read_pocket
    from sigmadesign5.official_data import pack_pocket
    from vocab4 import bank4
    bank=bank4()
    torch.set_num_threads(1);torch.manual_seed(20261218)
    db=reader.connect(DB,'official')
    hist=reader.connect(ADD.parent,ADD.stem)
    accepted=dict(db.execute("select id,json_extract(record,'$.inputs.pocket_sha256') from examples where ok=1"))
    assert len(accepted)==76
    # Only checksum fields from the v5 plan are used. Never load coordinates or edges.
    data=IDX.read_bytes()
    fields=[re.findall(rb'"'+k+rb'"\s*:\s*"([0-9a-f]{64})"',data) for k in (b'psha',b'digest')]
    assert list(map(len,fields))==[100,100]
    rows=[];test=[];verified=[];pack={}
    def load(b):return torch.load(io.BytesIO(zlib.decompress(b)),weights_only=True,map_location='cpu')
    def identical(a,b):
        assert type(a)==type(b)
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:identical(a[k],b[k])
        elif isinstance(a,(tuple,list)):
            for x,y in zip(a,b,strict=True):identical(x,y)
        elif torch.is_tensor(a):
            assert a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
            assert a.contiguous().numpy().tobytes()==b.contiguous().numpy().tobytes()
        else:assert a==b
    items=panel()
    for i in sorted(range(100),key=lambda i:i not in accepted):
        r=items[i];p=RAW/r['pocket'];lig=RAW/r['ligand']
        h=sha(p);ld=sha(lig)
        assert h==fields[0][i].decode() and ld==fields[1][i].decode() and h not in pack
        old=db.execute('select payload from pockets where sha=?',(h,)).fetchone()
        extra=hist.execute('select payload from pockets where sha=?',(h,)).fetchone()
        if i in accepted:
            assert h==accepted[i] and old
            pk=load(old[0])
            identical(load(pack_pocket(*read_pocket(p,h))),pk)
            verified.append(i);src='official.sqlite'
        else:
            assert len(verified)>=3 and not old
            pk=load(extra[0]) if extra else load(pack_pocket(*read_pocket(p,h)))
            src='additional_pockets.sqlite' if extra else 'frozen_read_pocket'
        assert set(pk)=={'graph','element','residue_names','atom_ids','frame'}
        g=pk['graph']
        assert torch.isfinite(g['pos']).all() and g['pos'].shape==(len(pk['element']),3)
        assert len(pk['element'])==len(pk['atom_ids'])==len(g['node_entity'])==len(g['mask'])
        assert set(g['node_entity'].tolist())=={4,5}
        pack[h]={k:pk[k] for k in ('graph','element','frame')}
        target,pdb=protein(r['pocket'])
        ik,sc=ids(r['canonical'])
        assert tagged(sc or '<acyclic>')[:24]==r['scaffold']
        bucket='missing23' if r['supported']=='0' else 'multi73' if r['OFFICIAL_ALL_MULTI']=='1' else 'single4'
        test.append(dict(id=i,pocket=h,identity=tagged(r['canonical']),inchi14=ik,scaffold=tagged(sc),target=target,pdb=pdb,historical=bucket))
        rows.append(dict(id=i,pocket=h,ligand_sha=ld,source=src,real=int((g['node_entity']==4).sum()),nodes=len(g['pos']),pdb=pdb,target=target))
    db.close();hist.close()
    assert len(pack)==100 and len(verified)==76
    rows.sort(key=lambda x:x['id']);test.sort(key=lambda x:x['id'])
    torch.save(pack,EXT/'proteins.pt')
    write('OFFICIAL100_POCKETS_AUDIT.json',dict(n=100,unique=len(pack),sources=Counter(x['source'] for x in rows),
        graph_and_frame_bitwise_equal=verified,max_abs_diff=0.0,library_size=len(bank.bodies),quarantine='920/C1CCCCCCCCC1',
        source_fields=['graph','element','frame'],records=rows,cache_sha=sha(EXT/'proteins.pt')))
    state('0-audit','100 口袋和原生文件摘要已核对，76 份原图重建逐位一致。开始独立暴露审计')
    exposure(test)
    # Generation processes get this projection only.
    write('SLOTS.json',dict(pockets=[dict(id=x['id'],pocket=x['pocket']) for x in rows],seeds=SEEDS))
if __name__=='__main__':execute('0-audit',audit)
