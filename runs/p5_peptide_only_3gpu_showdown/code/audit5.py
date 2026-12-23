"""Full 20-process chain census, P3 identity rules and split isolation before CUDA."""
import safety as s
from safety import *
import audit_p3 as a
import torch,random,multiprocessing as mp
from collections import Counter
from rdkit import RDLogger
PF=D/'ProtFrag'
SHORT="CPSea_short"
SHORT_SEED=642041

def lengths(v):
    i,k,rec,lig,n=v
    p=PF/'pdbs'/(k+'.pdb')
    # Count distinct ATOM residues instead of assuming that the name spans the observed chain.
    with p.open('rb') as handle:
        data=handle.read().split(b'ENDMDL',1)[0]
    ch=ord(lig)
    residues={l[22:27] for l in data.splitlines() if l.startswith(b'ATOM  ') and l[21]==ch and l[16] in (32,65)}
    return len(residues)

def candidate(v):
    i,k,pr,lig,_=v
    try:
        r=a.identity((i,('train',[k,'ProtFrag',str(PF/'pdbs'/(k+'.pdb')),pr,lig,None,None])))
        r['pdb']=k[3:7].lower()
        return r
    except (Boundary,FloatingPointError,OSError):raise
    except Stop as e:
        if str(e).startswith(('incomplete deny key','empty receptor key')):return dict(id=k,drop='empty_chain_or_pocket')
        raise

def census(pool):
    roster=[]
    text=PF/'all.txt'
    for i,line in enumerate(text.read_text().splitlines()):
        k,pr,lig,_=line.split()
        m=re.fullmatch(r'pdb([A-Za-z0-9]{4})_(\d+)_(\d+)',k)
        check(m and len(lig)==1 and (pr,lig)==('R','L'),'ProtFrag id '+k)
        roster.append((i,k,pr,lig,int(m[3])-int(m[2])+1))
    check(len(roster)==70498,'ProtFrag count')
    unique=list({r[1]:r for r in roster}.values())
    nominal=Counter(v[-1] for v in roster)
    status('LENGTH_INDEX',nominal=nominal,unique=len(unique))
    counts=[]
    for n in pool.imap(lengths,unique,chunksize=32):
        counts.append(n)
        if len(counts)%10000==0:status('LENGTH_SCAN',done=len(counts))
    lookup={v[1]:n for v,n in zip(unique,counts,strict=True)}
    observed=Counter(lookup[v[1]] for v in roster)
    mismatches=sum(v[-1]!=lookup[v[1]] for v in roster)
    # Resolve incomplete records and end-index discrepancies via P0 residue extraction.
    raw=[v for v,n in zip(unique,counts,strict=True) if 4<=n<=12 or n!=v[-1]]
    random.Random(SHORT_SEED).shuffle(raw)
    status('LENGTHS',actual=observed,inconsistent=mismatches,inspect=len(raw))
    return raw,dict(manifest_sha256=sha(text),records=len(roster),unique=len(unique),
        inclusive_name_lengths=dict(sorted(nominal.items())),chain_lengths=dict(sorted(observed.items())),
        mismatches=mismatches,eligible_length=sum(observed[i] for i in range(4,13)))


import numpy as np
from samples import res,name,records,group,letters,residue_map,AA,CAP,coord
from scipy.spatial import cKDTree
from collections import defaultdict
CHEM=['ALA VAL LEU ILE MET CYS','SER THR ASN GLN SEP','LYS ARG HIS M3L','ASP GLU','PHE TYR TRP','PRO HYP','GLY']
CLASS={n:i for i,ns in enumerate(CHEM) for n in ns.split()}
CACHE5=W/'pep_cache_4_12'

def annotate(r,x):
    """Add categorical identities and protein-only features. Never use native ligand distances for attention."""
    _,src,path,pr,li,_,_=r['entry']
    fixed(Path(path),r['sha256'])
    atoms=records(Path(path).read_text())
    ls=[v for v in atoms if v[21]==li and res(v) in AA.keys()|CAP]
    prot=[v for v in atoms if v[21] in pr and res(v) in AA]
    near=cKDTree(coord(ls)).query(coord(prot))[0]<=10.
    ids={group(v) for v,flag in zip(prot,near) if flag}
    ps=[v for v in prot if group(v) in ids]
    g=x.graph
    check(len(ls)==x.N and x.P==len(ps) and x.key==r['id'] and x.aa==r['aa'],'peptide identity')
    check(np.max(abs(coord(ls)-x.xyz))<1e-4,'ligand order')
    check(np.max(abs((g.ref_pos[:x.P].double()@x.axes.T+x.origin).numpy()-coord(ps)))<1e-4,'protein order')
    chains=defaultdict(dict)
    for v in prot:
        seq=chains[v[21]]
        seq.setdefault(group(v),len(seq))
    tree=cKDTree(coord(ps))
    features=np.zeros((len(g.x),10),np.float32)
    for j,v in enumerate(ps):
        seq=chains[v[21]]
        features[j,CLASS[res(v)]]=1.
        features[j,9]=seq[group(v)]/max(len(seq)-1,1)
    for i,scale in enumerate((6.,10.)):
        features[:x.P,7+i]=(tree.query_ball_point(tree.data,scale,return_length=True)-1)/(4*np.pi*scale**3/3)
    g.p5_phys=torch.from_numpy(features)
    keys=letters(residue_map(ls)); pos={k:i for i,k in enumerate(keys)}
    f=g.frag_idx_map[x.P:x.P+x.N]
    check((g.node_entity[x.P:x.P+x.N]<=1).all() and g.mask[x.P:x.P+x.N].all() and
          torch.equal(f.unique(),torch.arange(g.frag_idx_map.max()+1)),'real atom mask')
    desc=[]
    for fid in range(int(f.max())+1):
        sub=(f==fid).nonzero().flatten().tolist()
        aa=[j for j in sub if group(ls[j]) in pos]
        carbon=[j for j in aa if name(ls[j])=='C']
        ca=[j for j in aa if name(ls[j])=='CA']
        if carbon and any(u in carbon and v in sub for u,v in x.ix['CN']):role,j=0,carbon[0]
        elif ca:role,j=1,ca[0]
        elif not aa or all(name(ls[j]) in ('N','C','O','OXT') for j in aa):role,j=3,sub[0]
        else:role,j=2,aa[0]
        idx=pos.get(group(ls[j]),0 if j<next(i for i,l in enumerate(ls) if group(l) in pos) else len(keys)-1)
        desc.append([role,idx,x.aa])
    g.p5_frag=torch.tensor(desc,dtype=torch.long)
    g.p5_nf=torch.tensor([len(desc)])
    return x

def enrich(r):
    key=r['id']
    if r['entry'][1]=='ProtFrag':
        b=a.build(r)
        if 'drop' in b:return b
        src=a.graph_path(r)
    else:
        b=r['graph']
        src=P3W/b['path']
        check(b['source']==r['sha256'] and b['path'].split('/')[0] in ('train','val'),'P3 source')
    fixed(src,b['sha256'])
    x=annotate(r,torch.load(src,map_location='cpu',weights_only=False))
    check(not x.ix['ring_cuts'] and not x.ix['closure'] and not b['rings'] and b['roundtrip']<1e-4,'B+ linear')
    dst=CACHE5/(key+'.pt')
    tmp=dst.with_suffix('.part')
    torch.save(x,tmp);tmp.replace(dst)
    if src.parent==W/'audit_graphs':src.unlink()
    return dict(b,path=str(dst.relative_to(W)),sha256=sha(dst),origin=r['entry'][1],source=r['sha256'],
                edges=x.graph.edge_index.shape[1],nodes=len(x.graph.x),pdb=r['pdb'],sequence=r['sequence'],pocket=r['pocket'])

def plan(keys,meta):
    import bisect
    bins=[[k for k in keys if lo<=meta[k]['aa']<=hi] for lo,hi in a.BINS]
    cumul=[list(itertools.accumulate(3 if meta[k]['origin']=='pepbench' else 1 for k in sub)) for sub in bins]
    rng=random.Random(SEED5)
    stream=[];seen=Counter()
    for _ in range(3200):
        types=[0]*10+[1]*14+[2]*16
        rng.shuffle(types)
        for j in range(0,40,8):
            batch=[]
            for h in types[j:j+8]:
                c=cumul[h]
                k=bins[h][bisect.bisect_right(c,rng.randrange(c[-1]))]
                seen[str(h)+'_'+meta[k]['origin']]+=1
                batch.append(k)
            stream.append(batch)
    check(len(stream)==16000,'stream length')
    write(W/'stream.json',stream)
    return dict(groups=a.BINS,training_counts=[dict(Counter(meta[k]['origin'] for k in b)) for b in bins],
                observed=dict(seen),weights=[.25,.35,.40],source_weights=dict(pepbench=3,ProtFrag=1),
                windows='10/14/16 examples per 5 updates; seeded random order; weighted sampling with replacement',
                unique_drawn=len(set(itertools.chain.from_iterable(stream))),digest=sha(W/'stream.json'))

def bootstrap():
    for root,h in [(O,'c05e1bfc7174bf549b8516e4ff63916828a53891a2647723364408152dfd5076'),
          (I,'881cce99f6bb7957740d7911710343bd7b1d7382648ad612b7a95458fa5e6caa'),
          (P2,'b7ba839e2bf12fe2ac10b4697db34f230d6942a39f76f03d56b1c9a28809043e'),
          (H,'759b4e92e84008ee84389834999b168ac6f31ae7cc5bbded6d871ea06a3bab3d'),(P3,P3HASH),(P4,P4HASH)]:
        mf=root/'ARTIFACTS.sha256'
        fixed(mf,h)
        for line in mf.read_text().splitlines():
            hh,f=line.split()
            if f.startswith('code/') or f=='CONFIG.json' and root!=P4:fixed(root/f,hh)
    fixed(U1,SHA)
    fixed(T,'e1caed968c2cd2d651c1912751474e5a1ee2b03a1100a4e9eeefcbf332936297')
    shutil.copytree(CACHE71/'igso_cache',W/'igso',dirs_exist_ok=True)
    for folder in [CACHE5,W/'blind',W/'audit_graphs',*(work(arm) for arm in ARMS)]:folder.mkdir(exist_ok=True)

def audit():
    start=time.time()
    s.PHASE='audit'
    check(not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU audit')
    hook=test_boundary()
    torch.set_num_threads(1);RDLogger.DisableLog('rdApp.warning')
    bootstrap()
    old=read(archived('SPLIT_AUDIT.json'));p4=read(archive4('SPLIT_AUDIT.json'))
    for p,h in [('sets.json',old['set_digest']),('graphs.json',old['graph_digest'])]:fixed(P3W/p,h)
    sets,graphs=[read(P3W/name) for name in ('sets.json','graphs.json')]
    pb=sets['train'];sel=sets[a.VAL]
    check(len(pb)==2485 and [sum(lo<=graphs[k]['aa']<=hi for k in sel) for lo,hi in a.BINS]==[8]*3,'P3 lists')
    want=set(pb)
    entries=[(i,v) for i,v in enumerate(a.registry()) if v[0]!='train' or v[1][0] in want]
    with mp.get_context('fork').Pool(20) as pool:
        raw,cnt=census(pool)
        cross=pool.map(a.identity,entries,chunksize=6)
        held=[r for r in cross if r['part']!='train']
        check(len(held)==310,'full external deny list')
        byid={r['id']:r for r in cross}
        keep=[byid[k] for k in pb];val=[byid[k] for k in sel]
        for r in keep+val:r['graph']=graphs[r['id']]
        denied=a.values(held)
        check(not any(a.overlap(a.values(keep),denied).values()),'P3 leakage')
        rows=a.parallel(pool,candidate,raw,'IDENTITIES')
        drops=Counter();reasons=Counter();clean=[]
        for r in rows:
            if 'drop' in r:drops[r['drop']]+=1;continue
            if not 4<=r['aa']<=12:drops['length']+=1;continue
            hits=a.blockers(r,denied)
            if hits:drops['leakage']+=1;reasons.update(hits);continue
            clean.append(r)
        selected=keep+val+clean
        built=a.parallel(pool,enrich,selected,'GRAPHS')
    meta={};prot=[]
    for r,b in zip(selected,built,strict=True):
        if 'drop' in b:
            check(r['entry'][1]=='ProtFrag','lost P3 row')
            drops[b['drop']]+=1
        else:
            check(r['id'] not in meta,'cache duplicate')
            meta[r['id']]=b
            if r['entry'][1]=='ProtFrag':prot.append(r)
    check(sum(drops.values())+len(prot)==len(raw),'ProtFrag partition')
    train=keep+prot
    keys=a.values(train)
    overlaps={g:a.overlap(keys,a.values([r for r in held if r['part']==g])) for g in ['valid',a.LN,a.NC,'CPSea']}
    overlaps[a.VAL]=a.overlap(keys,a.values(val))
    check(not any(any(v.values()) for v in overlaps.values()),'training leakage')
    panels={k:sets[k] for k in [a.PEP,a.LN,a.NC,a.CP]}
    panels[SHORT]=[r['id'] for r in held if r['part']=='CPSea' and 5<=r['aa']<=9]
    check([len(q) for q in panels.values()]==[17,48,3,20,19] and panels[SHORT]==p4['panels'][SHORT],'blind splits')
    cases=[]
    for lo,hi in a.BINS:
        sub=[k for k in sets[a.LN] if lo<=byid[k]['aa']<=hi]
        panels[f'LNR_{lo}_{hi}']=sub
        cases.append(sub[0])
    check([len(panels[k]) for k in ['LNR_4_6','LNR_7_9','LNR_10_12']]==[21,12,15],'LNR strata')
    blind={k:byid[k] for group in panels.values() for k in group}
    check(not set(meta).intersection(blind),'blind overlap')
    write(W/'blind/records.json',blind)
    ids=[r['id'] for r in train]
    splits=dict(train=ids,pep_val_select=sel)
    write(W/'sets.json',splits);write(W/'graphs.json',meta)
    def size(k):
        g=meta[k];return (g['p']+g['n'],g['edges'],k)
    worst=sorted(ids,key=size,reverse=True)[:8]
    top_edges=sorted(ids,key=lambda k:(meta[k]['edges'],size(k)),reverse=True)[:8]
    long=sorted([k for k in ids if meta[k]['aa']==12],key=size)
    cnt.update(inspected=len(raw),drops=dict(drops),overlapping_reasons=dict(reasons),passed=len(prot))
    check(not torch.cuda.is_initialized(),'CUDA before gate')
    doc=dict(passed=True,workers=20,device='CPU',official_access=False,hook_denials=hook,seed=SEED5,
        P3_manifest=P3HASH,P4_manifest=P4HASH,ProtFrag=cnt,PepBench_training=len(pb),
        counts={k:len(v) for k,v in dict(**splits,**panels).items()},lengths=dict(Counter(r['aa'] for r in train)),
        validation=sel,intersections=overlaps,pocket=old['pocket'],sequence=old['sequence'],CPSea_id=old['CPSea_id'],
        external_counts=dict(Counter(r['part'] for r in held)),sampling=plan(ids,meta),
        train_unique={k:len(v) for k,v in keys.items()},max_roundtrip_A=max(g['roundtrip'] for g in meta.values()),
        train_cyclic=0,cases=cases,panels=panels,unique_blind=len(blind),stress=dict(atoms=worst,edges=top_edges,
            long=long[len(long)//2:len(long)//2+8]),train_digest=digest(ids),
        set_digest=sha(W/'sets.json'),graph_digest=sha(W/'graphs.json'),blind_digest=sha(W/'blind/records.json'),
        start=start,elapsed_seconds=time.time()-start)
    write('SPLIT_AUDIT.json',doc)
    status('CPU_PASS',counts=doc['counts'],ProtFrag=cnt)
if __name__=='__main__':guard(audit)
