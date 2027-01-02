"""Only projected internal metrics, static chemistry, locked poses and frozen probabilities."""
from runtime_s1a import *
from dataset import nodes
from functools import lru_cache
from scipy.spatial.transform import Rotation
import copy
def cpu_engine(rs):
    e=sm.Sampler.__new__(sm.Sampler)
    e.src=Dev({r.pocket for r in rs.values()})
    e.sol=e.src.sol
    z,_=sm.runtime()
    e.z=z
    z.c.layouts=z.c.m2=e.sol.layouts
    z.c.refs=e.sol.bank.refs
    return e
def inputs(e,r,kind):
    name='editor' if kind=='editor' else 'probs'
    p=TMP/'heads/0'/r.key/(name+'.npy')
    fixed(p,read(TMP/'heads_done.json')['records'][r.key][kind])
    return np.load(p,allow_pickle=False)
def unit(a):
    n=np.linalg.norm(a)
    check(n>1e-6,'zero axis')
    return a/n
def angles(a):
    return Rotation.from_rotvec(np.arange(12)[:,None]*np.pi/6*unit(a)[None]).as_matrix().astype('f')
def contacts(X,Z,P,prot):
    d=(X[:,None]-P[None]).norm(dim=-1)
    ns=torch.tensor([7,8,9,16])
    polar=torch.isin(Z.long(),ns)[:,None]&torch.isin(prot.long(),ns)[None]
    return int((d<=4.5).any(0).sum()),int((polar&(d<=3.5)).sum())
def final_contacts(s,pk,files):
    if 'full' not in files:return None,None
    f=pk['frame']
    mol=Chem.Mol((TMP/files['full']['path']).read_bytes())
    X=(torch.from_numpy(mol.GetConformer().GetPositions())-f['origin'].double())@f['axes'].double()
    return contacts(X.float(),torch.tensor(sm.force6.elements(mol)),s.pk.xyz,s.prot_z)
def old_contacts(r,s,pk):
    if not r.world_sha256:return None,None
    return final_contacts(s,pk,{'full':dict(path=str(Path(r.picked)/'DI.rdmol'))})
def cost(q):
    return q['pre_clash_pairs'],q['pre_score']
def geo(q):
    return q['delta_occ_45']+2*q['delta_polar_35']-5*q['pre_E90_prot']
def score_set(e,s,x,i,ts,rots,base):
    """Batch all torsions using the intended link graph. Same radii and hop masks as m33c.risk."""
    src=e.src
    sizes=[len(src.q[c]) for c in x.bag]
    offsets=np.r_[0,np.cumsum(sizes)]
    ms=[src.sol.bank.reference_mol(src.keys[c]) for c in x.bag]
    mol=ms[0]
    for m in ms[1:]:mol=Chem.CombineMols(mol,m)
    mol=Chem.RWMol(mol)
    for j,a,k,b,*_ in x.edges:mol.AddBond(int(offsets[j]+a),int(offsets[k]+b),Chem.BondType.SINGLE)
    z=torch.tensor(sm.force6.elements(mol))
    rad=torch.from_numpy(mech.vdw(z))
    a,b=torch.triu_indices(len(z),len(z),1)
    hop=torch.from_numpy(Chem.GetDistanceMatrix(mol,force=True).copy())[a,b]
    X=torch.tensor(np.concatenate(src.xyz(x)),dtype=torch.float32)[None].repeat(len(ts),1,1)
    X[:,offsets[i]:offsets[i+1]]=torch.from_numpy(src.q[x.bag[i]]@rots.transpose(0,2,1)+ts[:,None])
    P=s.pk.xyz
    d=(X[:,:,None]-P[None,None]).norm(dim=-1)
    rp=rad[:,None]+s.vp[None]
    pairs=(d<.78*rp).sum((1,2))
    ep=(.9*rp-d).relu().square().sum((1,2))
    L=(X[:,a]-X[:,b]).norm(dim=2)
    rl=rad[a]+rad[b]
    pairs+=(((hop==3)&(L<.75*rl))|((hop>=4)&(L<.80*rl))).sum(1)
    polar=torch.tensor([7,8,9,16])
    pol=torch.isin(z.long(),polar)[:,None]&torch.isin(s.prot_z.long(),polar)[None]
    oc=(d<=4.5).any(1).sum(1)
    pc=((d<=3.5)&pol).sum((1,2))
    # Native src.physical: local Bondi E90 and 1.80 A cross-fragment overlap excluding intended bonds.
    mask=(a>=offsets[i])&(a<offsets[i+1])
    mask^=(b>=offsets[i])&(b<offsets[i+1])
    over=(1.8-L[:,mask&(hop>1)]).relu().square().sum(1)
    local_r=torch.from_numpy(src.r[x.bag[i]])
    local=(.9*(local_r[:,None]+s.rp[None])-d[:,offsets[i]:offsets[i+1]]).relu().square().sum((1,2))
    near=(X[:,offsets[i]:offsets[i+1],None]-s.p[None,None]).norm(dim=-1).amin((1,2))
    radial=(torch.tensor(ts,dtype=torch.float32)-s.center).norm(dim=1)
    guard=(near<=5)&(radial<=s.radius+1)
    out=[]
    for j in range(len(ts)):
        q=dict(pre_clash_pairs=int(pairs[j]),pre_E90_prot=float(ep[j]),pre_local_E90=float(local[j]),intra_over=float(over[j]),
            pre_score=float(local[j]+over[j]),within_pocket_guard=int(guard[j]),delta_occ_45=int(oc[j])-base[0],
            delta_polar_35=int(pc[j])-base[1],torsion=int(j*30),T=ts[j].tolist(),R=rots[j].tolist())
        q['geometry_score']=geo(q)
        out.append(q)
    return out
def feasible(e,bag):return e.sol.check(bag,25000,verify_layout=True)['status']=='feasible'
def replace(e,r,s,x,base,mode):
    if mode=='A':
        f=max(r.fragments,key=lambda f:(f['fail'],f['pairs'],f['energy'],-f['frag_idx']))
        origin='internal'
    else:
        small=[f for f in r.fragments if f['size']<=8]
        port=next((a for a in r.ports if r.fragments[a['i']]['size']<=8),None)
        f=r.fragments[port['i']] if port else max(small,key=lambda f:(f['near'],-f['frag_idx']))
        origin='true_port' if port else 'farthest'
    i=f['frag_idx']
    d=f['degree']
    p=inputs(e,r,'editor')[i]
    orig=score_set(e,s,x,i,x.T[i:i+1],x.rot[i:i+1],base)[0]
    check(orig['pre_clash_pairs']==int(r.clash_pairs),'baseline clash reproduction')
    pool=[]
    for c in np.argsort(-p,kind='stable').tolist():
        if c==r.bag[i] or e.src.deg[c]<d:continue
        dh=len(e.src.q[c])-f['size']
        if mode=='A':
            if dh>(-1 if f['size']>=4 else 1):continue
        elif dh<2 or dh>7:continue
        if not feasible(e,r.bag[:i]+[c]+r.bag[i+1:]):continue
        if d and not len(e.src.directions(c,d)):continue
        y=e.src.substitute(x,i,c)
        ts,rots=y.T[i:i+1],y.rot[i:i+1]
        if d==1:
            _,j,a,b,_=nodes(y.edges,len(y.bag))[i][0]
            xyz=e.src.xyz(y)
            pivot=xyz[i][a]
            spin=angles(xyz[j][b]-pivot)
            ts=pivot+(spin@(y.T[i]-pivot))
            rots=spin@y.rot[i]
        trials=score_set(e,s,y,i,ts,rots,base)
        if mode=='A':
            best=min(trials,key=lambda q:(q['pre_score'],q['pre_clash_pairs'],q['torsion']))
        else:
            best=min(trials,key=lambda q:(not q['within_pocket_guard'],q['pre_clash_pairs'],q['pre_score'],-geo(q),q['torsion']))
        pool.append(dict(best,core=c,prob=float(p[c]),heavy_delta=dh))
        if len(pool)==(16 if mode=='A' else 40):break
    if mode=='A':
        subset=[q for q in pool if q['pre_score']<orig['pre_score']]
        ranked=sorted(subset,key=lambda q:(*cost(q),-q['prob'])) if subset else sorted(pool,key=lambda q:(q['pre_score'],q['pre_clash_pairs'],-q['prob']))
    else:
        ranked=sorted(pool,key=lambda q:(not(q['pre_clash_pairs']==0 and q['within_pocket_guard'] and q['delta_occ_45']>=3),-geo(q),-q['prob']))
    return dict(i=i,origin=origin,old_score=orig['pre_score'],trials=len(pool),candidates=ranked[:3])
def add(e,r,s,x,base):
    port=next(p for p in r.ports if p['clear']>=5.)
    i,u=port['i'],port['u']
    c=x.bag[i]
    a=e.sol.atoms[c][u]
    vec=e.src.vec[c][u]
    axis=unit(vec@x.rot[i].T)
    check(np.allclose(axis,port['vec'],atol=1.e-5),'host direction')
    dest=e.src.xyz(x)[i][a]+np.linalg.norm(vec)*axis
    spin=angles(axis)
    probes=read('GATE0.json')['probes']
    pool=[]
    reject={}
    for name,p in probes.items():
        j=p['core_id']
        if not feasible(e,x.bag+[j]):
            reject[name]='infeasible';continue
        options=e.sol.options(c,j)
        legal=sorted(set(int(w) for t,w in options if t==u))
        if not legal:
            reject[name]='no_reciprocal_port';continue
        choices=[]
        for w in legal:
            b=e.sol.atoms[j][w]
            align=Rotation.align_vectors(-axis,unit(e.src.vec[j][w]))[0].as_matrix().astype('f')
            rots=spin@align
            ts=dest-rots@e.src.q[j][b]
            check(np.max(np.abs(rots@unit(e.src.vec[j][w])+axis))<1e-5,'anti alignment')
            y=copy.copy(x)
            y.bag=x.bag+[j]
            y.T=np.vstack([x.T,ts[0]])
            y.rot=np.concatenate([x.rot,rots[:1]])
            y.edges=x.edges+[(i,a,len(x.bag),b,u,w)]
            for q in score_set(e,s,y,len(x.bag),ts,rots,base):
                choices.append(dict(q,probe=name,core=j,w=w))
        pool.append(min(choices,key=lambda q:(not q['within_pocket_guard'],*cost(q),-q['delta_occ_45'],-q['delta_polar_35'],q['w'],q['torsion'])))
    pool.sort(key=lambda q:(not (q['pre_clash_pairs']==0 and q['within_pocket_guard']),-geo(q),q['probe']))
    return dict(i=len(x.bag),origin=port,host=i,candidates=pool,rejected=reject)
def prepare(e,r,modes,d):
    s,v,x,pk,q=original(e,r,d)
    base=contacts(v['core_A'],s.l.x[:,0],s.pk.xyz,s.prot_z)
    info=dict(key=r.key,terminal=r.terminal,old_occ=old_contacts(r,s,pk)[0])
    for mode in modes:
        info[mode]=add(e,r,s,x,base) if mode=='D' else replace(e,r,s,x,base,mode)
    return info
def work(j):
    global _e
    key,modes=j
    p=TMP/'plans'/(key+'.json')
    if not p.exists() or not set(modes)<=read(p).keys():sm.record(p,prepare(_e,rs[key],modes,TMP/f'layout_{os.getpid()}'))
    item=read(p)
    check(item['terminal']==rs[key].terminal,'plan')
    return key,sha(p),{k:len(item[k]['candidates']) for k in modes}
if __name__=='__main__':
    import multiprocessing as mp
    check(read('GATE0.json')['status']=='HEADS_PASS','heads')
    pools,rs=execution()
    modes={k:'A' for k in pools['A']}
    for i in pools['CD']:
        k=f'C2_{i}'
        modes[k]=modes.get(k,'')+'CD'
    tasks=list(modes.items())
    _e=cpu_engine(rs)
    plans={}
    counts=Counter()
    with mp.get_context('fork').Pool(8) as pool:
        for k,h,n in pool.imap_unordered(work,tasks):
            plans[k]=h
            for label,num in n.items():counts[label,num]+=1
            if len(plans)%20==0:status('PLAN',n=len(plans))
    print(counts)
    write(TMP/'plans.json',plans)
    status('PLAN_PASS',n=len(plans))
