from runtime_v6a import *
from sigmadesign6.physical import conformer
from scipy.spatial.distance import cdist

def angle(v,u):
    z=v@u/(np.linalg.norm(v,axis=-1)*np.linalg.norm(u))
    return np.rad2deg(np.arccos(np.clip(z,-1.,1.)))

def length(a,t):
    if a.GetAtomicNum()==7:return (0.,1.40,1.75,1.47,1.42,1.45)[t]
    if a.GetHybridization()==SP3:return (0.,1.38,1.78,1.53,1.43,1.47)[t]
    return LENGTH[t]

def distances(m,xyz,pocket,old):
    d=cdist(xyz,pocket)
    intra=cdist(xyz,xyz)
    if not (np.isfinite(d).all() and np.isfinite(intra).all()):raise FloatingPointError('distance')
    np.fill_diagonal(intra,999.)
    for b in m.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        intra[i,j]=intra[j,i]=999.
    return dict(protein_min=float(d.min()),intra_min=float(intra.min()),protein_clash=int(d.min()<1.50),
        intra_clash=int(intra.min()<1.60),new_protein_clash=int((d[old:]<1.50).any()),new_intra_clash=int((intra[old:]<1.60).any()))

def trial(i,nb,xyz,pocket,delta):
    x=np.array(xyz)
    dest=x[i]+delta
    angles=angle(x[nb]-x[i],delta)
    dist=np.linalg.norm(x-dest,axis=1)
    dist[i]=999.
    prot=np.linalg.norm(pocket-dest,axis=1)
    if not all(np.isfinite(z).all() for z in (angles,dist,prot)):raise FloatingPointError('placement')
    return dest,dict(angles=angles.tolist(),min_angle=float(angles.min()),protein_min=float(prot.min()),
                       intra_min=float(dist.min()),nearest_nonbond=int(dist.argmin()))

def place_decor(p,s,pocket,probs,gated):
    mol=Chem.Mol(p['mol'])
    r=Chem.RWMol(mol)
    core=s['xyz'][p['keep']].astype(float)
    xyz=list(core)
    actions=[]
    assert np.isfinite(probs).all() and len(probs)==len(p['atom'])
    candidates=[k for k in range(len(probs)) if p['active'][k] and probs[k].argmax()]
    if gated:candidates.sort(key=lambda k:-float(probs[k].max()))
    for k in candidates:
        assert not p['port_occupied'][k]
        i=int(p['atom'][k])
        a=mol.GetAtomWithIdx(i)
        nb=sorted(x.GetIdx() for x in r.GetAtomWithIdx(i).GetNeighbors())
        amb=False
        if a.GetDegree()==3:_,amb,_=bridge_normal(core,i,nb)
        ranked=np.argsort(-probs[k],kind='stable').tolist()
        log=dict(anchor=i,slot=k,top=ranked[0],confidence=float(probs[k].max()),chosen=0,near_planar_ambiguous=amb,trials=[])
        actions.append(log)
        for t in ranked:
            if t==0:break
            options=[]
            for sign in ([1,-1] if amb else [1]):
                dest,z=trial(i,nb,xyz,pocket,sign*length(a,t)*s['tips'][k].astype(float))
                z.update(sign=sign)
                options.append((dest,z))
            dest,z=max(options,key=lambda x:min(x[1]['protein_min'],x[1]['intra_min']))
            fail=[name for name,low in [('min_angle',85.),('protein_min',1.50),('intra_min',1.60)] if z[name]<low]
            log['trials'].append(dict(label=t,rejected_by=fail,best=z,alternatives=[v for _,v in options] if amb else []))
            if gated and fail: continue
            assert attach(r,i,t)==len(xyz)
            xyz.append(dest)
            log.update(chosen=t)
            break
    xyz=np.asarray(xyz)
    m=conformer(r.GetMol(),xyz)
    status=str(Chem.SanitizeMol(m,catchErrors=True))
    valid=False
    if status=='SANITIZE_NONE':
        Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
        valid=Chem.MolFromSmiles(smi(m)) is not None and len(Chem.GetMolFrags(m))==1
    results=dict(valid=int(valid),sanitize=status,attached=len(xyz)-len(core),fallbacks=sum(a['chosen']!=a['top'] for a in actions),
        ambiguous_placements=sum(a['near_planar_ambiguous'] for a in actions),**distances(m,xyz,pocket,len(core)))
    if gated:assert not (results['new_intra_clash'] or results['new_protein_clash'])
    return results,actions,m,xyz
