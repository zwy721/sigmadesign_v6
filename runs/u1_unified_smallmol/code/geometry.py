"""U1 geometry. The physical checks and assembly helpers below are scoped,
standalone copies from v6-4a/backend4 and v6-1a/placement with v7-1b gates.
No checkpoints, reference ligands or score tables are consulted here.
"""
import numpy as np
import torch
from rdkit import Chem
from sigmadock.chem.processing import mol_to_chemical_graph
from sigmadesign6.physical import conformer
from sigmadesign6.chemistry import directions_v2, bridge_normal, SP3, LENGTH, attach, sites, SPEC, smi
from dataset import raw_deco
from force6 import BONDI, elements, soft, radii
from safety import check, sha, TMP

def cdist(x,y):
    return np.linalg.norm(x[:,None,:]-y[None,:,:],axis=2)

def geom(m,x,pocket,old,edges=()):
    # All heavy ligand atoms; no hop>=2 distance is excluded. Count pairs, not rows.
    n=len(x)
    assert x.dtype==pocket.dtype==np.float32 and n==m.GetNumAtoms() and min(n,len(pocket))>0
    assert np.isfinite(x).all() and np.isfinite(pocket).all()
    pairs=np.linalg.norm(x[:,None]-x[None,:],axis=2)
    prot=np.linalg.norm(x[:,None]-pocket[None,:],axis=2)
    assert np.isfinite(pairs).all() and np.isfinite(prot).all()
    use=np.triu(np.ones((n,n),bool),1)
    for b in m.GetBonds():
        i,j=sorted([b.GetBeginAtomIdx(),b.GetEndAtomIdx()]);use[i,j]=False
    intra=(pairs<1.60)&use;protein=(prot<1.50)
    e={tuple(sorted(t)) for t in edges}
    angles=[];new=[];assembled=[]
    from itertools import combinations
    for atom in m.GetAtoms():
        j=atom.GetIdx()
        for a,b in combinations([i.GetIdx() for i in atom.GetNeighbors()],2):
            u=x[a]-x[j];v=x[b]-x[j]
            if min(pairs[a,j],pairs[b,j])<1.e-7:deg=0.
            else:deg=float(np.degrees(np.arccos(np.clip((u@v)/(pairs[a,j]*pairs[b,j]),-1.,1.))))
            assert np.isfinite(deg)
            angles.append(deg)
            if max(a,j,b)>=old:new.append(deg)
            elif (min(j,a),max(j,a)) in e or (min(j,b),max(j,b)) in e:assembled.append(deg)
    return dict(protein=int(protein.sum()),intra=int(intra.sum()),new_protein=int(protein[old:].sum()),
        new_intra=int(intra[:,old:].sum()),min_protein=float(prot.min()),min_nonbond=float(pairs[use].min()) if use.any() else None,
        min_angle=min(angles,default=None),hop2_angles=len(angles),angles_lt85=sum(q<85 for q in angles),
        cross_angles_lt85=sum(q<85 for q in assembled),added_angles_lt85=sum(q<85 for q in new))

def stereo(m,x):
    obj=conformer(m,x)
    Chem.RemoveStereochemistry(obj)
    Chem.AssignStereochemistryFrom3D(obj,replaceExistingTags=True)
    Chem.AssignStereochemistry(obj,force=True,cleanIt=True)
    info=Chem.FindPotentialStereo(obj)
    flags=[(str(t.type),int(t.centeredOn),str(t.specified)) for t in info]
    return obj,dict(potential=flags,undefined=sum(v[2]!='Specified' for v in flags))

def to_world(m,frame):
    x=torch.from_numpy(m.GetConformer().GetPositions())
    world=x@frame['axes'].double().T+frame['origin'].double()
    assert torch.isfinite(world).all()
    assert ((world-frame['origin'].double())@frame['axes'].double()-x).abs().max()<1e-5
    return conformer(m,world.numpy())

def tips_v2(p,s):
    xyz=s['xyz'][p['keep']]
    tips=np.zeros((len(p['atom']),3),dtype=np.float32)
    for i,o,n,nb in p['site']:
        if not n:continue
        k=p['labelidx'][i]
        tips[k:k+n]=directions_v2(xyz,i,nb,n)
    if not np.isfinite(tips).all():raise FloatingPointError('tips')
    return tips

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

def place_decor(p,s,pocket,probs,gated,rp=None):
    mol=Chem.Mol(p['mol'])
    r=Chem.RWMol(mol)
    core=s['xyz'][p['keep']].astype(np.float32)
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
                dest,z=trial(i,nb,xyz,pocket,sign*length(a,t)*s['tips'][k].astype(np.float32))
                z.update(sign=sign)
                options.append((dest,z))
            dest,z=max(options,key=lambda x:min(x[1]['protein_min'],x[1]['intra_min']))
            fail=[name for name,low in [('min_angle',85.),('protein_min',1.50),('intra_min',1.60)] if z[name]<low]
            if rp is not None:
                cut=np.float32(.75)*(rp+np.float32(BONDI[SPEC[t][0]]))
                if (np.linalg.norm(pocket-dest,axis=1)<cut).any():
                    fail.append("new_protein_gate")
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

def observe(mol,xyz,frag,occupied,pk):
    # As in prepare.plan, one contextual token for locked sites and one token per replaceable H.
    m=conformer(mol,xyz)
    Chem.SanitizeMol(m)
    Chem.AssignStereochemistry(m,cleanIt=True,force=True)
    g=mol_to_chemical_graph(m)
    rings=list(map(set,m.GetRingInfo().AtomRings()))
    site=sites(m,occupied)
    atom=[];side=[];occ=[];active=[];labelidx={}
    for i,o,n,nb in site:
        assert bool(o)==(i in occupied) and not (o and n)
        labelidx[i]=len(atom)
        for j in range(max(1,n)):
            atom.append(i);side.append(1-2*j if n==2 else 0);occ.append(o);active.append(n>0)
    assert len(atom)>0
    ss=np.array([[(any(i in ring and j in ring for ring in rings),i!=j and m.GetBondBetweenAtoms(i,j) is not None)
                   for j in atom] for i in atom],dtype=np.float32)
    p=dict(mol=m.ToBinary(),frag=np.array(frag,dtype=np.int64),atom=np.array(atom),side=np.array(side),active=np.array(active),
        port_occupied=np.array(occ),ss=ss,site=site,labelidx=labelidx,keep=list(range(len(xyz))),x=g['atom_features'].numpy(),
        edge=g['edge_index'].numpy(),attr=g['bond_features'].numpy().astype(np.float32))
    sample=dict(g=0,xyz=xyz.astype(np.float32))
    sample['tips']=tips_v2(p,sample)
    p['x'][:,9]=0
    hosts=[m.GetAtomWithIdx(int(i)) for i in atom]
    r=dict(p,**sample,types=[(a.GetAtomicNum(),int(a.GetHybridization())) for a in hosts],
           neighbors=[sorted(b.GetIdx() for b in a.GetNeighbors()) for a in hosts])
    check(not (p['active'] & p['port_occupied']).any(),'occupied modification site')
    return p,sample,raw_deco(r,pk['graph'])

def rollback(old,new,before,after):
    if not new['output']['success']:return False,'rejected_hard_gate'
    if not old['output']['success']:return True,'rescue'
    pre=old['geometry']['full'];post=new['geometry']['full']
    if post['E85']<pre['E85']:return True,'lower_E85'
    if before-after>=.10 and post['pairs75']<=pre['pairs75'] and post['E75']<=pre['E75']:
        return True,'risk_decrease'
    return False,'no_improvement'

