from .common import *
from .chemistry import *
from scipy.spatial.distance import cdist
import random
from sigmadesign.joint.pocket_frame import ProteinFrame
import torch

def attach3(p,s,pred):
    mol=Chem.Mol(p['mol'])
    r=Chem.RWMol(mol)
    xyz=list(s['xyz'][p['keep']].astype(float))
    old=len(xyz)
    for slot,(i,t) in enumerate(zip(p['atom'],pred,strict=True)):
        if not p['active'][slot] or not t:continue
        assert not p['port_occupied'][slot]
        i,t=int(i),int(t)
        a=mol.GetAtomWithIdx(i)
        dist=LENGTH[t]
        if a.GetHybridization()==SP3:dist=(0.,1.38,1.78,1.53,1.43,1.47)[t]
        if a.GetAtomicNum()==7:dist=(0.,1.40,1.75,1.47,1.42,1.45)[t]
        j=attach(r,i,t)
        assert j==len(xyz)
        xyz.append(xyz[i]+dist*s['tips'][slot])
    m=r.GetMol()
    valid=True
    try:
        Chem.SanitizeMol(m)
        m=conformer(m,xyz)
        Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
        valid=Chem.MolFromSmiles(smi(m)) is not None and len(Chem.GetMolFrags(m))==1
    except (ValueError,RuntimeError):valid=False
    return m,np.array(xyz),old,valid

def conformer(m,xyz):
    m=Chem.Mol(m); m.RemoveAllConformers()
    c=Chem.Conformer(len(xyz));c.Set3D(True)
    for j,x in enumerate(xyz):c.SetAtomPosition(j,tuple(map(float,x)))
    m.AddConformer(c)
    return m

def physical(ds,probs):
    groups=defaultdict(list)
    for i in ds.split['val_unseen_parents']:groups[ds.samples[i]['g']].append(i)
    rng=random.Random(62003);glist=rng.sample(sorted(groups),200)
    ids=[rng.choice(groups[g]) for g in glist]
    cases=T/'cases';cases.mkdir(exist_ok=True)
    rows3=[];exports=[]
    split=torch.load(SPLIT,weights_only=True,map_location='cpu')['train']
    for i in ids:
        s=ds.samples[i];g=s['g'];p=ds.parents[g]
        snap=ds.pocket(i)
        pocket=snap['graph']['pos'].numpy().astype(float)
        pred=probs[i].argmax(1)
        m,xyz,old,valid=attach3(p,s,pred)
        if not np.isfinite(xyz).all():raise FloatingPointError('nonfinite attachment')
        d=cdist(xyz,pocket)
        internal=cdist(xyz,xyz)
        np.fill_diagonal(internal,999.)
        for b in m.GetBonds():
            a,c=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
            internal[a,c]=internal[c,a]=999.
        n=len(xyz)-old
        rr=dict(id=i,graph=g,valid=int(valid),attached=n,protein_clash=int(d.min()<1.5),intra_clash=int(internal.min()<1.6),
            new_protein_clash=int((d[old:]<1.5).any()),new_intra_clash=int((internal[old:]<1.6).any()),
            protein_min=float(d.min()),intra_min=float(internal.min()))
        rows3.append(rr)
        if valid and n and len(exports)<10:
            frame=ProteinFrame(**snap['frame'])
            for tag,mol,coords in [('prediction',m,xyz),('reference',Chem.Mol(p['truth']),s['xyz'])]:
                world=frame.world_points(torch.as_tensor(coords,dtype=torch.float64)).numpy()
                obj=conformer(mol,world)
                obj.SetProp('_Name',f'{i}_{tag}')
                obj.SetProp('official_train_id',str(i))
                obj.SetProp('pocket',str(DATA/split[i][0]))
                path=cases/f'{i}_{tag}.sdf'
                with Chem.SDWriter(str(path)) as w:w.write(obj)
                check=Chem.SDMolSupplier(str(path),removeHs=False)[0]
                assert check is not None and check.GetNumAtoms()==len(world)
                assert np.max(np.abs(check.GetConformer().GetPositions()-world))<.001
            exports.append(dict(id=i,graph=g,added=n,pocket=str(DATA/split[i][0]),reference=str(DATA/split[i][1])))
    assert len(set(glist))==len(ids)==200
    table(T/'physical_200.csv',rows3)
    table(cases/'index.csv',exports,['id','graph','added','pocket','reference'])
    tot=lambda k:sum(x[k] for x in rows3)
    return dict(parents=len(rows3),valid=tot('valid'),decorated=sum(bool(x['attached']) for x in rows3),
        atoms_added=tot('attached'),protein=tot('protein_clash'),intra=tot('intra_clash'),new_protein=tot('new_protein_clash'),
        new_intra=tot('new_intra_clash'),pairs_exported=len(exports),seed=62003)
