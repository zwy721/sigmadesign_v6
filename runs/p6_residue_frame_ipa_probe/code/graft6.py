"""M2 graft and chi1 placement, returning heavy atoms directly without fragmentation."""
from data6 import *
from rdkit.Chem import rdMolTransforms as torsion,AllChem
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from force6 import soft
ALPHA='ARNDCQEGHILKMFPSTWYV'
def axis(bb):
    a=bb['N']-bb['CA'];b=bb['C']-bb['CA']
    u=a/np.linalg.norm(a)
    w=np.cross(u,b);w=w/np.linalg.norm(w)
    m=np.stack((u,np.cross(w,u),w))
    check(np.isfinite(m).all() and abs(np.linalg.det(m)-1.)<1e-7,'degenerate peptide triad')
    return m

def atom_index(m):
    groups={}
    for a in m.GetAtoms():
        r=a.GetPDBResidueInfo()
        groups.setdefault(r.GetResidueNumber(),{})[r.GetName().strip()]=a.GetIdx()
    return list(groups.values())

@lru_cache(64)
def template(seq):
    mol=Chem.AddHs(Chem.MolFromSequence(seq))
    p=AllChem.ETKDGv3()
    p.randomSeed=RUN
    p.numThreads=1
    rc=AllChem.EmbedMolecule(mol,p)
    if rc:
        p.useRandomCoords=True
        rc=AllChem.EmbedMolecule(mol,p)
    check(rc==0 and AllChem.MMFFHasAllMoleculeParams(mol),'ETKDG template')
    check(AllChem.MMFFOptimizeMolecule(mol,maxIters=700)>=0,'MMFF template')
    m=Chem.RemoveHs(mol)
    xyz=m.GetConformer().GetPositions()
    return [{k:xyz[j] for k,j in idx.items()} for idx in atom_index(m)]

@lru_cache(20)
def rotamer(a):
    bb=template('G'+a+'G')[1]
    return {k:(v-bb['CA'])@axis(bb).T for k,v in bb.items()}

def put(m,xyz):
    cp=Chem.Mol(m)
    cp.RemoveAllConformers()
    con=Chem.Conformer(len(xyz))
    for j,v in enumerate(np.asarray(xyz,dtype=float)):con.SetAtomPosition(j,v)
    cp.AddConformer(con)
    Chem.SanitizeMol(cp)
    check(len(Chem.GetMolFrags(cp))==1,'peptide disconnected')
    return cp

def graft(seq,backbone,changed):
    # For masked positions the sole input to the stub is the N/CA/C frame.
    m=Chem.MolFromSequence(seq)
    index=atom_index(m)
    coord=np.zeros((m.GetNumAtoms(),3))
    for i,(a,bb,idx) in enumerate(zip(seq,backbone,index,strict=True)):
        rot=axis(bb)
        for k,j in idx.items():
            if k in ('N','CA','C','O') or (i not in changed and k in bb and k!='OXT'):
                coord[j]=bb[k]
            elif k=='OXT':
                v=bb['C']-bb['CA'];w=bb['C']-bb['O']
                u=v/np.linalg.norm(v)+w/np.linalg.norm(w)
                coord[j]=bb['C']+1.25*u/np.linalg.norm(u)
            else:
                coord[j]=bb['CA']+rotamer(a)[k]@rot
        if 'CB' in bb:
            # Align the graft vector to the ideal frame CB without moving any backbone atoms.
            ca=coord[idx['CA']]
            a=coord[idx['CB']]-ca;b=bb['CB']-ca
            rot=Rotation.align_vectors(b[None],a[None])[0]
            for k,j in idx.items():
                if k not in ('N','CA','C','O','OXT'):coord[j]=bb['CB']+rot.apply(coord[j]-ca-a)
    return put(m,coord),index

def place_rotamers(g,seq,bb):
    # Rotate the intact template before fragmentation. Exclude 1-2 and 1-3 pairs.
    m,index=graft(seq,bb,set(range(len(seq))))
    conf=m.GetConformer()
    hop=Chem.GetDistanceMatrix(m)
    rp=radii(g['x'][:,0]).numpy()
    rl=radii(torch.tensor([a.GetAtomicNum() for a in m.GetAtoms()])).numpy()
    placed=[j for r in index for k,j in r.items() if k in ('CA','C','N','O','OXT')]
    choices=[]
    for code,r in zip(seq,index):
        side=[j for j in r.values() if j not in placed]
        if code not in 'GAP':
            nxt=next(r[k] for k in ('CG','CG1','OG','OG1','SG') if k in r)
            quartet=(r['N'],r['CA'],r['CB'],nxt)
            def overlap(angle):
                torsion.SetDihedralDeg(conf,*quartet,float(angle))
                xyz=conf.GetPositions()
                gap=.9*(rl[side,None]+rp)-cdist(xyz[side],g['pos'].numpy())
                internal=.9*(rl[side,None]+rl[placed])-cdist(xyz[side],xyz[placed])
                return float((np.maximum(gap,0)**2).sum()+(np.maximum(internal,0)**2*(hop[np.ix_(side,placed)]>=3)).sum())
            scores=[(overlap(a),a) for a in [-60,60,180]]
            chosen=min(scores)[1]
            torsion.SetDihedralDeg(conf,*quartet,float(chosen))
            choices.append(dict(penalties=scores,angle=chosen))
        placed.extend(side)
    pos=conf.GetPositions()
    xyz=[{key:pos[j] for key,j in r.items()} for r in index]
    return xyz,choices

def direction(u):return u/np.linalg.norm(u)
def tripod(center,parent,guide):
    a=direction(center-parent)
    b=direction(np.cross(a,guide-parent))
    c=np.cross(a,b)
    return [a/3+np.sqrt(8/9)*(np.cos(t)*b+np.sin(t)*c) for t in (0,2*np.pi/3,4*np.pi/3)]
def extend(code,r):
    # Ideal tetrahedral substituents for three out-of-vocabulary modifications.
    if code=='M3L':
        for i,d in enumerate(tripod(r['NZ'],r['CE'],r['CD'])):r['CM'+str(i+1)]=r['NZ']+1.49*d
    if code=='HYP':
        a,b=[direction(r['CG']-r[j]) for j in ('CB','CD')]
        r['OD1']=r['CG']+1.43*direction(direction(a+b)/np.sqrt(3)+np.sqrt(2/3)*direction(np.cross(a,b)))
    if code=='SEP':
        a=direction(r['OG']-r['CB']);b=direction(np.cross(a,r['CA']-r['CB']))
        r['P']=r['OG']+1.61*(.5*a+np.sqrt(.75)*b)
        for i,d in enumerate(tripod(r['P'],r['OG'],r['CB'])):r['O%dP'%(i+1)]=r['P']+1.51*d

def rebuild(x,z):
    bb=[]
    for i,(start,code) in enumerate(zip(x.geom[0].tolist(),x.seq,strict=True)):
        row=dict(N=z[start],CA=z[start+1],C=z[start+2],O=z[x.N+i])
        if code!='GLY':row['CB']=z[start+3]
        bb.append(row)
    seq=''.join(ALPHA[TYPES.index({'M3L':'LYS','HYP':'PRO','SEP':'SER'}.get(a,a))] for a in x.seq)
    g=dict(pos=x.graph.ref_pos[:x.P].double()@x.axes.T+x.origin,x=x.graph.x[:x.P])
    rows,choices=place_rotamers(g,seq,bb)
    for a,r,b in zip(x.seq,rows,bb,strict=True):
        check(all(np.allclose(r[k],v,atol=1e-6,rtol=0) for k,v in b.items()),'moved backbone')
        extend(a,r)
    for kind,i,j in x.links:
        if kind=='head_tail':rows[-1].pop('OXT',None)
        if kind=='sidechain_lactam':
            for v in (i,j):
                if x.seq[v]=='ASP':rows[v].pop('OD2',None)
                if x.seq[v]=='GLU':rows[v].pop('OE2',None)
    return rows,choices
