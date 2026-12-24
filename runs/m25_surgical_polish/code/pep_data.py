"""B+ templates, genuinely blinded stubs and frozen graph input."""
from safety import *
import torch,numpy as np
from types import SimpleNamespace as NS
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import AllChem
from unittest.mock import patch
from torch_geometric.data import Data
from torch_geometric.data import Batch
from prepare_p2 import select
from cleave import SigmaDataset,fragment_on_bonds_with_mapping,get_global_ligand_graph,get_global_interaction_graph
from dataset import protein
from force6 import radii
from unified_model import SCALE
from frames import frame

ALPHA='ARNDCQEGHILKMFPSTWYV'
def ids(seq):return [ALPHA.index(x) for x in seq]

class Library:
    def __init__(self):
        a=read('SPLIT_AUDIT.json')
        check(a['passed'] and not any(sum(v.values()) for v in a['after'].values()),'invalid isolation')
        for k,p in [('sets',W/'sets.json'),('chains',W/'chains.json'),('graphs',P5W/'graphs.json')]:fixed(p,a[k])
        self.meta=read(P5W/'graphs.json')
        self.data=read(W/'chains.json')
        for k,v in read(W/'sets.json').items():setattr(self,k,v)
        self.allowed=set(self.train+self.val)
        self.ordered=sorted(self.train,key=lambda k:self.meta[k]['edges'],reverse=True)
        self.weights=[]
        for sub in self.bins:
            w=np.array([3. if self.meta[k]['origin']=='pepbench' else 1. for k in sub])
            self.weights.append(w/w.sum())
    @lru_cache(128)
    def load(self,k):
        check(k in self.allowed,'unaudited graph')
        info=self.meta[k]
        path=P5W/info['path']
        fixed(path,info['sha256'])
        x=torch.load(path,map_location='cpu',weights_only=False)
        check(x.key==k and not x.ix['ring_cuts'] and x.N==info['n'],'wrong graph')
        for name in ['p5_phys','p5_frag','p5_nf']:
            if name in x.graph:del x.graph[name]
        x.index=self.data[k]['index']
        x.seq=self.data[k]['seq']
        return x

def pocket(x):
    g=x.graph
    p=x.P
    use=(g.edge_index<p).all(0)
    return dict(x=g.x[:p],pos=g.ref_pos[:p],node_entity=g.node_entity[:p],mask=g.mask[:p],
        edge_index=g.edge_index[:,use],edge_attr=g.edge_attr[use],edge_entity=g.edge_entity[use],
        residue_types=g.residue_types[:p],**g.protein_embeddings)

def scaffold(x,xyz=None):
    if xyz is None:xyz=x.graph.ref_pos[x.P:x.P+x.N].double().numpy()
    return [{k:np.asarray(xyz[j],dtype=np.float64) for k,j in idx.items()} for idx in x.index]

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
    return put(m,coord),index

def bplus(g,seq,bb=None,changed=None):
    if bb is None:bb=template(seq)
    if changed is None:changed=set(range(len(seq)))
    mol,idx=graft(seq,bb,changed)
    lines=[l for l in Chem.MolToPDBBlock(mol).splitlines() if l.startswith(('ATOM  ','HETATM'))]
    n=mol.GetNumAtoms()
    check(len(lines)==n,'residue layout')
    omega=[[a['CA'],a['C'],b['N'],b['CA']] for a,b in zip(idx,idx[1:])]
    ix=dict(omega=omega,ca=[[a[j] for j in ('CA','N','C','CB')] for a in idx if 'CB' in a],
        CN=[o[1:3] for o in omega],amides=[list(t[::2]) for t in mol.GetSubstructMatches(Chem.MolFromSmarts('C(=O)N'))],
        closure=[],ring_cuts=[])
    cuts,_=select(mol,lines,ix)
    cfg=NS(fragmentation_strategy='canonical',ignore_conjugated_torsion=False,verbose=False,triangulate_dummies=False)
    with patch('sigmadock.data.fragment_molecule',
        lambda m,**kw:fragment_on_bonds_with_mapping(m,cuts,ignore_conjugated=True)):
        fm,meta,info=SigmaDataset.fragment_and_annotate(cfg,Chem.Mol(mol),0)
    ix['all_cuts']=[list(map(int,p)) for p in info['bond_indices']]
    check(not ({frozenset(t) for t in ix['all_cuts']}&{frozenset(t) for t in ix['amides']}),'amide cut')
    lig=get_global_ligand_graph(fm,**meta,**info)
    graph=Data(**get_global_interaction_graph(g,lig))
    graph.pocket_com=torch.zeros(1,3)
    p=len(g['x'])
    return NS(graph=graph,P=p,N=n,ix=ix,seq=seq,index=idx,aa=len(seq),mol=mol,xyz=mol.GetConformer().GetPositions(),
              hop=torch.from_numpy(Chem.GetDistanceMatrix(mol)>=3).triu(1),rl=radii(lig['x'][:n,0]),
              rp=radii(g['x'][:,0]),time=torch.tensor(.01))

def mutation(a,rng):
    pool=ALPHA
    if rng.random()<.5:pool='DE' if a in 'KRH' else 'KR' if a in 'DE' else 'WFRY'
    return str(rng.choice(list(pool.replace(a,''))))

def edit_input(x,mode,rng,full=False):
    L=len(x.seq)
    if mode==1:
        # The entire molecular graph is rebuilt from a sequence-independent stub.
        z=bplus(pocket(x),'A'*L,scaffold(x))
        z.mode=1
        cond=np.full(L,20)
        known=rng.permutation(L)[:0 if full else int(rng.integers(L))]
        truth=np.asarray(ids(x.seq))
        cond[known]=truth[known]
        z.cond=cond.tolist()
        return z,[-100]*L,np.where(cond==20,truth,-100).tolist()
    num=0 if mode==0 else int(rng.integers(1,3))
    changed=set(rng.choice(L,size=num,replace=False).tolist())
    visible=''.join(('A' if mode==1 else mutation(a,rng)) if i in changed else a for i,a in enumerate(x.seq))
    z=bplus(pocket(x),visible,scaffold(x),changed)
    z.cond=ids(visible)
    z.mode=mode
    z.time=torch.tensor(.01 if mode==1 else rng.uniform(.005,.08))
    return z, [(-100 if mode==1 and j in changed else int(j in changed)) for j in range(L)], [
            a if j in changed else -100 for j,a in enumerate(ids(x.seq))]

@torch.no_grad()
def jitter(net,obs):
    subset=[x for x in obs if x.mode!=1]
    if not subset:return
    d=net.denoiser
    dev=next(net.parameters()).device
    b=Batch.from_data_list([x.graph.clone() for x in subset]).to(dev)
    pos,T,r,n=d._get_initial_states(b)
    t=torch.stack([x.time for x in subset]).to(dev).repeat_interleave(n)
    u=d._sample_diffusion(T,r,t)
    out=d._apply_transformations(pos,b,T,r,u['R_t'],u['T_t'])*SCALE
    check(torch.isfinite(out).all(),'nonfinite jitter')
    for x,q in zip(subset,out.cpu().split([len(x.graph.x) for x in subset])):
        x.graph.ref_pos=q
