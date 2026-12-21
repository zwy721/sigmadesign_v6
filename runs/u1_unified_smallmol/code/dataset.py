"""Read only admitted rows. Geometry routines adapted from data72.py and deco71.py."""
from safety import (R, V6, A, CKPT, GEOM, CACHE72, TMP, TRAIN_DB, db, read,
                    check, digest, roster)
import itertools, io, pickle, zlib
from types import SimpleNamespace as NS
from collections import Counter
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch_geometric.data import Data
from rdkit import Chem
import reader, witness_b, model_v15 as arm
from sigmadesign5.connection_input import SCALE, place
from sigmadesign6.chemistry import directions_v2, bridge_normal, SP3, LENGTH
from sigmadock.chem.processing import get_global_ligand_graph, get_global_interaction_graph
from sigmadock.data import SigmaDataset
from force6 import BONDI, radii
from frames import frame

require=check
ZNEW=[9,17,6,8,7]
NEW_R=np.array([BONDI[z] for z in ZNEW],np.float32)
def length5(types):
    return np.array([(1.40,1.75,1.47,1.42,1.45) if z==7 else (1.38,1.78,1.53,1.43,1.47) if h==int(SP3) else LENGTH[1:] for z,h,*_ in types],np.float32)
def norm(d):
    return np.sqrt(np.einsum('...i,...i->...',d,d))
def space(core,atoms,unit,prot,z,types,amb):
    # Compute physical distances before conversion to FP32 features.
    k=len(atoms)
    lengths=length5(types)
    axis=unit/norm(unit).clip(1.e-8)[:,None]
    sites=core[atoms]
    for j in np.flatnonzero(amb):
        def score(sign):
            q=sites[j]+sign*1.45*axis[j]
            return min(norm(np.delete(core,atoms[j],axis=0)-q).min(),norm(prot-q).min(initial=1.e4))
        if score(-1)>score(1):axis[j]*=-1
    offsets=np.concatenate([np.broadcast_to(np.array([1.35,1.51,1.74,1.45],np.float32),(k,4)),lengths],1)
    q=sites[:,None]+offsets[:,:,None]*axis[:,None]
    internal=norm(q[:,:3,None]-core)
    internal[np.arange(k),:,atoms]=100.
    v=np.zeros((k,18),np.float32)
    v[:,:3]=1.
    v[:,3:6]=internal.min(2).clip(max=8)/8
    v[:,11:16]=1.
    mind=np.full((k,5),np.float32(1.e4))
    if len(prot):
        assert len(z)==len(prot) and min(z)>1
        radii=np.array([BONDI.get(int(i),1.70) for i in z],np.float32)
        dist=norm(q[:,:,None]-prot)
        v[:,:3]=dist[:,:3].min(2).clip(max=8)/8
        marg=dist[:,4:]-.75*(NEW_R[:,None]+radii)
        v[:,6:11]=np.log1p(np.square(marg.clip(max=0)).sum(2))
        v[:,11:16]=marg.min(2).clip(-2,4)/4
        v[:,16:]=np.log1p(np.stack([(dist[:,3]<=r).sum(1) for r in [3.5,5.5]],1).astype(np.float32))/4
        mind=dist[:,4:].min(2)
    require(np.isfinite(v).all(),'nonfinite probes')
    return v,mind
def probes(o,r):
    p=o.pocket_pos.double().numpy()
    ca=o.graph.node_entity[:len(p)].cpu().numpy()==5
    z=o.graph.x[:len(p),0].cpu().numpy()
    require((z[ca]==6).all(),'C-alpha type')
    c=o.core_pos.double().numpy()
    atoms=np.asarray(r['atom'],int)
    unit=(o.tip.double().numpy()-c[atoms])/1.45
    amb=np.array([bool(a and len(nb)==3 and bridge_normal(c,i,nb)[1]) for a,nb,i in zip(r['active'],r['neighbors'],atoms)])
    v,mind=space(c,atoms,unit,p,z,r['types'],amb)
    v[~np.asarray(r['active'],bool)]=0
    return torch.from_numpy(v),mind
def raw_deco(r,g):
    # Build topology and sites without performing a separate coordinate fit.
    atom=torch.from_numpy(r['atom']).long()
    frag=torch.from_numpy(r['frag']).long()
    core=torch.from_numpy(r['xyz']).double()
    n=len(core)
    ligand=dict(pos=core.float(),x=torch.from_numpy(r['x']),edge_index=torch.from_numpy(r['edge']).long(),
            edge_attr=torch.from_numpy(r['attr']),edge_entity=torch.zeros(r['edge'].shape[1],dtype=torch.long),
            node_entity=torch.zeros(n,dtype=torch.long),mask=torch.ones(n,dtype=torch.bool),
            frag_counter=frag,frag_atom_idx=torch.arange(n),frag_idx_map=frag)
    graph=Data(**get_global_interaction_graph(g,ligand))
    graph.ref_pos=torch.cat([g['pos'].double(),core])
    return NS(graph=graph,pocket_pos=g['pos'],core_pos=core,time=torch.tensor(.01),
              atom=atom,tip=core[atom]+1.45*torch.from_numpy(r['tips']).double(),raw=r)

def observe(r,pockets,rng=None):
    # Original p=.5 rigid noise followed by independent A3-like p=.6 perturbation.
    g=pockets.get(r['pocket_sha256'])['graph']
    if rng is None:return raw_deco(r,g)
    xyz=r['xyz'].astype(float)
    tm=.01
    for prob,hi in [(.5,.05),(.6,.06)]:
        if rng.random()>=prob:continue
        tm=rng.uniform(.005,hi)
        m=xyz.mean(0)
        xyz=(xyz-m)@Rotation.from_rotvec(rng.normal(size=3)*tm).as_matrix()+m+rng.normal(size=3)*3*tm
        if hi==.06:xyz+=rng.normal(size=xyz.shape)*.04
    tips=np.zeros_like(r['tips'])
    for i in np.unique(r['atom'][r['active']]):
        keys=np.flatnonzero((r['atom']==i)&r['active'])
        tips[keys]=directions_v2(xyz,i,r['neighbors'][keys[0]],len(keys))
    o=raw_deco(dict(r,xyz=xyz,tips=tips),g)
    o.time=torch.tensor(tm,dtype=torch.float32)
    return o
def unit(x):return x/np.maximum(norm(x)[...,None],np.float32(1e-7))
def rad(z):return np.array([BONDI.get(int(i),1.7) for i in z],np.float32)
def nodes(edges,n):
    links=[[] for _ in range(n)]
    for j,(i,a,k,b,d,e) in enumerate(edges):
        links[i].append((j,k,a,b,d));links[k].append((j,i,b,a,e))
    return links

def protein(g, jitter=0.):
    node = g['node_entity']
    check(((node==4)|(node==5)).all().item(),'ligand in pocket-only input')
    f = torch.full((len(node),),-1,dtype=torch.long)
    p = g['pos']
    if jitter:
        p = p + torch.randn_like(p)*jitter
    graph = Data(**{k:g[k].clone() for k in ('x','node_entity','edge_index','edge_entity','edge_attr','mask','residue_types')},
                 ref_pos=p,frag_atom_idx=f,frag_counter=f.clone(),frag_idx_map=f.clone(),
                 protein_embeddings={'positional_embeddings':g['positional_embeddings'],'esm_embeddings':g.get('esm_embeddings')})
    return NS(graph=graph,time=torch.tensor(1.0))


def molecule(bank, keys, edges, xyz):
    mol = Chem.RWMol()
    start = []
    for key in keys:
        start.append(mol.GetNumAtoms())
        mol.InsertMol(bank.reference_mol(key))
    for i,a,j,b,*_ in edges:
        ia, ib = int(start[i]+a), int(start[j]+b)
        for idx in (ia,ib):
            atom=mol.GetAtomWithIdx(idx)
            if atom.GetNumExplicitHs():
                atom.SetNumExplicitHs(atom.GetNumExplicitHs()-1)
        mol.AddBond(ia,ib,Chem.BondType.SINGLE)
    mol=mol.GetMol()
    Chem.SanitizeMol(mol)
    mol.RemoveAllConformers()
    c=Chem.Conformer(len(xyz))
    c.SetPositions(np.asarray(xyz,dtype=np.float64))
    mol.AddConformer(c)
    # Two templates contain a bonded explicit H on an imine. Retain their
    # original atom indices through assembly, then form the heavy-atom view
    # before SigmaDock fragmentation. Never discard a CD record.
    if mol.GetNumAtoms()!=mol.GetNumHeavyAtoms():
        heavy=[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1]
        zs=[mol.GetAtomWithIdx(i).GetAtomicNum() for i in heavy]
        mass=sum(a.GetTotalNumHs(includeNeighbors=True) for a in mol.GetAtoms() if a.GetAtomicNum()>1)
        params=Chem.RemoveHsParameters()
        params.removeDefiningBondStereo=True
        mol=Chem.RemoveHs(mol,params,sanitize=True)
        check([a.GetAtomicNum() for a in mol.GetAtoms()]==zs and
              np.array_equal(mol.GetConformer().GetPositions(),np.asarray(xyz)[heavy]) and
              sum(a.GetTotalNumHs(includeNeighbors=True) for a in mol.GetAtoms())==mass,
              'heavy-atom view changed identity or coordinates')
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def pose_graph(mol, g, idx, training):
    cfg = NS(fragmentation_strategy='random' if training else 'canonical',
             ignore_conjugated_torsion=False,verbose=False,triangulate_dummies=False)
    fm,meta,info = SigmaDataset.fragment_and_annotate(cfg,mol,idx)
    ligand = get_global_ligand_graph(fm,**meta,**info)
    graph = Data(**get_global_interaction_graph(g,ligand))
    basis=frame(graph)
    graph.ref_pos=basis.local(graph.ref_pos)
    graph.pocket_com=torch.zeros(1,3)
    # Keep atom order for intraligand hop masks, skip dummy and virtual nodes.
    n = mol.GetNumAtoms()
    check(torch.equal(ligand['x'][:n,0],torch.tensor([a.GetAtomicNum() for a in mol.GetAtoms()]).float()),
          'native atom order')
    return NS(graph=graph,mol=mol,frame=basis,P=len(g['pos']),N=n,hop=torch.from_numpy(Chem.GetDistanceMatrix(mol)>=3).triu(1),
              rl=radii(ligand['x'][:n,0]),rp=radii(g['x'][:,0]),nfrag=info['num_fragments'])


def edge_ids(layout, edges):
    result=[]
    for i,a,j,b,*_ in edges:
        result.append(layout.atom_pairs[(i,a,j,b) if i<j else (j,b,i,a)])
    check(len(set(result))==len(result),'duplicate edge')
    return result


class Source:
    def __init__(self, test=False):
        self.test=test
        if test:
            check((R/'DECISION_LOCK.json').exists(),'test before model selection')
        rows=roster()
        self.rows={k:v for k,v in rows.items() if (k=='test_dev')==test}
        self.allow={r['pocket'] for subset in self.rows.values() for r in subset}
        self.weights=Counter(r['scaffold'] for r in rows['train'])
        self.link=db(GEOM/'cd_linker_bare.sqlite')
        self.decor=db(GEOM/'cd_deco_clean.sqlite')
        self.pdb=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
        self.sol=witness_b.Solver()
        self.keys=self.sol.keys
        self.ids={k:i for i,k in enumerate(self.keys)}
        self.arr=dict(np.load(A/'core_static.npz'))
        self.deg=self.arr['degree']
        self.body=[self.sol.bank.body(k) for k in self.keys]
        self.q=[b['q'].numpy() for b in self.body]
        self.atoms=[np.array(a,dtype=int) for a in self.sol.atoms]
        self.vec=[b['tip'].numpy()-q[a] for b,q,a in zip(self.body,self.q,self.atoms)]
        self.r=[rad(b['x'][:,0].tolist()) for b in self.body]
        check(len(self.keys)==2183 and self.arr['feat'].shape==(2183,270),'vocabulary')
        if test:
            self.neg={'rg':np.array([np.sqrt(((q-q.mean(0))**2).sum(1).mean()) for q in self.q])}
        else:
            self.neg=torch.load(CACHE72/'pools.pt',map_location='cpu',weights_only=False)
            self.geom=db(GEOM/'geom_linker.sqlite')
            self.geomids=read(TMP/'geom.json')
            check(digest(self.geomids)==read('SPLIT_AUDIT.json')['geom_digest'],'GEOM sample set')
            self.largest=[r for r in self.rows['train'] if int(r['n'])==10]

    @lru_cache(128)
    def pocket(self,h):
        check(h in self.allow,'pocket outside active split')
        for connection in self.pdb:
            row=connection.execute('SELECT payload FROM pockets WHERE sha=?',(h,)).fetchone()
            if row:
                p=torch.load(io.BytesIO(zlib.decompress(row[0])),map_location='cpu',weights_only=True)
                g=p['graph']
                check(torch.equal(g['x'][:,0],p['element'].float()) and
                      (p['element'][g['node_entity']==5]==6).all().item(),'protein radii or CA mismatch')
                return p
        raise KeyError(h)

    def get(self,h):
        return self.pocket(h)

    def record(self,r,deco=False):
        check(r['pocket'] in self.allow,'unapproved CD record')
        if deco:
            check(not self.test,'development labels disabled')
            (raw,)=self.decor.execute('select payload from examples where uid=?',(r['uid'],)).fetchone()
            x=pickle.loads(zlib.decompress(raw))
        else:
            x=reader.get_example(self.link,r['original'],int(r['id']))
        check(x['pocket_sha256']==r['pocket'] and x['inchi14']==r['inchi14'] and x['split']==r['original']
              and x['id']==int(r['id']) and str(x['parent'])==r['parent'] and x['full_hit'] and not x['quarantined'],
              'CD join failed')
        return x

    def geom_record(self,rng):
        idx=self.geomids[int(rng.integers(len(self.geomids)))]
        x=reader.get_example(self.geom,'train',idx)
        check(x['id']==idx and x['split']=='train' and not x['quarantined'] and not x['pocket_sha256'],'GEOM join')
        return x

    def pose(self,r,training=True):
        x=self.record(r)
        m=molecule(self.sol.bank,x['keys'],x['edges'],x['xyz'])
        return pose_graph(m,self.pocket(r['pocket'])['graph'],x['id'],training)

    def linker(self,x,rot,T,t):
        g=self.pocket(x['pocket_sha256'])['graph'] if x['pocket_sha256'] else arm.empty_protein()
        layout=self.sol.layouts.get(tuple(x['keys']))
        return place(layout,NS(graph=g,xyz=g['pos']),rot,T,t),edge_ids(layout,x['edges'])

    def deco(self,r,rng=None):
        x=self.record(r,True)
        o=observe(x,self,rng)
        o.probe,_=probes(o,x)
        o.target=torch.as_tensor(x['target_dec'],dtype=torch.long)
        o.raw=x
        return o

    def editor(self,x,rot,T,t,kind,rng):
        h=x['pocket_sha256']
        g=self.pocket(h)['graph']
        bag=[self.ids[k] for k in x['keys']]
        v=NS(h=h,bag=bag,target=bag.copy(),edges=x['edges'],T=T.numpy(),rot=rot.numpy(),t=t,g=g,
             rp=rad(g['x'][:,0].tolist()),center=g['pos'][g['node_entity']==4].mean(0).numpy(),y=[0]*len(bag))
        v=self.corrupt(v,kind,rng)
        if v is None or (kind==1 and not v.actual):
            return None
        return self.editor_features(v)

    def editor_features(self,v):
        layout=self.layout(tuple(v.bag))
        o=place(layout,NS(graph=v.g,xyz=v.g['pos']),torch.from_numpy(v.rot).float(),torch.from_numpy(v.T).float(),v.t)
        # Rigid metadata and local health descriptors are recomputed before
        # casting at the decoder boundary, including the actual direction tips.
        v.rot=v.rot.astype('f8',copy=False)
        v.T=v.T.astype('f8',copy=False)
        v.center=v.g['pos'][v.g['node_entity']==4].double().mean(0).numpy()
        points=self.xyz(v)
        o.core_pos=torch.from_numpy(np.concatenate(points))
        o.tips=torch.from_numpy(np.concatenate([self.body[c]['tip'].numpy()@rot.T+t
                                for c,rot,t in zip(v.bag,v.rot,v.T)]))
        o.graph.ref_pos=torch.cat([o.pocket_pos.double(),o.core_pos])
        v.geo=torch.tensor([self.physical(v,i,points)[0] for i in range(len(points))],dtype=torch.float32)
        v.sizes=list(map(len,points))
        v.degrees=list(map(len,nodes(v.edges,len(v.bag))))
        check(torch.isfinite(v.geo).all().item(),'nonfinite geometry')
        return o,v

    @lru_cache(128)
    def layout(self,bag):
        b=[self.body[c] for c in bag]
        sizes=np.array([len(x['q']) for x in b])
        def cat(k):return torch.cat([x[k] for x in b])
        return NS(q=cat('q'),x=cat('x'),attr=cat('attr'),tips=cat('tip'),
            edge=torch.cat([x['edge']+int(off) for x,off in zip(b,sizes.cumsum()-sizes)],1),
            atom_fragment=torch.from_numpy(np.repeat(np.arange(len(b)),sizes)),
            site_atom=torch.arange(int(sizes.sum())),
            candidate_site=torch.from_numpy(np.concatenate([self.atoms[c]+off for c,off in zip(bag,sizes.cumsum()-sizes)])))
    @lru_cache(10000)
    def directions(self,c,d):
        # Deterministic subset of jointly supported distinct endpoint assignments.
        out=[]
        for pat in self.body[c]['patterns']:
            if len(pat)<d:continue
            for a in itertools.permutations(pat,d):
                if all(n<=self.sol.cap[c][k] for k,n in Counter(self.atoms[c][list(a)]).items()):out.append(a)
                if len(out)>=64:break
            if len(out)>=64:break
        require(bool(out),'no compatible port pattern')
        return np.array(out)
    def align_replacement(self,c_old,c_new,T_old,R_old,linked_anchors):
        # Kabsch in the old local frame. A proper rotation even for rank-one ports.
        d=len(linked_anchors)
        if not d:return T_old.copy(),R_old.copy(),[],None
        ids=self.directions(c_new,d)
        vs=unit(self.vec[c_new][ids])
        dest=unit(self.vec[c_old][list(linked_anchors)])
        src=self.q[c_new][self.atoms[c_new][ids]]
        old=self.q[c_old][self.atoms[c_old][list(linked_anchors)]]
        cov=vs.transpose(0,2,1)@dest+np.float32(.17)*(src.transpose(0,2,1)@old)
        u,s,vh=np.linalg.svd(cov)
        u[:,:,-1]*=np.sign(np.linalg.det(u@vh))[:,None]
        Q=u@vh
        val=((vs@Q)*dest).sum(2).mean(1)-.06*((src@Q-old)**2).sum(2).mean(1)
        j=val.argmax();rot=R_old@Q[j].T
        new=T_old+self.q[c_old].mean(0)@R_old.T-self.q[c_new].mean(0)@rot.T
        return new,rot,ids[j].tolist(),float(((vs[j]@Q[j])*dest).sum(1).mean())
    def substitute(self,x,i,c):
        bag=x.bag.copy();edges=[list(e) for e in x.edges]
        T=x.T.copy();R0=x.rot.copy()
        ln=nodes(edges,len(bag))[i]
        T[i],R0[i],dirs,cos=self.align_replacement(bag[i],c,T[i],R0[i],[e[4] for e in ln])
        bag[i]=int(c)
        for (j,*_),u in zip(ln,dirs):
            k=int(i!=edges[j][0]);edges[j][1+2*k]=int(self.atoms[c][u]);edges[j][4+k]=u
        return NS(**{**vars(x),'T':T,'rot':R0,'bag':bag,'edges':edges,'cos':cos,'u':int(i),'dirs':dirs})
    def xyz(self,x):
        return [self.q[c]@r.T+t for c,r,t in zip(x.bag,x.rot,x.T)]
    def physical(self,x,i,points=None):
        pts=self.xyz(x) if points is None else points
        c=x.bag[i];p=pts[i];g=x.g
        dp=norm(p[:,None]-g['pos'].numpy()[None])
        sums=self.r[c][:,None]+x.rp[None]
        energy=[(np.maximum(0,f*sums-dp)**2).sum() for f in (.75,.85,.90)]
        inc=nodes(x.edges,len(x.bag))[i]
        # Ignore exactly the intended covalent pair, never a whole neighbouring fragment.
        others=np.concatenate([v for j,v in enumerate(pts) if j!=i])
        intra=norm(p[:,None]-others[None])
        errs=[];cos=[]
        for j,k,a,b,d in inc:
            col=sum(len(v) for m,v in enumerate(pts[:k]) if m!=i)+b
            intra[a,col]=99.
            v=self.vec[c][d]@x.rot[i].T;w=pts[k][b]-p[a]
            errs.append(abs(norm(w)-norm(v)));cos.append(float(unit(w)@unit(v)))
        near=float(intra.min())
        av=[dp.min(),*energy,near,len(p)/20,self.deg[c]/4,len(inc)/4,norm(p.mean(0)-x.center)/15,self.neg['rg'][c]/5,max(errs,default=0.),min(cos,default=1.)]
        return av,float((np.maximum(0,1.80-intra)**2).sum())
    def corrupt(self,x,kind,rng):
        if not kind:return x
        links=nodes(x.edges,len(x.bag))
        for i in rng.permutation(len(x.bag)).tolist():
            d=len(links[i])
            cand=np.flatnonzero(self.neg['pool'][kind-1,d-1,x.bag[i]])
            if not len(cand):continue
            best=None
            for c in rng.choice(cand,min(8 if kind==1 else 24,len(cand)),replace=False):
                y=self.substitute(x,i,int(c));g,over=self.physical(y,i)
                y.actual=bool(g[2]>.05 or g[4]<1.8)
                y.y[i]=kind
                if kind==2:
                    if g[0]>=1.80 and g[4]>=1.80:return y
                else:
                    if y.actual:return y
                    score=g[2]+over
                    if best is None or score>best[0]:best=score,y
                x.y[i]=0
            if best is not None:
                best[1].y[i]=kind
                return best[1]
        return None
