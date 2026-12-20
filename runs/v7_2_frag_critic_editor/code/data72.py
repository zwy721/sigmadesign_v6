"""Train-only corruptions and identical SE(3) observation code for terminals."""
from guard72 import *
import io,zlib,pickle,math
from functools import lru_cache
from types import SimpleNamespace as NS
import numpy as np
import torch,reader,linker,witness_b,vocab4
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator,rdMolDescriptors as md,Crippen
from rdkit.Contrib.SA_Score import sascorer
from force6 import BONDI
from protein4 import canonical
from sigmadesign5.connection_input import SCALE,place
M=2183
def cached(p,v):
    tmp=p.with_suffix('.part')
    torch.save(v,tmp);tmp.replace(p)
def load(p):return torch.load(p,weights_only=False,map_location='cpu')
def norm(x):return np.linalg.norm(x,axis=-1)
def unit(x):return x/np.maximum(norm(x)[...,None],np.float32(1e-7))
def rad(z):return np.array([BONDI.get(int(i),1.7) for i in z],np.float32)
def pools(sol,arr):
    start=time.perf_counter()
    fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    mol=[sol.bank.reference_mol(k) for k in sol.keys]
    for m in mol:Chem.GetSymmSSSR(m)
    bits=list(fp.GetFingerprints(mol,numThreads=2))
    heavy=np.array([m.GetNumHeavyAtoms() for m in mol])
    hb,ha,ar,tpsa,lp,sa=np.array([[md.CalcNumHBD(m),md.CalcNumHBA(m),md.CalcNumAromaticRings(m),md.CalcTPSA(m),Crippen.MolLogP(m),sascorer.calculateScore(m)] for m in mol],dtype='f').T
    xyz=[sol.bank.body(k)['q'].numpy() for k in sol.keys]
    rg=np.array([np.sqrt(((q-q.mean(0))**2).sum(1).mean()) for q in xyz])
    deg=arr['degree']
    require(np.array_equal(heavy,arr['heavy']) and np.allclose(arr['feat'][:,[3,4,5,6,7,12]],np.stack([ar,hb,ha,tpsa,lp,deg],1),atol=1e-4),'static feature drift')
    dh=heavy[None,:]-heavy[:,None];dr=rg[None,:]-rg[:,None]
    clash=((dh>=2)&(dh<=6))|(dr>.4)
    def diff(a):return a[None,:]-a[:,None]
    chem=(abs(dh)<=1)&(abs(dr)<=.35)&((abs(diff(hb+ha))>=2)|(diff(ar)!=0)|(diff(sa)>=1.)|(diff(lp)>=1.5))
    for i,row in enumerate(chem):
        ids=np.flatnonzero(row)
        if len(ids):row[ids]=np.asarray(DataStructs.BulkTanimotoSimilarity(bits[i],[bits[j] for j in ids]))<.35
    # Degree-indexed bit masks in memory. Zero degree can never occur on a tree.
    allowed=deg[None,:]>=np.arange(1,1+deg.max())[:,None]
    pool=np.stack([clash,chem])[:,None,:,:]&allowed[None,:,None,:]
    seconds=time.perf_counter()-start
    data=dict(heavy=heavy,degree=deg,rg=rg,hbd=hb,hba=ha,aromatic=ar,tpsa=tpsa,logp=lp,sa=sa,morgan=[b.ToBinary() for b in bits],pool=pool)
    cached(BIG/'pools.pt',data)
    write('POOLS.json',dict(seconds=seconds,within_5s=seconds<5,candidates=pool.sum((2,3)).tolist(),empty= (~pool.any(3)).sum(2).tolist(),sha=sha(BIG/'pools.pt')))
    return data
def nodes(edges,n):
    links=[[] for _ in range(n)]
    for j,(i,a,k,b,d,e) in enumerate(edges):
        links[i].append((j,k,a,b,d));links[k].append((j,i,b,a,e))
    return links
class Source:
    def __init__(self,rosters):
        self.rs=rosters
        self.allow={r['pocket'] for s in ('train','val_select') for r in rosters[s]}
        self.db=reader.connect(B,'cd_linker_bare')
        self.pdb=[reader.connect(V/'runs/crossdocked2020/data/train','official'),reader.connect(D/'runs/v6_1_decoration','additional_pockets')]
        vocab4.R=A
        self.sol=witness_b.Solver()
        self.keys=self.sol.keys;self.ids={k:i for i,k in enumerate(self.keys)}
        self.arr=dict(np.load(A/'core_static.npz'))
        self.deg=self.arr['degree']
        require([(int(r['id']),r['key'],int(r['max_deg'])) for r in table('vocabulary')]==list(zip(range(M),self.keys,self.deg)),'vocabulary')
        self.body=[self.sol.bank.body(k) for k in self.keys]
        if (R/'POOLS.json').is_file():
            require(sha(BIG/'pools.pt')==read('POOLS.json')['sha'],'pools changed')
            self.neg=load(BIG/'pools.pt')
        else:self.neg=pools(self.sol,self.arr)
        self.q=[b['q'].numpy() for b in self.body]
        self.atoms=[np.array(a,dtype=int) for a in self.sol.atoms]
        self.vec=[b['tip'].numpy()-q[a] for b,q,a in zip(self.body,self.q,self.atoms)]
        self.r=[rad(b['x'][:,0].tolist()) for b in self.body]
    @lru_cache(512)
    def pocket(self,h):
        require(h in self.allow,'attempt to use a pocket outside split')
        for db in self.pdb:
            row=db.execute('SELECT payload FROM pockets WHERE sha=?',(h,)).fetchone()
            if row:return torch.load(io.BytesIO(zlib.decompress(row[0])),map_location='cpu',weights_only=True)
        raise KeyError(h)
    def example(self,r):
        x=reader.get_example(self.db,r['original'],int(r['id']))
        require(x['pocket_sha256']==r['pocket'] and x['inchi14']==r['inchi14'] and x['split']==r['original'] and x['full_hit'] and not x['quarantined'] and len(x['keys'])==int(r['n']),'CD cache mismatch')
        return x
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
    def synthetic(self,enc,part,kinds,key,used=None):
        rng=np.random.default_rng(seed('draw',key))
        result=[None]*len(kinds)
        # For impossible chemistry draws, redraw within the same split and same class.
        for trial in range(128):
            idx=[j for j,v in enumerate(result) if v is None]
            if not idx:break
            records=[]
            for j in idx:
                while True:
                    r=self.rs[part][rng.integers(len(self.rs[part]))]
                    if used is None or r['id'] not in used:break
                if used is not None:used.add(r['id'])
                records.append(self.example(r))
            ts=torch.tensor(rng.uniform(.005,.06,len(idx)),dtype=torch.float32)
            poses=linker.noise(enc,[NS(r=x) for x in records],ts)
            for j,r,(rot,T,t) in zip(idx,records,poses):
                h=r['pocket_sha256'];pk=self.pocket(h);g=pk['graph'];bag=[self.ids[v] for v in r['keys']]
                x=NS(id=int(r['id']),h=h,bag=bag,target=bag.copy(),edges=r['edges'],T=T.numpy(),rot=rot.numpy(),t=t,g=g,
                     rp=rad(pk['element'].tolist()),center=g['pos'][g['node_entity']==4].mean(0).numpy(),y=[0]*len(bag),u=-1,real=False)
                result[j]=self.corrupt(x,kinds[j],rng)
        require(all(result),'unfillable class')
        return result
    @lru_cache(512)
    def layout(self,bag):
        # No candidate-to-candidate edge enumeration is needed by the frozen encoder.
        b=[self.body[c] for c in bag]
        sizes=np.array([len(x['q']) for x in b])
        def cat(k):return torch.cat([x[k] for x in b])
        return NS(q=cat('q'),x=cat('x'),attr=cat('attr'),tips=cat('tip'),
            edge=torch.cat([x['edge']+int(off) for x,off in zip(b,sizes.cumsum()-sizes)],1),
            atom_fragment=torch.from_numpy(np.repeat(np.arange(len(b)),sizes)),
            site_atom=torch.arange(int(sizes.sum())),
            candidate_site=torch.from_numpy(np.concatenate([self.atoms[c]+off for c,off in zip(bag,sizes.cumsum()-sizes)])))
    def observe(self,x):
        # As in v6-4a, estimate the frame from real protein nodes alone in extended
        # precision to stabilize the basis. Cast back before any model or feature calculation.
        g=x.g
        pos,center,Q,_=canonical(g['pos'],g['node_entity']==4)
        T=((torch.as_tensor(x.T).double()-center)@Q).float()
        rot=(Q.T@torch.as_tensor(x.rot).double()).float()
        layout=self.layout(tuple(x.bag))
        o=place(layout,NS(graph=dict(g,pos=pos),xyz=pos),rot,T,x.t)
        o.stream=seed('fragment',x.h)
        a=NS(**{**vars(x),'T':T.numpy(),'rot':rot.numpy(),'g':dict(g,pos=pos),'center':np.zeros(3,np.float32)})
        points=self.xyz(a)
        geo=np.array([self.physical(a,i,points)[0] for i in range(len(points))],dtype='f')
        require(np.isfinite(geo).all(),'nonfinite geometry')
        return o,torch.from_numpy(geo),torch.tensor(np.stack([p.mean(0) for p in points]))
