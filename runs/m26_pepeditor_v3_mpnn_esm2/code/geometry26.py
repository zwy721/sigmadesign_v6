"""Geometry for a single residue graph. Indexing is relative to the canonical protein frame."""
from safety import *
import numpy as np
from functools import lru_cache
from types import SimpleNamespace as NS
from cone import unit,angle
from pep_data import rotamer,ALPHA
from scipy.spatial.distance import cdist

@lru_cache(32)
def cached(key):
    p=W/'esm2_cache'/(key+'.npy')
    return np.load(p,allow_pickle=False,mmap_mode='r')
@lru_cache(192)
def metadata(key):
    return read(W/'meta'/(key+'.json'))['rows']
def receptor(rows,with_esm):
    ids=np.array([x['aa'] for x in rows])
    assert len(rows)>0 and np.min(ids)>=0 and np.max(ids)<=20
    seq=np.array([x['index'] for x in rows])
    chain=np.unique([x['chain'] for x in rows],return_inverse=True)[1]
    esm=None
    if with_esm and 'window' in rows[0]:
        esm=np.stack([cached(r['window'])[r['offset']] for r in rows])
    return NS(aa=ids,index=seq,chain=chain,atoms=[r['atoms'] for r in rows],side=[r['side'] for r in rows],esm=esm)
def frame_at(t):
    u=unit(t[:,0]-t[:,1])
    w=unit(np.cross(u,t[:,2]-t[:,1]))
    return np.stack([u,np.cross(w,u),w],1)
def triads(pos,groups,peptide=False):
    idx=np.array([[r.get(a,-1) for a in ('N','CA','C','O','CB')] for r in groups])
    t=pos[idx].copy()
    # The training and validation pockets have all four backbone atoms. For a
    # cropped input use only other observed atoms to construct a missing axis.
    if (idx[:,:3]<0).any():
        for j in np.where((idx[:,:3]<0).any(1))[0]:
            use=np.flatnonzero(idx[j,:3]>=0)
            check(len(use)>0,'empty residue')
            origin=t[j,use[0]].copy()
            nearest=pos[np.argsort(np.linalg.norm(pos-origin,axis=1),kind='stable')]
            u=unit((t[j,use[1]] if len(use)>1 else nearest[1])-origin)
            v=unit(next(v-u*(v@u) for v in nearest-origin if np.linalg.norm(np.cross(u,v))>.3))
            if idx[j,1]<0:t[j,1]=origin+1.46*v
            if idx[j,0]<0:t[j,0]=t[j,1]+1.46*(v if idx[j,1]>=0 else u)
            if idx[j,2]<0:t[j,2]=t[j,1]+1.52*(v if idx[j,1]>=0 else -.5*v+.86*u)
    fr=frame_at(t)
    check(np.min(np.linalg.det(fr))>.99999,'residue frame')
    miss=idx[:,3]<0
    t[miss,3]=t[miss,2]+1.23*unit(t[miss,2]-t[miss,1]+fr[miss,0])
    virtual=t[:,1]+rotamer('A')['CB']@fr
    use=(idx[:,4]<0)|peptide
    t[use,4]=virtual[use]
    return t,fr
def assemble(x,rec):
    p,L=x.P,x.aa
    xyz=x.graph.ref_pos.numpy().astype(np.float64)
    prot=xyz[:p]
    pep=xyz[p:p+x.N]
    t,fr=triads(pep,x.index,True)
    r,rf=triads(prot,rec.atoms)
    ca,cb=t[:,1],t[:,4]
    closest=cdist(r[:,[1,4]].reshape(-1,3),t[:,[1,4]].reshape(-1,3)).reshape(len(r),2,-1).min((1,2))
    ix=np.argsort(closest,kind='stable')[:48]
    K=len(ix);V=L+K
    rr=r[ix]
    axes=unit(cb-ca)
    arm=unit(np.cross(axes,fr[:,0]))
    points=np.concatenate([ca[:,None]+axes[:,None]*np.array([2.,3.5,5.,6.5])[None,:,None],
           ca[:,None]+4*axes[:,None]+arm[:,None]*np.array([-2.,2.])[None,:,None]],1)
    gap=cdist(points.reshape(-1,3),prot).reshape(L,6,p)
    radius=1.7+x.rp.numpy()
    b=np.zeros((V,32))
    n,c=t[:,0],t[:,2]
    b[1:L,:2]=angle(c[:-1],n[1:],ca[1:],c[1:])
    b[:L-1,2:4]=angle(n[:-1],ca[:-1],c[:-1],n[1:])
    b[1:L,4:6]=angle(ca[:-1],c[:-1],n[1:],ca[1:])
    b[1:L,6]=b[:L-1,7]=np.linalg.norm(np.diff(ca,axis=0),axis=1)/4.
    b[:L,8]=np.arange(L)/max(1,L-1);b[0,9]=b[L-1,10]=1
    b[:L,11:29]=np.concatenate([gap.min(-1)/8.,*[np.maximum(q*radius-gap,0).max(2) for q in (.75,.85)]],1)
    env=cdist(rr[:,1],prot)
    b[L:,29]=(env<6).sum(1)/100;b[L:,30]=(env<10).sum(1)/400;b[L:,31]=1.
    T=np.concatenate([t,rr]);F=np.concatenate([fr,rf[ix]])
    # Incoming edges, sorted by destination. Self included for peptide nodes.
    k=min(K-1,16)
    dist=cdist(rr[:,1],rr[:,1]);np.fill_diagonal(dist,np.inf)
    knn=np.argsort(dist,axis=1,kind='stable')[:,:k]+L
    dst=np.repeat(np.arange(V),[V]*L+[L+k]*K)
    src=np.concatenate([np.tile(np.arange(V),L),np.column_stack([np.tile(np.arange(L),(K,1)),knn]).ravel()])
    pair=cdist(T.reshape(-1,3),T.reshape(-1,3)).reshape(V,5,V,5).transpose(0,2,1,3)[dst,src].reshape(-1,25)
    pose=(T[src][:,[1,4]]-T[dst,1,None])@F[dst].transpose(0,2,1)
    rot=F[dst]@F[src].transpose(0,2,1)
    side=np.zeros((len(dst),10))
    ids=[rec.side[i] for i in ix]
    if sum(map(len,ids)):
        mask=src>=L
        ns=max(map(len,ids))
        slots=np.array([q+[-1]*(ns-len(q)) for q in ids])
        valid=slots>=0
        xx=prot[slots]
        distance=cdist(T[:,[4,1]].reshape(-1,3),xx.reshape(-1,3)).reshape(V,2,K,ns)
        distance=np.where(valid,distance,np.inf)
        h=dst[mask];j=src[mask]-L
        mind=distance.min(-1).transpose(0,2,1)[h,j]
        side[mask,:2]=np.where(np.isfinite(mind),mind/10,0.)
        ctr=(xx*valid[:,:,None]).sum(1)/np.maximum(valid.sum(1,keepdims=True),1)
        side[mask,2:5]=np.einsum('bij,bj->bi',F[h],ctr[j]-T[h,1])/10*valid.any(1)[j,None]
        d=distance[h,0,j]
        side[mask,5:7]=np.stack([(d<4.5).sum(1),(d<6.5).sum(1)],1)/8.
        num=x.graph.x[:p,0].numpy()[slots]
        near=d<6.5
        side[mask,7]=(near*np.isin(num[j],[7,8])).sum(1)/4
        side[mask,8]=(near*np.isin(num[j],[6,16])).sum(1)/8
        charge=np.array([1 if a in 'RKH' else -1 if a in 'DE' else 0 for a in ALPHA+'X'])
        side[mask,9]=charge[rec.aa[ix[j]]]*near.any(1)
    typ=(dst>=L)*2+(src>=L)
    ch=np.r_[-np.ones(L,dtype=int),rec.chain[ix]]
    ind=np.r_[np.arange(L),rec.index[ix]]
    sep=np.where(ch[dst]==ch[src],np.clip(ind[src]-ind[dst],-32,32)+32,65)
    groups=[[p+i for i in a.values()] for a in x.index]+[list(rec.atoms[i].values()) for i in ix]
    lens=np.array(list(map(len,groups)))
    geom=np.concatenate([pair,pose.reshape(-1,6)/10.,rot.reshape(-1,9),side],axis=1)
    check(np.isfinite(geom).all() and np.isfinite(b).all(),'nonfinite residue geometry')
    return NS(node=b.astype('f4'),edge=geom.astype('f4'),typ=typ,sep=sep,dst=dst,src=src,
              sizes=np.bincount(dst),pool=np.concatenate(groups),lens=lens,aa=rec.aa[ix],
              esm=None if rec.esm is None else rec.esm[ix],L=L,K=K,t=T)
