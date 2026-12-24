"""Intrinsic backbone chemistry. All positions are observed positions in Å."""
import numpy as np
from pep_data import rotamer,ids
from safety import check
import torch
from torch import nn
from torch.nn import functional as F

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def angle(a,b,c,d):
    s=unit(c-b)
    left=unit(np.cross(b-a,s))
    right=unit(np.cross(s,d-c))
    return np.stack([(np.cross(left,right)*s).sum(-1),(left*right).sum(-1)],-1)

def features(o):
    P=o.P
    coord=o.graph.ref_pos.numpy().astype(np.float64)
    p,y=coord[:P],coord[P:P+o.N]
    n,a,c=[y[[j[k] for j in o.index]] for k in ['N','CA','C']]
    u=unit(n-a)
    w=unit(np.cross(u,c-a))
    v=np.cross(w,u)
    frame=np.stack([u,v,w],1)
    cb=rotamer('A')['CB']@frame
    axis=unit(cb)
    tip=a+cb
    lateral=unit(np.cross(axis,u))
    probes=np.concatenate([a[:,None]+axis[:,None]*np.array([2.,3.5,5.,6.5])[None,:,None],
              a[:,None]+4.*axis[:,None]+lateral[:,None]*np.array([-2.,2.])[None,:,None]],axis=1)
    gap=np.linalg.norm(probes[:,:,None]-p,axis=-1)
    radii=1.70+o.rp.numpy()
    scan=np.concatenate([gap.min(-1),*[np.maximum(q*radii-gap,0).max(-1) for q in [.75,.85]]],1)
    # Backbone adjacency discriminates backbone N/O from charged side chain N/O.
    X=o.graph.x[:P].numpy()
    number=X[:,0]
    res=o.graph.residue_types[:P].numpy().reshape(P)
    ca=o.graph.node_entity[:P].numpy()==5
    nc=(np.linalg.norm(p[:,None]-p[ca],axis=-1)<1.70).any(1)
    co=(np.linalg.norm(p[:,None]-p[ca],axis=-1)<2.72).any(1)
    aromatic=(X[:,6]>0)|((X[:,7]>0)&np.isin(res,[8,13,17,18]))
    cls=np.stack([np.isin(number,[6,16]),number==7,number==8,
        (number==7)&np.isin(res,[1,8,11])&~nc,(number==8)&np.isin(res,[3,6])&~co,aromatic],-1)
    delta=p-tip[:,None]
    d=np.linalg.norm(delta,axis=-1)
    cos=(unit(delta)*axis[:,None]).sum(-1)
    loc=delta@frame.transpose(0,2,1)
    atom=np.concatenate([cos[...,None],loc],-1)
    env=[]
    for zone in [d<=4.5,(d>4.5)&(d<=8.5)]:
        weight=(zone/np.maximum(1.,d))[:,None]*cls.T
        count=weight.sum(-1,keepdims=True)
        env.append(np.concatenate([count,weight@atom/np.maximum(count,1e-10)],-1).reshape(o.aa,-1))
    prev=np.arange(o.aa)
    bb=np.zeros((len(a),11))
    bb[1:,:2]=angle(c[:-1],n[1:],a[1:],c[1:])
    bb[:-1,2:4]=angle(n[:-1],a[:-1],c[:-1],n[1:])
    bb[1:,4:6]=angle(a[:-1],c[:-1],n[1:],a[1:])
    bb[1:,6]=bb[:-1,7]=np.linalg.norm(np.diff(a,axis=0),axis=-1)
    bb[:,8]=prev/(len(a)-1)
    bb[0,9]=bb[-1,10]=1.
    k=np.argsort(d,axis=1,kind='stable')[:,:48]
    sub=lambda x:np.take_along_axis(x,k,1)
    return tuple(torch.from_numpy(np.ascontiguousarray(q)).float() for q in
        (np.concatenate([bb,scan,*env],-1),sub(d),sub(cos),np.linalg.norm(a[:,None]-a,axis=-1)))+(torch.from_numpy(k),)

def rbf(x,limit):
    return torch.exp(-((x[...,None]-torch.linspace(0,limit,16,device=x.device))/(limit/15))**2)

class Block(nn.Module):
    def __init__(self,local):
        super().__init__()
        self.local=local
        self.drop=nn.Dropout(.25)
        self.norm=nn.LayerNorm(192)
        self.q=nn.Linear(192,192)
        self.kv=nn.Linear(128 if local else 192,384,bias=False)
        self.out=nn.Linear(192,192)
        self.ff=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,512),nn.GELU(),nn.Dropout(.25),nn.Linear(512,192))
    def forward(self,x,mem,bias):
        h=self.norm(x)
        q=self.q(h).view(-1,4,48)
        k,v=self.kv(mem if self.local else h).chunk(2,-1)
        def reshape(z):
            z=z.view(*z.shape[:-1],4,48)
            return z if self.local else z[None]
        a=(reshape(k)*q[:,None]).sum(-1)/48**.5+bias
        y=(self.drop(a.softmax(1))[...,None]*reshape(v)).sum(1).flatten(1)
        x=x+self.drop(self.out(y))
        return x+self.drop(self.ff(x))

class PepEditorV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(256+89,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.25))
        self.near=nn.Linear(17,4,bias=False)
        self.cross=nn.ModuleList(Block(True) for _ in range(2))
        self.aa_cond_emb=nn.Embedding(21,192)
        self.rel=nn.Embedding(33,4)
        self.spatial=nn.Linear(16,4,bias=False)
        self.seq=nn.ModuleList(Block(False) for _ in range(3))
        self.critic=nn.Linear(192,2)
        self.aa_editor=nn.Linear(192,20)
    def inputs(self,h,x):
        feat,d,cos,dist,k=features(x)
        rows=h[x.P:x.P+x.N].split(list(map(len,x.index)))
        vec=torch.stack([torch.cat((q.mean(0),q.amax(0))) for q in rows])
        return torch.cat([vec,feat.to(h)],1),h[k.to(h.device)],d.to(h),cos.to(h),dist.to(h)
    def encode(self,h,x):
        v,mem,d,cos,dist=self.inputs(h,x)
        out=self.proj(v)
        valid=d<=8.5
        bias=self.near(torch.cat([rbf(d,8.5),cos[...,None]],-1))
        bias=bias.masked_fill(~valid[...,None],-1e8)
        mem=mem*valid[...,None]
        for layer in self.cross:out=layer(out,mem,bias)
        j=torch.arange(len(v),device=v.device)
        pair=self.rel((j[None]-j[:,None]).clamp(-16,16)+16)+self.spatial(rbf(dist,24.))
        return out,pair
    def decode(self,state,cond):
        v,bias=state
        out=v+self.aa_cond_emb(torch.as_tensor(cond,device=v.device))
        for layer in self.seq:out=layer(out,None,bias)
        return self.critic(out),self.aa_editor(out)
    def forward(self,hidden,obs):
        rows=[self.decode(self.encode(h,x),getattr(x,'cond',ids(x.seq))) for h,x in zip(hidden,obs,strict=True)]
        return tuple(torch.cat(t) for t in zip(*rows))


@torch.no_grad()
def rollout(head,state,L,sampler=None,order='NC',temperature=1.):
    cond=[20]*L
    out=[None]*L
    pos=[]
    for _ in range(L):
        logits=head.decode(state,cond)[1]/temperature
        check(torch.isfinite(logits).all(),'nonfinite AR logits')
        todo=[j for j,x in enumerate(cond) if x==20]
        j=todo[0] if order=='NC' else todo[int(logits[todo].softmax(-1).amax(1).argmax())]
        out[j]=logits[j]
        cond[j]=int(logits[j].argmax()) if sampler is None else sampler(logits[j],[cond[k] for k in pos])
        pos.append(j)
    return cond,torch.stack(out),pos

@torch.no_grad()
def autoreg(net,x,sampler=None,trace=False):
    local,_,h=net.production([x])
    state=net.pep_editor_head.encode(h[0],local[0])
    result=rollout(net.pep_editor_head,state,x.aa,sampler,net.order,net.temperature)
    return result if trace else result[:2]
