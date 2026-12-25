"""Sparse directed residue graph with edge updates and a permutation-causal peptide decoder."""
from geometry26 import assemble,receptor,metadata,NS
from safety import *
from model_m2 import M2
from pep_data import ids
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
D0=192
def mlp(n,d=D0):
    return nn.Sequential(nn.Linear(n,D0),nn.GELU(),nn.Linear(D0,d))
def seg(x,n,op='sum'):
    return torch.segment_reduce(x,op,lengths=n,unsafe=True)
class Layer(nn.Module):
    def __init__(self,enc):
        super().__init__()
        self.enc=enc
        self.norm=nn.LayerNorm(D0)
        self.en=nn.LayerNorm(D0)
        self.msg=mlp((3 if enc else 4)*D0,2*D0)
        self.ff=nn.Sequential(nn.Linear(D0,512),nn.GELU(),nn.Dropout(.2),nn.Linear(512,D0))
        self.drop=nn.Dropout(.2)
        self.post=nn.LayerNorm(D0)
        self.last=nn.LayerNorm(D0)
        if enc:
            self.up=mlp(3*D0)
            self.eout=nn.LayerNorm(D0)
    def forward(self,h,e,i,j,n,cond=None):
        h0=self.norm(h)
        if self.enc:inputs=(h0[i],h0[j],self.en(e))
        else:
            enc,past,emb=cond
            inputs=(h0[i],self.en(e),self.norm(torch.where(past[:,None],h[j],enc)),emb)
        value,gate=self.msg(torch.cat(inputs,-1)).chunk(2,-1)
        m=seg(gate.sigmoid()*value,n)*n[:,None].float().rsqrt()
        h=self.post(h+self.drop(m))
        h=self.last(h+self.drop(self.ff(h)))
        if not self.enc:return h
        e=self.eout(e+self.drop(self.up(torch.cat((h[i],e,h[j]),-1))))
        return h,e

class PepEditorV3(nn.Module):
    def __init__(self,esm):
        super().__init__()
        self.esm=esm
        self.rec_id=nn.Embedding(21,128)
        self.node=nn.Sequential(nn.Linear(256+32+128,D0),nn.LayerNorm(D0))
        self.edge_type=nn.Embedding(4,16)
        self.offset=nn.Embedding(66,32)
        self.edge=nn.Sequential(nn.Linear(400+15+10+48,D0),nn.LayerNorm(D0))
        self.encoder=nn.ModuleList([Layer(True) for _ in range(3)])
        self.seq=nn.Embedding(21,D0)
        self.decoder=nn.ModuleList([Layer(False) for _ in range(3)])
        self.aa_editor=nn.Linear(D0,20)
        self.critic=mlp(2*D0,2)
        if esm:
            self.evolution=nn.Sequential(nn.LayerNorm(1280),nn.Linear(1280,D0))
            self.null_esm=nn.Parameter(torch.randn(D0)*.02)
        self.context=None
    def encode_batch(self,hs,xs):
        dev=hs[0].device
        graphs=[assemble(x,x.rec if hasattr(x,'rec') else self.context) for x in xs]
        def tensor(x,dtype=torch.long):return torch.as_tensor(x,device=dev,dtype=dtype)
        def stack(k,dtype=torch.long):return tensor(np.concatenate([getattr(g,k) for g in graphs]),dtype)
        def shifted(k,sizes):
            return tensor(np.concatenate([getattr(g,k)+off for g,off in zip(graphs,np.r_[0,np.cumsum(sizes)[:-1]])]))
        aa=stack('aa')
        sizes=[g.L+g.K for g in graphs]
        idx=shifted('pool',list(map(len,hs)))
        m=torch.cat(hs)[idx]
        lens=stack('lens')
        lig=np.concatenate([np.arange(n)<g.L for n,g in zip(sizes,graphs)])
        pep=tensor(np.flatnonzero(lig));rec=tensor(np.flatnonzero(~lig))
        feat=m.new_zeros((sum(sizes),128))
        feat[rec]=self.rec_id(aa)
        h=self.node(torch.cat((seg(m,lens,'mean'),seg(m,lens,'max'),stack('node',torch.float),feat),-1))
        if self.esm:
            ctx=tensor(np.concatenate([g.esm if g.esm is not None else np.zeros((g.K,1280),'f2') for g in graphs]),torch.float)
            null=tensor(np.repeat([g.esm is None or getattr(x,'drop_esm',False) for x,g in zip(xs,graphs)],[g.K for g in graphs]),torch.bool)
            delta=torch.zeros_like(h)
            delta[rec]=torch.where(null[:,None],self.null_esm,self.evolution(ctx))
            h=h+delta
        geom=stack('edge',torch.float)
        rbf=torch.exp(-((geom[:,:25,None]-torch.linspace(0,20,16,device=dev))/(20/15)).square())
        e=self.edge(torch.cat((rbf.flatten(1),geom[:,25:],self.edge_type(stack('typ')),self.offset(stack('sep'))),-1))
        i=shifted('dst',sizes);j=shifted('src',sizes);n=stack('sizes')
        for layer in self.encoder:h,e=layer(h,e,i,j,n)
        # Only keep incoming peptide edges in the decoder. No target can modify a receptor.
        keep=tensor(np.flatnonzero(np.repeat(lig,np.concatenate([g.sizes for g in graphs]))))
        i=i[keep];j=j[keep]
        pos=tensor(np.maximum(0,np.cumsum(lig)-1))
        rec_src=tensor(~lig,torch.bool)[j]
        idx=tensor(np.maximum(0,np.cumsum(~lig)-1))
        return NS(h=h[pep],e=e[keep],i=pos[i],j=pos[j],n=n[pep],rec_src=rec_src,
                  enc=h[j],identity=aa[idx[j]],graphs=graphs)
    def encode(self,h,x):return self.encode_batch([h],[x])
    def decode(self,state,cond,ranks=None,visible=None):
        t=state
        device=t.h.device
        cond=torch.as_tensor(cond,dtype=torch.long,device=device)
        if ranks is None:ranks=torch.where(cond==20,len(cond),torch.arange(len(cond),device=device))
        else:ranks=torch.as_tensor(ranks,device=device)
        if visible is None:visible=torch.zeros_like(cond,dtype=torch.bool)
        else:visible=torch.as_tensor(visible,device=device,dtype=torch.bool)
        i,j=t.i,t.j
        past=(~t.rec_src)&(~visible[i])&(ranks[j]<ranks[i])
        known=past|(visible[i]&(i!=j))
        labels=torch.where(t.rec_src,t.identity,torch.where(known,cond[j],20))
        context=(t.enc,past,self.seq(labels))
        h=t.h
        for layer in self.decoder:h=layer(h,t.e,i,j,t.n,context)
        # Critic sees only the actual visible sequence. A masked site never sees its label.
        critic=self.critic(torch.cat((h,self.seq(torch.where(visible,cond,20))),1))
        return critic,self.aa_editor(h)
    def forward(self,hs,xs):
        state=self.encode_batch(hs,xs)
        cond=[];ranks=[];visible=[]
        for x in xs:
            cond.extend(getattr(x,'truth',ids(x.seq)))
            ranks.extend(getattr(x,'rank',list(range(x.aa))))
            visible.extend([getattr(x,'mode',0)!=1]*x.aa)
        return self.decode(state,cond,ranks,visible)

@torch.no_grad()
def rollout(head,state,L,sampler=None,order='NC',temperature=1.):
    check(len(state.h)==L and order in ('NC','confidence'),'AR length/order')
    out=[None]*L
    y=[20]*L;rank=[L]*L;pos=[]
    for q in range(L):
        logits=head.decode(state,y,rank)[1]/temperature
        check(torch.isfinite(logits).all(),'nonfinite AR logits')
        todo=[j for j in range(L) if y[j]==20]
        j=todo[0] if order=='NC' else todo[int(logits[todo].softmax(1).amax(1).argmax())]
        out[j]=logits[j];rank[j]=q
        y[j]=int(logits[j].argmax()) if sampler is None else int(sampler(logits[j],[y[k] for k in pos]))
        pos.append(j)
    return y,torch.stack(out),pos

@torch.no_grad()
def autoreg(net,x,sampler=None,trace=False):
    local,_,h=net.production([x])
    state=net.pep_editor_head.encode(h[0],local[0])
    v=rollout(net.pep_editor_head,state,x.aa,sampler,net.order,net.temperature)
    return v if trace else v[:2]

FROZEN=('backbone','bag_head','linker_head','editor_head','deco_head','pep_bag_head')
def hashes(net):
    result={}
    for name in FROZEN:
        block=getattr(net,name)
        check(not any(p.requires_grad for p in block.parameters()),'frozen parameter')
        result[name]={k:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,t in block.state_dict().items()}
    check(len(list(net.backbone.parameters()))==948 and not net.backbone.ligand_ligand_interactions,'backbone specification')
    return result
def base(dev,arm=None,path=INITIAL):
    if path==INITIAL:fixed(path,HASH0)
    doc=torch.load(path,map_location='cpu',weights_only=False)
    st=doc['model']
    net=M2(doc['hp'],st['editor_head.chem'],st['editor_head.degree'])
    if path!=INITIAL:
        check(arm==doc['arm'],'winner identity')
        net.pep_editor_head=PepEditorV3(arm=='V3b')
    net.load_state_dict(st,strict=True)
    net.order=doc['calibration']['order'];net.temperature=doc['calibration']['T']
    net.denoiser.diffuser._so3_diffuser.set_device(dev)
    if path==INITIAL and arm is not None:net.pep_editor_head=PepEditorV3(arm=='V3b')
    return net.eval().requires_grad_(False).to(dev)
