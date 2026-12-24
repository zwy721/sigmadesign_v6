"""One state dict. New heads observe normalized invariants from the unmodified U1 backbone."""
from cone import PepEditorV2,features,autoreg
from safety import *
from pep_data import ALPHA,ids,jitter
from unified_model import UnifiedModel
from objectives import finite
import torch,numpy as np
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.nn import functional as F

BOS,EOS,PAD=20,21,22
def pad(values):
    x=pad_sequence(values,batch_first=True)
    mask=torch.arange(x.size(1),device=x.device)[None]>=torch.tensor(list(map(len,values)),device=x.device)[:,None]
    return x,mask

class PepBag(nn.Module):
    def __init__(self):
        super().__init__()
        self.null=nn.Parameter(torch.randn(1,128)*.02)
        self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,512,.2,batch_first=True,norm_first=True),
                                       2,enable_nested_tensor=False)
        self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(128,4,512,.2,batch_first=True,norm_first=True),4)
        self.emb=nn.Embedding(23,128,padding_idx=PAD)
        self.length=nn.Embedding(7,128)
        self.pos=nn.Parameter(torch.randn(10,128)*.02)
        self.out=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,23))
    def forward(self,hidden,prefix,L,drop=None):
        mem,mask=pad([self.null if drop is not None and drop[i] else h.detach() for i,h in enumerate(hidden)])
        mem=self.enc(mem,src_key_padding_mask=mask)
        x=pad_sequence([torch.tensor([BOS]+p,device=mem.device) for p in prefix],batch_first=True,padding_value=PAD)
        size=x.size(1)
        lengths=torch.tensor([int(v)-3 if v else 0 for v in L],device=x.device)
        z=self.emb(x)+self.pos[:size]+self.length(lengths)[:,None]
        causal=torch.ones(size,size,device=x.device,dtype=torch.bool).triu(1)
        return self.out(self.dec(z,mem,tgt_mask=causal,memory_key_padding_mask=mask,tgt_key_padding_mask=x==PAD))

class M2(UnifiedModel):
    def __init__(self,hp,chem,degree):
        super().__init__(hp,chem,degree)
        self.pep_bag_head=PepBag()
        self.pep_editor_head=PepEditorV2()
    def stage(self,n):
        self.eval().requires_grad_(False)
        if n==1:
            for m in [self.pep_bag_head,self.pep_editor_head]:m.train().requires_grad_(True)
        elif n==2:self.train().requires_grad_(True)
        return self
    def editing(self,obs):
        local,forces,h=self.production(obs)
        return self.pep_editor_head(h,local)
    def edit_loss(self,rows):
        obs,c,a=zip(*rows)
        jitter(self,obs)
        logits,aa=self.editing(obs)
        def loss(z,y):
            t=torch.tensor(sum(y,[]),device=z.device)
            return F.cross_entropy(z,t,reduction='sum')/(t!=-100).sum().clamp_min(1)
        return loss(logits,c)+loss(aa,a)
    def seq_loss(self,rows,rng,stress=False):
        obs,seq=zip(*rows)
        with torch.no_grad():_,h=self.encode(obs)
        drop=rng.random(len(rows))<.10
        if stress:drop[0]=True
        ys=[ids(s) for s in seq]
        z=self.pep_bag_head(h,ys,[len(s) if rng.random()>.15 else 0 for s in seq],drop)
        return torch.stack([F.cross_entropy(zz[:len(y)+1],torch.tensor(y+[EOS],device=z.device),label_smoothing=.05)
                                for zz,y in zip(z,ys)]).mean()

def load_model(dev,final=False):
    path=WEIGHT if final else U1
    fixed(path,read(LOCK)['sha256'] if final else SHA)
    doc=torch.load(path,map_location='cpu',weights_only=False)
    state=doc['model']
    net=M2(doc['hp'],state['editor_head.chem'],state['editor_head.degree'])
    missing,extra=net.load_state_dict(state,strict=final)
    check(not extra and (not missing if final else set(missing)=={k for k in net.state_dict() if k.startswith('pep_')}),
          'incomplete state dict')
    loaded=net.state_dict()
    check(all(torch.equal(loaded[k],q) for k,q in state.items()),'state mismatch')
    check(not net.backbone.ligand_ligand_interactions and len(list(net.backbone.parameters()))==948,'backbone')
    net.denoiser.diffuser._so3_diffuser.set_device(dev)
    return net.to(dev).stage(0)
