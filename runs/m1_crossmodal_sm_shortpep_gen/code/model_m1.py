"""One state dict. New heads observe normalized invariants from the unmodified U1 backbone."""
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

def features(o):
    # Local frame, heavy atoms only. No reference sequence or original atom indices.
    pos=o.graph.ref_pos.double()
    d=torch.cdist(pos[o.P:o.P+o.N],pos[:o.P],compute_mode='donot_use_mm_for_euclid_dist')
    r=o.rl.double()[:,None]+o.rp.double()
    out=[]
    for i,idx in enumerate(o.index):
        j=list(idx.values())
        a=d[j]
        out.append([float(a.min()),*[float((a.min(0).values<cut).sum())/scale for cut,scale in
                    [(3.5,10),(5.5,50),(8.,100)]],*[float(F.relu(s*r[j]-a).square().sum()) for s in (.75,.85)],
                    i/(o.aa-1),float(i==0),float(i+1==o.aa)])
    return torch.tensor(out,dtype=torch.float32)

class PepEditor(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(256+9,192),nn.LayerNorm(192),nn.SiLU())
        self.context=nn.TransformerEncoder(nn.TransformerEncoderLayer(192,4,512,.15,batch_first=True,norm_first=True),
                                          2,enable_nested_tensor=False)
        self.critic=nn.Linear(192,2)
        self.aa_editor=nn.Linear(192,20)
    def forward(self,h,obs):
        seq=[]
        for hidden,x in zip(h,obs,strict=True):
            rows=hidden[x.P:x.P+x.N].split(list(map(len,x.index)))
            vec=torch.stack([torch.cat((q.mean(0),q.amax(0))) for q in rows])
            seq.append(torch.cat((vec,features(x).to(vec)),-1))
        z,mask=pad(seq)
        c=self.context(self.proj(z),src_key_padding_mask=mask)[~mask]
        return self.critic(c),self.aa_editor(c)

class M1(UnifiedModel):
    def __init__(self,hp,chem,degree):
        super().__init__(hp,chem,degree)
        self.pep_bag_head=PepBag()
        self.pep_editor_head=PepEditor()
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
    net=M1(doc['hp'],state['editor_head.chem'],state['editor_head.degree'])
    missing,extra=net.load_state_dict(state,strict=final)
    check(not extra and (not missing if final else set(missing)=={k for k in net.state_dict() if k.startswith('pep_')}),
          'incomplete state dict')
    loaded=net.state_dict()
    check(all(torch.equal(loaded[k],q) for k,q in state.items()),'state mismatch')
    check(not net.backbone.ligand_ligand_interactions and len(list(net.backbone.parameters()))==948,'backbone')
    net.denoiser.diffuser._so3_diffuser.set_device(dev)
    return net.to(dev).stage(0)
