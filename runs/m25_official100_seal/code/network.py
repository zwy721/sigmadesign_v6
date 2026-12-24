"""M2.5 strict single-file load. The two inactive peptide heads retain their original state.
Only the shared backbone and four small-molecule heads are callable in this benchmark.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from unified_model import UnifiedModel
from safety import blocked
features=ids=blocked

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
    order='NC'
    temperature=1.
