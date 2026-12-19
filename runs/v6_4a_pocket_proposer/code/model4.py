"""PocketCoreProposer. The decoder receives only a causal prefix and masked memory."""
from base4 import R,read,sha
import numpy as np,torch
from torch import nn
import torch.nn.functional as fn
M,BOS,EOS,PAD,EOS_C,IGNORE=2183,2183,2184,2185,2183,-100
D,H=256,8

def encode_targets(bags):
    # Decoder inputs are BOS + prefix. Labels are subsequent core IDs, then EOS.
    v=np.full((len(bags),11),PAD,dtype=np.int64)
    y=np.full_like(v,IGNORE);v[:,0]=BOS
    for j,bag in enumerate(bags):
        n=len(bag)
        assert 2<=n<=10 and min(bag)>=0 and max(bag)<M
        v[j,1:n+1]=bag;y[j,:n]=bag;y[j,n]=EOS_C
    return torch.from_numpy(v),torch.from_numpy(y)

def classes_to_tokens(c):
    return torch.where(c==EOS_C,EOS,c)

def mlp(d,mid=D):
    return nn.Sequential(nn.Linear(d,mid),nn.GELU(),nn.Linear(mid,D))

class Attention(nn.Module):
    def __init__(self,drop):
        super().__init__()
        self.q=nn.Linear(D,D);self.kv=nn.Linear(D,D*2);self.out=nn.Linear(D,D)
        self.drop=nn.Dropout(drop)
    def forward(self,x,m,keep,bias=None):
        b,l,_=x.shape
        def split(v):return v.reshape(b,-1,H,D//H).transpose(1,2)
        k,v=self.kv(m).chunk(2,-1)
        a=(split(self.q(x))@split(k).transpose(-1,-2))*((D//H)**(-.5))
        if bias is not None:a=a+bias
        a=a.masked_fill(~keep,-torch.inf)
        w=self.drop(a.softmax(-1))
        return self.out((w@split(v)).transpose(1,2).reshape(b,l,D))
class Layer(nn.Module):
    def __init__(self,decoder,drop=.1):
        super().__init__()
        self.a=Attention(drop);self.n1=nn.LayerNorm(D)
        if decoder:self.b=Attention(drop);self.n2=nn.LayerNorm(D)
        self.n3=nn.LayerNorm(D)
        self.ff=nn.Sequential(nn.Linear(D,1024),nn.GELU(),nn.Dropout(drop),nn.Linear(1024,D))
        self.drop=nn.Dropout(drop)
    def forward(self,x,keep,bias=None,mem=None,visible=None):
        v=self.n1(x)
        x=x+self.drop(self.a(v,v,keep,bias))
        if mem is not None:x=x+self.drop(self.b(self.n2(x),mem,visible))
        return x+self.drop(self.ff(self.n3(x)))

class PocketCoreProposer(nn.Module):
    def __init__(self,mode,arrays,mu,std,frequency):
        super().__init__()
        assert mode in ('EqV2','GeomOnly')
        self.mode=mode
        def buf(name,arr):self.register_buffer(name,torch.as_tensor(arr),persistent=False)
        buf('heavy',arrays['heavy']);buf('deg',arrays['degree']);buf('rank',arrays['rank'])
        z=arrays['feat'].copy()
        weight=np.asarray(frequency,dtype=float);weight/=weight.sum()
        mean=weight@z[:,:14]
        scale=np.sqrt(weight@np.square(z[:,:14]-mean))
        z[:,:14]=(z[:,:14]-mean)/np.where(scale<1.e-5,1.,scale)
        buf('chem',z);buf('mu',np.array(mu,np.float32));buf('std',np.array(std,np.float32))
        buf('centers',torch.linspace(0,23.,24));buf('triangle',torch.ones(11,11,dtype=torch.bool).tril())
        self.entity=nn.Embedding(6,16);self.residue=nn.Embedding(32,16)
        self.pocket_proj=mlp(128+10+16+16+1+3+5)
        self.rbf=nn.Linear(24,H,bias=False)
        self.enc=nn.ModuleList([Layer(False) for _ in range(2)])
        self.enorm=nn.LayerNorm(D)
        self.null_pocket=nn.Parameter(torch.randn(1,1,D)*.02)
        self.aux=nn.Linear(D,2)
        self.e_id=nn.Embedding(PAD+1,D,padding_idx=PAD)
        self.e_chem=mlp(270)
        self.pos=nn.Embedding(11,D)
        self.progress=nn.Linear(3,D)
        self.decoder=nn.ModuleList([Layer(True) for _ in range(4)])
        self.norm=nn.LayerNorm(D)
        self.classifier=nn.Linear(D,M+1)
        self.w_chem=nn.Linear(270,D,bias=False)
        # Only scale initial weights. The logit formula itself has no scaling.
        with torch.no_grad():
            self.w_chem.weight.mul_(.0625)
            self.e_id.weight.mul_(.1);self.pos.weight.mul_(.1)
    def memory(self,packed,mask,real):
        b=real.shape[0]
        if packed is None:
            # Null-only batch never constructs a protein graph or any size field.
            mem=self.null_pocket.expand(b,1,-1)
            keep=torch.ones((b,1),device=real.device,dtype=torch.bool)
        else:
            mask=mask&real[:,None]
            clean=packed.masked_fill(~mask[:,:,None],0.)
            h=clean[:,:,:128] if self.mode=='EqV2' else torch.zeros_like(clean[:,:,:128])
            coords=clean[:,:,128:131]
            z=(clean-self.mu)/self.std
            emb=torch.cat((h,z[:,:,131:141],self.entity(clean[:,:,141].long()),self.residue(clean[:,:,142].long()),z[:,:,143:]),-1)
            p=self.pocket_proj(emb)
            # Force a defined dummy attention row for Null, then replace the whole memory.
            keep=mask.clone();keep[:,0]=True
            dist=torch.cdist(coords,coords,compute_mode='donot_use_mm_for_euclid_dist')
            basis=torch.exp(-.5*(dist[:,:,:,None]-self.centers).square())
            bias=self.rbf(basis).permute(0,3,1,2)
            for layer in self.enc:p=layer(p,keep[:,None,None,:],bias=bias)
            mem=torch.where(real[:,None,None],self.enorm(p),self.null_pocket)
            mem=mem.masked_fill(~keep[:,:,None],0.)
        pool=mem.sum(1)/keep.sum(1,keepdim=True).to(mem.dtype)
        return mem,keep,self.aux(pool)
    def prefix(self,v):
        tok=v.clamp(max=M-1)
        core=(v<M)
        n=core.long().cumsum(1)
        heavy=(self.heavy[tok]*core).cumsum(1)
        deg=(self.deg[tok]*core).cumsum(1)
        total=torch.stack((n,heavy,deg),-1).to(self.chem.dtype)
        bars=torch.stack((total[:,:,0]/10,total[:,:,1]/50,total[:,:,2]/total[:,:,0].clamp_min(1)/4),-1)
        last=torch.where(core,self.rank[tok],-1)
        # Capture the rank of the last entered core, including on ignored padded steps.
        last=last.gather(1,core.long().cumsum(1))
        allowed=(self.rank>=last[:,:,None])&(n[:,:,None]<10)
        allowed=torch.cat((allowed,(n>=2)[:,:,None]),-1)
        return bars,allowed
    def projections(self):
        return self.e_chem(self.chem),self.w_chem(self.chem)
    def decode(self,v,mem,keep,weights=None):
        progress,allowed=self.prefix(v)
        emb,out=self.projections() if weights is None else weights
        z=self.e_id(v)+emb[v.clamp(max=M-1)]*(v<M)[:,:,None]
        l=v.shape[1]
        z=z+self.pos.weight[None,:l]+self.progress(progress)
        causal=self.triangle[None,None,:l,:l]&(v!=PAD)[:,None,None,:]
        for layer in self.decoder:z=layer(z,causal,mem=mem,visible=keep[:,None,None,:])
        z=self.norm(z)
        raw=self.classifier(z)+fn.pad(z@out.T,(0,1))
        return raw,allowed
    def forward(self,v,packed,mask,real):
        mem,keep,aux=self.memory(packed,mask,real)
        raw,allowed=self.decode(v,mem,keep)
        return raw,allowed,aux

def finite(*ts):
    if not torch.stack([torch.isfinite(t.detach().abs().amax()) for t in ts]).all().item():
        raise FloatingPointError('Non-finite unmasked tensor')

def nll(raw,allowed,y):
    logits=raw.masked_fill(~allowed,-torch.inf)
    token=fn.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=IGNORE,reduction='none').view_as(y)
    return token,token.sum(1)/(y!=IGNORE).sum(1)

def get_model(mode):
    import csv,gzip
    meta=read('VOCAB_AUDIT.json')
    assert sha(R/'core_static.npz')==meta['static_sha'] and sha(R/'vocabulary.csv.gz')==meta['vocabulary_sha']
    with np.load(R/'core_static.npz') as b:arr={k:b[k] for k in ('feat','rank','heavy','degree')}
    with gzip.open(R/'vocabulary.csv.gz','rt') as f:freq=[int(x['train']) for x in csv.DictReader(f)]
    stats=read('TRAIN_NORMALIZATION.json')
    return PocketCoreProposer(mode,arr,stats['mean'],stats['std'],freq)
