from data72 import *
from model4 import Layer,mlp
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

class FragmentCriticEditor(nn.Module):
    def __init__(self,arr):
        super().__init__()
        chem=arr['feat'].copy()
        chem[:,:14]=(chem[:,:14]-chem[:,:14].mean(0))/chem[:,:14].std(0).clip(1.e-5)
        self.register_buffer('chem',torch.from_numpy(chem))
        self.register_buffer('degree',torch.from_numpy(arr['degree']))
        self.register_buffer('centers',torch.arange(24,dtype=torch.float32))
        self.e_id=nn.Embedding(M,256)
        self.e_chem=mlp(270)
        self.poolnorm=nn.LayerNorm(256)
        self.project=mlp(780,1536)
        self.protein=nn.Sequential(nn.LayerNorm(128),mlp(128,512),nn.LayerNorm(256))
        self.rbf=nn.Linear(24,8,bias=False)
        self.stack=nn.ModuleList([Layer(True,.15) for _ in range(3)])
        self.norm=nn.LayerNorm(256)
        self.critic_head=nn.Linear(256,3)
        self.editor_head=nn.Linear(256,M)
        self.w_chem=nn.Linear(270,256,bias=False)
        with torch.no_grad():
            self.w_chem.weight.mul_(.0625)
            self.e_id.weight.mul_(.1)
    def forward(self,v,ablated=False):
        ids,pooled,g,xyz,mem,keep,visible=v
        if ablated:
            mem=torch.zeros_like(mem);pooled=torch.zeros_like(pooled)
            g=g.clone();g[:,:,:4]=0.;g[:,:,8]=0.
        z=torch.cat((self.poolnorm(pooled),self.e_id(ids),self.e_chem(self.chem[ids]),g),-1)
        z=self.project(z)
        memory=self.protein(mem)
        dist=(xyz[:,:,None,:]-xyz[:,None,:,:]).norm(dim=-1)
        bias=self.rbf(torch.exp(-.5*(dist[...,None]-self.centers).square())).permute(0,3,1,2)
        for layer in self.stack:z=layer(z,keep[:,None,None,:],bias,memory,visible[:,None,None,:])
        z=self.norm(z)[keep]
        return self.critic_head(z),self.editor_head(z)+z@self.w_chem(self.chem).T
    def mask(self,xs):
        d=[len(a) for x in xs for a in nodes(x.edges,len(x.bag))]
        return self.degree[None]>=torch.tensor(d,device=self.degree.device)[:,None]
def pack(items,dev):
    def pad(rows):return pad_sequence(rows,batch_first=True).to(dev)
    def keep(lens):return (torch.arange(max(lens))[None,:]<torch.tensor(lens)[:,None]).to(dev)
    ids,pooled,geometry,xyz,protein=zip(*items)
    return (*[pad(a) for a in (ids,pooled,geometry,xyz,protein)],keep(list(map(len,ids))),keep(list(map(len,protein))))
@torch.no_grad()
def encode(src,enc,xs):
    obs,g,x=zip(*(src.observe(i) for i in xs))
    hidden=linker.encode(enc,obs)
    items=[]
    for row,o,h,geom,xyz in zip(xs,obs,hidden,g,x):
        p=len(o.pocket_pos)
        require(h.dtype==torch.float32 and h.shape==(p+len(o.core_pos),128) and not h.requires_grad,'EqV2 features')
        atoms=h[p:].split([len(src.q[i]) for i in row.bag])
        pooled=torch.stack([torch.cat((a.mean(0),a.amax(0))) for a in atoms])
        items.append((torch.tensor(row.bag),pooled,geom,xyz,h[:p]))
    return items
def labels(xs,dev):
    return [torch.tensor(v,device=dev) for v in ([a for x in xs for a in x.y],[i for x in xs for i in x.target])]
def losses(net,xs,pred):
    c,e=pred
    y,t=labels(xs,c.device)
    valid=y>=0
    bad=y>0
    cw=torch.where(bad,1.,.15)*valid
    lc=(F.cross_entropy(c,y,ignore_index=-1,reduction='none')*cw).sum()
    labeled=t>=0
    if not labeled.any():return lc,cw.sum(),e.sum()*0.,e.new_tensor(0.)
    mask=net.mask(xs)[labeled];target=t[labeled]
    require(mask.gather(1,target[:,None]).all().item(),'true degree masked')
    logp=F.log_softmax(e[labeled].masked_fill(~mask,-torch.inf),dim=1)
    smooth=logp.masked_fill(~mask,0.).sum(1)/mask.sum(1)
    ew=torch.where(bad[labeled],1.,.25)
    le=-((.95*logp.gather(1,target[:,None]).flatten()+.05*smooth)*ew).sum()
    return lc,cw.sum(),le,ew.sum()
def predict(net,src,enc,xs):
    return net(pack(encode(src,enc,xs),net.chem.device))
def replacement(sol,bag,i,order):
    for pos,c in enumerate(order,1):
        if c==bag[i]:continue
        ids=bag.copy();ids[i]=int(c)
        result=sol.check(ids,25000)
        if result['status']=='feasible':
            require(witness_b.independent_check(sol.bank,tuple(sol.keys[j] for j in ids),result['witness']),'tree mask')
            return int(c),pos,result
    return None
