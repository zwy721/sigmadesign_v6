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
    order='NC'
    temperature=1.
    def editing(self,obs):
        with torch.no_grad():local,_,h=self.production(obs)
        return self.pep_editor_head(h,local)

FROZEN=['backbone','linker_head','editor_head','deco_head','pep_bag_head']
def fingerprint(net):
    result={}
    for name in FROZEN:
        mod=getattr(net,name)
        values=mod.state_dict()
        check(not any(p.requires_grad for p in mod.parameters()),'unlocked '+name)
        sha_by_tensor={}
        for k,v in sorted(values.items()):
            buf=v.detach().cpu().contiguous().numpy()
            sha_by_tensor[k]=hashlib.sha256(buf.tobytes()).hexdigest()
        result[name]=dict(tensors=len(list(mod.parameters())),buffers_included=len(values),sha256=digest(sha_by_tensor))
    return result

def load_model(dev,final=False,reset=False):
    check(not (reset and final),'no reinit in inference')
    path=WEIGHT if final else INITIAL
    fixed(path,read(LOCK)['sha256'] if final else HASH0)
    doc=torch.load(path,map_location='cpu',weights_only=False)
    state=doc['model']
    net=M2(doc['hp'],state['editor_head.chem'],state['editor_head.degree'])
    net.load_state_dict(state,strict=True)
    if reset:
        net.pep_editor_head=PepEditorV2()
        check(not torch.equal(net.pep_editor_head.aa_editor.weight,state['pep_editor_head.aa_editor.weight']),'random init')
    if final:
        net.temperature=doc['calibration']['T']
        net.order=doc['calibration']['order']
    check(all(torch.equal(t,state[k]) for k,t in net.state_dict().items() if not reset or not k.startswith('pep_editor_head.')),'loading')
    check(len(list(net.backbone.parameters()))==948 and not net.backbone.ligand_ligand_interactions,'backbone')
    net.denoiser.diffuser._so3_diffuser.set_device(dev)
    return net.eval().requires_grad_(False).to(dev)
