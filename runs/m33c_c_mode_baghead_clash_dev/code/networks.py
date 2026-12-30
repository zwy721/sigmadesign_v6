"""Only pinned M2.5 and B-1 state dictionaries. No dataset or optimizer construction."""
from inputs_c import *
from unittest.mock import patch
import numpy as np,torch
import b1, sampler as sm, witness_b
from dataset import Source,rad
from stream import precision as mode
from objectives import seed_everything
sys.path.insert(1,str(M25/'code'))
# M2 imports peptide feature builders at module load. Block those unrelated inputs.
unused=ModuleType('pep_data')
unused.rotamer=unused.ids=unused.jitter=blocked
unused.ALPHA=''
with patch.dict(sys.modules,pep_data=unused):
    from model_m2 import M2
import empty_sites
sys.path.remove(str(M25/'code'))
import mechanisms as mech

def precision(training):
    check(training is False,'inference')
    mode(False)
    for name in ('flash','mem_efficient','cudnn'):getattr(torch.backends.cuda,'enable_'+name+'_sdp')(False)
    torch.backends.cuda.enable_math_sdp(True)

def fp32():
    check(not torch.is_grad_enabled() and torch.are_deterministic_algorithms_enabled()
          and not torch.is_autocast_enabled() and not torch.is_autocast_enabled('cpu')
          and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
          and torch.get_default_dtype()==torch.float32,'FP32 mode')

class Dev(Source):
    def __init__(self,allowed):
        self.test=True
        self.allow=set(payloads(allowed))
        self.pdb=[db(TRAIN_DB),db(EXTRA_DB)]
        self.sol=witness_b.Solver()
        self.keys=self.sol.keys
        self.ids={k:i for i,k in enumerate(self.keys)}
        self.arr=dict(np.load(A/'core_static.npz'))
        self.deg=self.arr['degree']
        self.body=[self.sol.bank.body(k) for k in self.keys]
        self.q=[b['q'].numpy() for b in self.body]
        self.atoms=[np.array(a,dtype=int) for a in self.sol.atoms]
        self.vec=[b['tip'].numpy()-q[a] for b,q,a in zip(self.body,self.q,self.atoms)]
        self.r=[rad(b['x'][:,0].tolist()) for b in self.body]
        self.neg={'rg':np.array([np.sqrt(((q-q.mean(0))**2).sum(1).mean()) for q in self.q])}
        check(len(self.keys)==2183 and self.arr['feat'].shape==(2183,270),'vocabulary')

def tensors(path):
    fixed(path,W_SHA if path==START else M_SHA)
    return torch.load(path,map_location='cpu',weights_only=False)
def identical(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and a.detach().cpu().contiguous().numpy().tobytes()==b.detach().cpu().contiguous().numpy().tobytes()
def zero_anchor(module,args):
    g=args[0]
    g.is_anchor=torch.zeros_like(g.node_entity,dtype=torch.long)
    module.zero_calls+=1
def model(arm,dev):
    check(arm in [0,1,3],'weight configuration')
    doc=tensors(EMA if arm==0 else START)
    st=doc['model']
    net=(M2 if arm==0 else b1.UnifiedModel)(doc['hp'],st['editor_head.chem'],st['editor_head.degree'])
    if arm!=0:
        net=b1.attach(net)
        net.backbone.zero_calls=0
        net.backbone.register_forward_pre_hook(zero_anchor)
    net.load_state_dict(st,strict=True)
    ref=dict(st)
    is_bag=lambda k:k.startswith('bag_head.')
    keys=[k for k in st if is_bag(k)]
    changed=0
    if arm==3:
        donor=tensors(EMA)['model']
        check(set(keys)=={k for k in donor if is_bag(k)},'BagHead schema')
        net.bag_head.load_state_dict({k.removeprefix('bag_head.'):donor[k] for k in keys},strict=True)
        changed=sum(not identical(st[k],donor[k]) for k in keys)
        ref.update({k:donor[k] for k in keys})
        check(changed>0,'no substitution')
    net.denoiser.diffuser._so3_diffuser.set_device(dev)
    net.eval().requires_grad_(False).to(dev)
    sd=net.state_dict()
    check(sd.keys()==ref.keys() and all(identical(v,ref[k]) for k,v in sd.items()),'loaded tensor bytes')
    check(all(v.dtype==torch.float32 and not v.requires_grad for v in net.parameters()),'weights')
    nonbag={k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in sd.items() if not is_bag(k)}
    info=dict(parameters=sum(p.numel() for p in net.parameters()),backbone_parameters=sum(p.numel() for p in net.backbone.parameters()),non_bag_tensors=len(nonbag),non_bag_changed=0,
              non_bag_digest=digest(nonbag),bag_tensors=len(keys),bag_changed=changed,anchor_zero=arm!=0,
              bag_digest=digest({k:hashlib.sha256(sd[k].cpu().contiguous().numpy().tobytes()).hexdigest() for k in keys}))
    return net,info
