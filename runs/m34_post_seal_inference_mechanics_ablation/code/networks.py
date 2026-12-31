"""B-1 only. No additional model constructors."""
from safety import *
from unittest.mock import patch
import numpy as np,torch
import b1, sampler as sm, witness_b
from dataset import Source,rad
from stream import precision as mode
from objectives import seed_everything
sys.path.insert(1,str(M25/'code'))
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
        self.allow=set(allowed)
        self.pdb=[]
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

    def pocket(self,h):
        check(h in self.allow,'pocket')
        with np.load(CD/'protein'/(h+'.npz'),allow_pickle=False) as z:
            g={k[2:]:torch.from_numpy(z[k]) for k in z.files if k.startswith('g_')}
            g['esm_embeddings']=None
            return dict(element=torch.from_numpy(z['element']),graph=g,
                        frame={k:torch.from_numpy(z[k]) for k in ['origin','axes']})
