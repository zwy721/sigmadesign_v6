"""CPU diagnostics for the first unequal operation; absolutely no change to GPU gates."""
import postmortem7 as pm
from postmortem7 import torch,lk,be,read,write,R,inspect_cpu
import copy,inspect
from unittest.mock import patch
from collections import Counter
from torch.utils._python_dispatch import TorchDispatchMode

class Calls(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}))
        self.ops.append(str(func))
        return out

def diff(a,b):
    return dict(max=float((a-b).abs().max()),count=int((a!=b).sum()))

@torch.no_grad()
def test(net,obs,h,xs,whole):
    global first
    if first is None:
        first=net
        return raw(net,obs,h,xs,whole)
    def trace(model):
        trace={}
        handles=[]
        def collect(k):
            def save(m,args,out):
                if isinstance(out,tuple):out=out[0]
                if isinstance(out,torch.Tensor):
                    trace.setdefault(k,[]).append(out.detach().clone())
            return save
        for k,sub in model.named_modules():
            if k and not k.startswith(('template_head','bond_head','bond_embedding')):
                handles.append(sub.register_forward_hook(collect(k)))
        try:
            with Calls() as calls:
                ctx=model(obs,h)
            trace['context']=[c.z for c in ctx]
        finally:
            for hd in handles:hd.remove()
        scores=torch.cat([t for c,x in zip(ctx,xs) for t in lk.templates(model,c,list(range(len(x.l.pairs))))])
        return trace,scores,calls.ops
    def measure(a,b):
        ta,sa,oa=a
        tb,sb,ob=b
        ds={k:diff(torch.cat([v.flatten() for v in ta[k]]),torch.cat([v.flatten() for v in tb[k]])) for k in ta}
        return dict(first_unequal_module=next((k for k,v in ds.items() if v['count']),None),context=ds['context'],
                    scores=diff(sa,sb),attention_a=[k for k in oa if 'attention' in k],attention_b=[k for k in ob if 'attention' in k],
                    only_a=Counter(oa)-Counter(ob),only_b=Counter(ob)-Counter(oa))
    frozen=copy.deepcopy(net).requires_grad_(False).eval()
    trainable=copy.deepcopy(first).requires_grad_(True).eval()
    a=trace(first)
    b=trace(net)
    report=dict(c0_type=str(type(first)),v2_type=str(type(net)),inference_vs_grad_enabled_weights=measure(a,b),
        c0_repeat=measure(a,trace(first)),v2_repeat=measure(b,trace(net)),both_frozen=measure(a,trace(frozen)),
        both_trainable_weights=measure(b,trace(trainable)),grad_enabled=torch.is_grad_enabled(),device=str(h[0].device))
    write('CPU_TRACE.json',report)
    print(report,flush=True)
    return raw(net,obs,h,xs,whole)

if __name__=='__main__':
    first=None
    raw=lk.outputs
    with patch.object(lk,'outputs',test),patch.object(pm,'write',lambda *a,**k:None):
        inspect_cpu()
