"""Minimal CPU operator test. No data, trained weights, or CUDA access."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from common_b import execute,write

class Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        if 'mm' in str(func):
            self.ops.append(dict(op=str(func),shapes=[list(t.shape) for t in args if isinstance(t,torch.Tensor)]))
        return func(*args,**(kwargs or {}))

def check():
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    torch.manual_seed(1)
    layer=torch.nn.Linear(256,512).eval()
    single=torch.randn(1,1,256)
    test={}
    with torch.no_grad():
        for name,flag in [('reference',True),('extra_freeze',False)]:
            layer.requires_grad_(flag)
            query=single.expand(128,1,-1)
            test[name]={}
            for k,x in [('expanded',query),('contiguous',query.contiguous())]:
                trace=Trace()
                with trace:
                    y=layer(x)
                assert not y.requires_grad and torch.isfinite(y).all()
                test[name][k]=trace.ops
    assert test['reference']['expanded'][0]['op']=='aten.mm.default'
    assert test['extra_freeze']['expanded'][0]['op']=='aten.bmm.default'
    assert test['reference']['contiguous']==test['extra_freeze']['contiguous']
    assert not torch.cuda.is_initialized()
    write('DISPATCH_REGRESSION.json',dict(torch=str(torch.__version__),seed=1,device='cpu',dtype='float32',
        use_grad_graph=False,strides=list(query.stride()),operators=test,passed=True,
        scope='Operator choice only. The GPU acceptance test must still match all historical per-pocket values exactly.'))
if __name__=='__main__':execute('3-dispatch',check)
