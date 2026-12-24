from safety import *
from objectives import seed_everything,finite
import torch,math,numpy as np,random,gc,copy
from torch.nn import functional as F
from train import save
from device_m2 import refresh,setup,preflight
RANK=int(os.environ.get('LOCAL_RANK','0'))
SEED25=642251
def precision(training):
    torch.use_deterministic_algorithms(not training)
    torch.backends.cudnn.deterministic=not training
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('high' if training else 'highest')
    torch.backends.cuda.matmul.allow_tf32=training
    torch.backends.cudnn.allow_tf32=training
    check(not torch.is_autocast_enabled() and torch.get_default_dtype()==torch.float32 and
          torch.are_deterministic_algorithms_enabled()!=training and
          torch.backends.cuda.matmul.allow_tf32==torch.backends.cudnn.allow_tf32==training and
          'NVIDIA_TF32_OVERRIDE' not in os.environ,'mode')

def recovery(reason,**fields):
    import fcntl
    lock=(W/'recovery.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    p=R/'RECOVERY.json'
    rows=read(p) if p.exists() else []
    rows.append(dict(time=datetime.datetime.now().astimezone().isoformat(),reason=reason,**fields))
    write(p,rows)
    lock.close()
    status('RECOVERY',reason=reason,**fields)

def oom_error(e):
    return isinstance(e,torch.cuda.OutOfMemoryError) or 'out of memory' in str(e).lower()
def clear(net):
    net.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()


def anneal(i,n,hi,lo,warm=0):
    if i<=warm:return hi*i/warm
    return lo+(hi-lo)*.5*(1+math.cos(math.pi*(i-max(1,warm))/(n-max(1,warm))))
def symmetry_gate(net,data,dev):
    from gate_m2 import masked,parity
    from types import SimpleNamespace
    from dataset import Source
    from model_m2 import fingerprint
    precision(False)
    net.eval()
    z=masked(data,net)
    rows=parity(dev,net,SimpleNamespace(src=Source(),lib=data))
    cases=[t for r in rows for t in r['se3']]
    force=max(t['force'] for t in cases)
    heads=max(max(t['heads'].values()) for t in cases)
    check(len(cases)==18 and force<1e-4 and heads<1e-5,'SE3')
    return dict(transforms=rows,full_mask=z,max_force=force,max_head=heads,frozen=fingerprint(net))
