"""Exact physical GPU lock for every GPU stage."""
from base4 import *
import contextlib,platform,importlib.metadata
import numpy as np,random
def gpu(stage):
    assert os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID' and os.environ['CUDA_VISIBLE_DEVICES']=='3'
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    d=read('DEVICE.json')
    query=['nvidia-smi','-i','3','--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu,driver_version','--format=csv,noheader,nounits']
    r=subprocess.run(query,capture_output=True,text=True)
    if r.returncode:raise Blocked('GPU 3 invisible '+r.stderr)
    q=r.stdout.strip().split(', ')
    d.setdefault('checks',[]).append(dict(stage=stage,time=now(),before=q))
    write('DEVICE.json',d)
    if q[:4]!=['3',d['name'],d['uuid'],d['bus']] or d['uuid']!=read(ARM/'DEVICE.json')['uuid']:
        raise Blocked('GPU 3 identity mismatch')
    if int(q[5])>=1024 or int(q[6])>=10:raise Blocked('GPU 3 memory or utilization gate')
    import torch
    if torch.cuda.is_initialized() or torch.cuda.device_count()!=1:raise Blocked('CUDA visibility/preinitialization')
    prop=torch.cuda.get_device_properties(0)
    if 'GPU-'+str(prop.uuid).removeprefix('GPU-')!=d['uuid'] or prop.name!=d['name']:
        raise Blocked('Logical GPU identity mismatch')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_float32_matmul_precision('highest')
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    np.random.seed(20261218);random.seed(20261218);torch.manual_seed(20261218)
    dev=torch.device('cuda:0')
    assert torch.arange(5,dtype=torch.float32,device=dev).square().sum().item()==30
    assert not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32
    d.update(visible_count=1,torch_uuid=str(prop.uuid),torch_version=str(torch.__version__),cuda=torch.version.cuda,
        name=prop.name,model_dtype='FP32',device='cuda:0',runtime_checked=True,matmul_tf32=False,cudnn_tf32=False,amp=False,
        deterministic=torch.are_deterministic_algorithms_enabled(),cudnn_benchmark=False)
    d['checks'][-1].update(pid=os.getpid(),runtime_matched=True)
    write('DEVICE.json',d)
    write('SOFTWARE.json',dict(python=platform.python_version(),cudnn=torch.backends.cudnn.version(),cuda=torch.version.cuda,
          driver=q[-1],torch=str(torch.__version__),packages={t:importlib.metadata.version(t) for t in ('numpy','scipy','torch-geometric','rdkit','e3nn')},
          seed=20261218,streams=read('CONFIG.json')['random_streams'],
          env={k:os.environ[k] for k in ('CUDA_DEVICE_ORDER','CUDA_VISIBLE_DEVICES','CUBLAS_WORKSPACE_CONFIG','PYTHONHASHSEED','NVIDIA_TF32_OVERRIDE')}))
    return dev

def finger(net):
    import torch
    h=hashlib.sha256()
    assert all(not m.training for m in net.modules())
    for name,p in net.named_parameters():
        assert not p.requires_grad and p.grad is None
        assert p.dtype==torch.float32 and torch.isfinite(p).all(),name
        h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def encoder(dev):
    from sigmadesign5.connection_input import FrozenEncoder
    cache=Path(os.environ['SIGMADOCK_CACHE'])
    if not cache.exists():shutil.copytree(F/'igso_cache',cache)
    assert sha(CKPT)==PINS[CKPT]
    enc=FrozenEncoder(CKPT,cache,dev).eval().requires_grad_(False)
    assert enc.width==128
    return enc
