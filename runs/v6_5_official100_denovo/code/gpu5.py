"""One process, one visible device. This module never trains."""
from common5 import *
from gpu4 import encoder,finger
import numpy as np
import platform
def gpu(index):
    assert os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID' and os.environ['CUDA_VISIBLE_DEVICES']==str(index)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    d=read(ROOT/'DEVICE.json')['devices'][str(index)]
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
    assert not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert not torch.backends.cudnn.benchmark and torch.are_deterministic_algorithms_enabled() and not torch.distributed.is_initialized()
    d.update(visible_count=1,torch_uuid=str(prop.uuid),torch_version=str(torch.__version__),cuda=torch.version.cuda,
        python=platform.python_version(),name=prop.name,model_dtype='FP32',device='cuda:0',runtime_checked=True,
        matmul_tf32=False,cudnn_tf32=False,amp=False,deterministic=True,cudnn_benchmark=False,pid=os.getpid(),recorded=now())
    write('RUNTIME.json',d)
    state('gpu',f'物理 GPU {index} 的单卡进程已核验并通过小张量自检',pid=os.getpid())
    return dev

def load_proteins():
    import torch
    p=EXT/'proteins.pt'
    assert sha(p)==read(ROOT/'OFFICIAL100_POCKETS_AUDIT.json')['cache_sha']
    j=torch.load(p,map_location='cpu',weights_only=True)
    assert len(j)==100 and all(set(x)=={'graph','element','frame'} for x in j.values())
    return j

def feature():
    dev=gpu(3)
    import torch
    from protein4 import OnlyGraph,protein,features,rigid,graph_hash
    from cache4 import make
    enc=encoder(dev)
    before=finger(enc)
    assert before==oldread('UNIT_TESTS.json')['protein']['frozen_before']
    data=load_proteins()
    ids=[x['pocket'] for x in read(ROOT/'SLOTS.json')['pockets']]
    rows=[protein(OnlyGraph({'graph':data[h]['graph']}),h) for h in ids]
    out=dict(passed=False,seed=642000,t=1.0,tests=[],before=before)
    rng=torch.Generator().manual_seed(642000)
    try:
        for i in (0,1,2):
            h=ids[i];g=data[h]['graph']
            bad=protein(OnlyGraph(dict(graph=g,ligand=object(),xyz=object(),labels=object(),R0=object(),edges=object())),h)
            a=features(enc,[rows[i]])[0];b=features(enc,[bad])[0]
            c=features(enc,[protein(OnlyGraph(dict(graph=rigid(g,rng))),h)])[0]
            item=dict(id=i,tamper=float((a-b).abs().max()),rigid=float((a-c).abs().max()))
            out['tests'].append(item)
            assert graph_hash(bad)==graph_hash(rows[i]) and torch.equal(a,b) and torch.equal(a,c),item
        out['passed']=True
    finally:write('UNIT_TESTS.json',out)
    state('0-protein','三例篡改与刚体变换均为 0.0，开始一次性缓存')
    matrices={};index={}
    for start in range(0,len(rows),8):
        batch=rows[start:start+8]
        for row,hp in zip(batch,features(enc,batch),strict=True):
            h,g,_=row
            x,n,rg=make(g,hp);matrices[h]=x.contiguous()
            index[h]=dict(graph=graph_hash(row),nodes=len(x),real=n,rg=rg,sha=hashlib.sha256(x.numpy().tobytes()).hexdigest())
    assert len(matrices)==100 and before==finger(enc) and sha(CKPT)==PINS[CKPT]
    p=EXT/'features.pt'
    torch.save(matrices,p)
    saved=torch.load(p,map_location='cpu',weights_only=True)
    assert all(torch.equal(saved[h],x) for h,x in matrices.items())
    write('CACHE.json',dict(n=100,sha=sha(p),index=index,feature='FP32 [:,0:128], protein4 t=1, sha-derived frame',after=finger(enc)))
    state('0-protein','纯蛋白特征缓存及回读通过','COMPLETED')
if __name__=='__main__':execute('0-protein',feature)
