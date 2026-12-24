"""Shared devices, no empty-device requirement. CUDA indices are checked by UUID."""
import safety as safe
from safety import *
import subprocess
GPU=(5,6,7)
def preflight(blind=False):
    safe.PHASE='blind' if blind else 'train'
    test_boundary()
    check(not (R/'STOP.json').exists(),'stop')
    fixed(R/'SPLIT_AUDIT.json','591efe629eafe867c80caedbe06c66f58ec4953f7d89a11a2afa28e338501ce1')
    a=read('SPLIT_AUDIT.json')
    check(a['passed'] and not a['official_access'] and not any(sum(v.values()) for group in
        [a['after'],a['sm']['overlap']] for v in group.values()),'split')
    if blind:
        fixed(WEIGHT,read(LOCK)['sha256'])
    else:
        for k,p in [('sets',W/'sets.json'),('graphs',P5W/'graphs.json'),('chains',W/'chains.json')]:fixed(p,a[k])
        fixed(INITIAL,HASH0)
        check(digest(read(W/'geom.json'))==a['geom_digest'],'GEOM audit')
def setup(index,ddp=False):
    import torch
    check(index in GPU,'physical ID')
    rank=index-5 if ddp else 0
    check(os.environ['CUDA_VISIBLE_DEVICES']==('5,6,7' if ddp else str(index)),'visibility')
    cmd=['nvidia-smi','-i',str(index),'--query-gpu=index,name,uuid,memory.free','--format=csv,noheader,nounits']
    def info():return subprocess.check_output(cmd,text=True).strip().split(', ')
    i,name,uid,free=info()
    check(int(i)==index and 'A100' in name and '80GB' in name,'device')
    torch.cuda.set_device(rank)
    props=torch.cuda.get_device_properties(rank)
    check('GPU-'+str(props.uuid).removeprefix('GPU-')==uid,'runtime uuid')
    dev=torch.device('cuda',rank)
    while True:
        free=min(int(info()[-1])*2**20,torch.cuda.mem_get_info(dev)[0])
        if free>11*2**30:break
        status('WAIT_HEADROOM',gpu=index,available=free)
        time.sleep(30)
    budget=free-10*2**30
    torch.cuda.set_per_process_memory_fraction(budget/props.total_memory,dev)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    check(torch.arange(5.,device=dev).square().sum().item()==30,'GPU self-test')
    record=dict(physical=index,name=name,uuid=uid,free_GiB=free/2**30,budget_GiB=budget/2**30,reserve=10)
    status('CUDA_CHECK',**record)
    return dev,record

def refresh():
    import torch
    dev=torch.cuda.current_device()
    free,total=torch.cuda.mem_get_info(dev)
    available=free+torch.cuda.memory_reserved(dev)
    if free<9*2**30:
        torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info(dev)
        available=free+torch.cuda.memory_reserved(dev)
    if available<10*2**30+torch.cuda.memory_allocated(dev):raise RuntimeError('out of memory reserve')
    torch.cuda.set_per_process_memory_fraction((available-9*2**30)/total,dev)
