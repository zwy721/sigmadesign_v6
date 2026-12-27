from safety import *
from runtime import cards,busy,free
from contextlib import contextmanager
import time,subprocess
UUID={1:'GPU-06a4507a-0d48-0422-520f-93143ce945a1',2:'GPU-543b3145-8f29-84a9-c3c6-ddfda4327da0',
      6:'GPU-0bf3263e-edc5-ad26-8c2c-1dd23cdee771',7:'GPU-a791b56b-8def-77f2-626c-c2d790bcd96d'}
@contextmanager
def acquire(i,stage):
    check(i in UUID and not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules,'premature CUDA')
    p=LOCKS/f'gpu_{i}.lock'
    while True:
        row=next(x for x in cards() if int(x[0])==i)
        check(row[2]==UUID[i],'card mismatch')
        if not free(row) or p.exists():time.sleep(12);continue
        try:fd=os.open(p,os.O_CREAT|os.O_WRONLY|os.O_EXCL,0o600)
        except FileExistsError:continue
        break
    ino=os.fstat(fd).st_ino
    try:
        o=dict(physical=i,pid=os.getpid(),task=R.name,stage=stage,uuid=row[2])
        os.write(fd,json.dumps(o).encode())
        check(free(next(x for x in cards() if int(x[0])==i)),'card occupied')
        yield dict(os.environ,CUDA_VISIBLE_DEVICES=row[2],CARD=str(i))
    finally:
        os.close(fd)
        if p.exists() and p.stat().st_ino==ino:p.unlink()

def precision(stage):
    i=int(os.environ['CARD'])
    check(os.environ['CUDA_VISIBLE_DEVICES']==UUID[i],'isolation')
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    for k in ('flash','mem_efficient','cudnn'):getattr(torch.backends.cuda,'enable_'+k+'_sdp')(False)
    p=torch.cuda.get_device_properties(0)
    check(torch.cuda.device_count()==1 and 'GPU-'+str(p.uuid).removeprefix('GPU-')==UUID[i]
        and torch.get_default_dtype()==torch.float32 and not torch.is_autocast_enabled() and
        not torch.backends.cuda.matmul.allow_tf32 and torch.arange(5.,device='cuda').square().sum()==30,'runtime check')
    o=dict(stage=stage,pid=os.getpid(),uuid=UUID[i],physical=i,torch=str(torch.__version__),training_steps=0,FP32=True,TF32=False,deterministic=True)
    write(TMP/f'{stage}_{i}.json',o)
    print('GPU_SELFTEST',o,flush=True)
