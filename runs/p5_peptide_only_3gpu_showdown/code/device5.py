"""Run one isolated stage on one named physical device. The scheduler never imports torch."""
import safety as safe
from safety import *
from runtime import cards,busy,free
from contextlib import contextmanager
UUID={5:'GPU-e092afa9-a957-77a7-dd16-54c1a4718b36',6:'GPU-0bf3263e-edc5-ad26-8c2c-1dd23cdee771',
      7:'GPU-a791b56b-8def-77f2-626c-c2d790bcd96d'}

def verify():
    info=read(work()/'device.json')
    check(info['pid']==os.getpid() and not any(uid==info['uuid'] and int(pid)!=os.getpid()
        for uid,pid in busy()),'GPU ownership lost')
    check(read(LOCKS/f"gpu_{info['physical']}.lock")['pid']==os.getpid(),'GPU lock owner')

@contextmanager
def owned(index,stage):
    check(index in GPUS and ARM in ARMS,'device allowlist')
    path=LOCKS/f'gpu_{index}.lock'
    try:fd=os.open(path,os.O_CREAT|os.O_WRONLY|os.O_EXCL,0o600)
    except FileExistsError:raise SystemExit(73)
    inode=os.fstat(fd).st_ino
    try:
        row=next(r for r in cards() if int(r[0])==index)
        if not free(row):raise SystemExit(73)
        check(row[2]==UUID[index],'physical GPU UUID mismatch')
        info=dict(physical=index,uuid=row[2],name=row[1],free_MiB=int(row[4]),pid=os.getpid(),
                  task=R.name,arm=ARM,stage=stage)
        os.write(fd,json.dumps(info).encode())
        os.environ['CUDA_VISIBLE_DEVICES']=row[2]
        import torch
        check(torch.cuda.device_count()==1,'single card')
        p=torch.cuda.get_device_properties(0)
        check('GPU-'+str(p.uuid).removeprefix('GPU-')==row[2] and p.name==row[1],'runtime UUID')
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        dev=torch.device('cuda:0')
        check(torch.arange(5.,device=dev).square().sum().item()==30,'GPU check')
        info.update(torch=str(torch.__version__),runtime_uuid=str(p.uuid),selftest=True)
        write(work()/'device.json',info)
        write(work()/f'device_{stage}.json',info)
        verify()
        status('SELFTEST',info=info)
        yield dev
    finally:
        os.close(fd)
        if path.exists() and path.stat().st_ino==inode:path.unlink()
        os.environ['CUDA_VISIBLE_DEVICES']=''

def main():
    stage,i=sys.argv[1:]
    safe.PHASE='train'
    check(stage in ['gate','train','replay'] and read('SPLIT_AUDIT.json')['passed'],'CPU prerequisite')
    check(not (R/f'STOP_{ARM}.json').exists(),'latched arm')
    if stage!='gate':
        c=read('CONFIG.json')
        fixed(R/'SPLIT_AUDIT.json',c['split_sha'])
        fixed(work()/'gate.json',c['arms'][ARM]['gate_sha'])
        check(read(work()/'gate.json')['passed'],'Gate-0')
    if stage=='replay':
        dec=read(LOCK)
        fixed(R/'CONFIG.json',dec['config'])
        check(set(dec['arms'])==set(ARMS),'joint decision')
        safe.PHASE='blind'
    test_boundary()
    with owned(int(i),stage) as dev:
        if stage=='gate':
            from gate5 import gate
            gate(dev,ARM)
        elif stage=='train':
            from fit5 import fit
            fit(dev,ARM)
        else:
            from replay5 import replay
            replay(dev,ARM)
        verify()
    status('RELEASED',arm=ARM,physical=int(i))

if __name__=='__main__':
    try:main()
    except Exception as e:
        trace=traceback.format_exc()
        hard=isinstance(e,(Boundary,FloatingPointError,Stop)) or re.search(
            r'\bnan\b|\binf\b|nonfinite|non-finite|not finite|overflow.*float|out of range float|infinity',str(e),re.I)
        write(R/f'STOP_{ARM}.json' if hard else work()/f'failure_{time.time_ns()}.json',
              dict(arm=ARM,stage=sys.argv[1],step=safe.STEP,error=type(e).__name__,trace=trace[-4500:]))
        raise
