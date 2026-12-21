"""Select exactly one idle physical A100 under the shared atomic lock."""
import contextlib, json, os, subprocess, time, traceback
import safety as safe
from safety import LOCKS,R,check,status,write,read

def smi(field):
    cmd=['nvidia-smi','--query-'+field,'--format=csv,noheader,nounits']
    return [tuple(s.strip() for s in line.split(',')) for line in subprocess.check_output(cmd,text=True).splitlines() if line]

def busy():
    return smi('compute-apps=gpu_uuid,pid')

def cards():
    return smi('gpu=index,name,uuid,memory.total,memory.free,utilization.gpu')

def free(row):
    i,name,uuid,total,avail,use=row
    return ('A100' in name and '80GB' in name and int(total)>=80*1024 and int(avail)>75*1024
            and int(use)==0 and not any(u==uuid for u,_ in busy()))

@contextlib.contextmanager
def exclusive():
    LOCKS.mkdir(exist_ok=True)
    while True:
        for row in sorted(cards(),key=lambda r: (r[0] not in ('3','4'),int(r[0]))):
            i,name,uuid,total,avail,use=row
            if not free(row):
                continue
            path=LOCKS/f'gpu_{i}.lock'
            try:
                fd=os.open(path,os.O_CREAT|os.O_WRONLY|os.O_EXCL,0o600)
            except FileExistsError:
                continue
            inode=os.fstat(fd).st_ino
            try:
                info=dict(physical=int(i),uuid=uuid,name=name,free_MiB=int(avail),pid=os.getpid(),task=R.name)
                with os.fdopen(fd,'w') as f:
                    json.dump(info,f)
                again=next(r for r in cards() if r[0]==i)
                if again[2]!=uuid or not free(again):
                    continue
                os.environ['CUDA_VISIBLE_DEVICES']=uuid
                write('DEVICE.json',info)
                yield info
                return
            finally:
                if path.exists() and path.stat().st_ino==inode:
                    path.unlink()
                os.environ['CUDA_VISIBLE_DEVICES']=''
        status('WAIT_GPU')
        time.sleep(30)

def verify_ownership():
    info=read('DEVICE.json')
    check(not any(uid==info['uuid'] and int(pid)!=os.getpid() for uid,pid in busy()),'GPU ownership lost')

def setup(info):
    import torch
    check(not torch.cuda.is_initialized() and torch.cuda.device_count()==1,'GPU visibility')
    p=torch.cuda.get_device_properties(0)
    check(p.name==info['name'] and 'GPU-'+str(p.uuid).removeprefix('GPU-')==info['uuid'],'runtime UUID')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    dev=torch.device('cuda:0')
    check(not torch.is_autocast_enabled() and torch.arange(5.,device=dev).square().sum().item()==30,'FP32 check')
    verify_ownership()
    write('DEVICE.json',dict(info,torch=str(torch.__version__),runtime_uuid=str(p.uuid),
                              tf32=False,amp=False,deterministic=True,fp32_check=True))
    status('GPU_CHECK_ONLY',device=info['physical'])
    return dev


def main():
    if (R/'STOP.json').exists():
        raise SystemExit('Hard stop is latched.')
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','must start CPU only')
    try:
        status('CPU_AUDIT')
        audit=safe.audit()
        status('DATA_PASS',counts=audit['kept'])
        with exclusive() as info:
            dev=setup(info)
            from gates import gate
            net,src,params=gate(dev,audit)
            check(read('UNIT_TESTS.json')['passed'],'incomplete preflight')
            from train import train
            train(net,src,params)
    except Exception as e:
        terminal=isinstance(e,(safe.Stop,FloatingPointError)) or any(
            t in str(e).lower() for t in ('nan','nonfinite','non-finite','non finite','infinite','inf in','inf detected'))
        error=dict(error=type(e).__name__,reason=str(e),trace=traceback.format_exc(),at=read('STATE.json'))
        if terminal:
            write('STOP.json',error)
            status('HARD_STOP',reason=str(e))
        else:
            stage=error['at']['stage']
            n=len(list((R/'logs').glob(f'incident_{stage}_*.json')))+1
            write(f'logs/incident_{stage}_{n}.json',error)
            status('ENGINEERING_ERROR',stage_name=stage,count=n,reason=str(e))
            if n>3:
                write('STOP.json',error)
        raise

if __name__=='__main__':
    main()
