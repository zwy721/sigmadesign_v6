"""Acquire both physical ordinal and UUID claims; do not coexist with a foreign job."""
from safety import *
from contextlib import contextmanager
import subprocess
class Busy(Exception):pass
def query(i,q):
    return subprocess.check_output(['nvidia-smi','-i',i,'--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
def info(i):
    idx,name,u,free,total,util=query(i,'gpu=index,name,uuid,memory.free,memory.total,utilization.gpu').split(', ')
    check(i==idx and EXPECTED[i]==u and 'A100' in name and '80GB' in name,'A100 UUID')
    if int(free)<75*1024 or int(util)>0 or query(i,'compute-apps=pid'):return None
    return dict(name=name,uuid=u,free_MiB=int(free),total_MiB=int(total),workers=3,cap_each_MiB=16384)
def paths(i):return [LOCKS/('gpu_'+k+'.lock') for k in (i,EXPECTED[i])]
@contextmanager
def lease(stage):
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules,'CPU launcher')
    os.environ['M32_PARENT']=str(os.getpid())
    while True:
        held=[]
        cards={}
        try:
            for i in EXPECTED:
                if any(p.exists() for p in paths(i)) or not info(i):continue
                for p in paths(i):
                    with p.open('x') as fp:
                        held.append((p,os.fstat(fp.fileno()).st_ino))
                        json.dump(dict(pid=os.getpid(),task=R.name,stage=stage,uuid=EXPECTED[i],physical=int(i)),fp)
                d=info(i)
                if d is None:raise FileExistsError
                cards[i]=d
            if not cards:
                status('WAIT_GPU');time.sleep(30);continue
            dev=read('DEVICES.json') if (R/'DEVICES.json').exists() else {'sessions':[]}
            dev.update(cards)
            dev['sessions'].append(dict(stage=stage,at=now(),ids=list(cards),pid=os.getpid()))
            write('DEVICES.json',dev)
            status('ACQUIRED',devices=cards)
            break
        except FileExistsError:
            for p,inode in held:
                if p.exists() and p.stat().st_ino==inode:p.unlink()
            time.sleep(10)
    try:yield cards
    finally:
        for p,inode in held:
            if p.exists() and p.stat().st_ino==inode:p.unlink()
        status('GPU_RELEASED',phase=stage)
def monitor(cards):
    for i in cards:
        for p in paths(i):check(read(p)['pid']==os.getpid(),'lock ownership')
        for value in query(i,'compute-apps=pid').split():
            pid=int(value)
            try:
                while pid>1 and pid!=os.getpid():
                    pid=int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[1])
            except (FileNotFoundError,ProcessLookupError):continue
            if pid!=os.getpid():raise Busy(i)
