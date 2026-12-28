from audit30 import *
import time,subprocess,contextlib
paths=[LOCKS/('gpu_'+k+'.lock') for k in ('4',CARD)]
def idle():
    def query(q):return subprocess.check_output(['nvidia-smi','-i','4','--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
    i,u,m,p=query('gpu=index,uuid,memory.free,utilization.gpu').split(', ')
    check(i=='4' and u==CARD,'GPU mismatch')
    return int(m)>75*1024 and int(p)==0 and not query('compute-apps=pid')
def owner():
    for p in paths:
        v=read(p)
        check(v['uuid']==CARD and v['pid']==int(os.environ['M30_PARENT']) and v['task']==R.name,'lost GPU lock')
@contextlib.contextmanager
def exclusive():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules,'device before lock')
    while True:
        if any(p.exists() for p in paths) or not idle():
            status('WAIT_CUDA4');time.sleep(20);continue
        held=[]
        try:
            try:
                for p in paths:
                    with p.open('x') as fp:
                        held.append((p,os.fstat(fp.fileno()).st_ino))
                        json.dump(dict(pid=os.getpid(),uuid=CARD,physical=4,task=R.name),fp)
            except FileExistsError:continue
            if not idle():continue
            yield dict(os.environ,CUDA_VISIBLE_DEVICES='4',CUDA_DEVICE_ORDER='PCI_BUS_ID',M30_PARENT=str(os.getpid()))
            return
        finally:
            for p,i in held:
                if p.exists() and p.stat().st_ino==i:p.unlink()
def device(stage):
    owner()
    check(os.environ['CUDA_VISIBLE_DEVICES']=='4','visibility')
    import torch
    torch.set_num_threads(1)
    p=torch.cuda.get_device_properties(0)
    check(torch.cuda.device_count()==1 and 'GPU-'+str(p.uuid).removeprefix('GPU-')==CARD,'visible ordinal mismatch')
    torch.cuda.set_per_process_memory_fraction(48*2**30/p.total_memory)
    check(torch.arange(5.,device='cuda').square().sum()==30,'CUDA selftest')
    status('CUDA4_SELFTEST',stage_name=stage,uuid=CARD)
    return torch.device('cuda:0')
if __name__=='__main__':
    stage=sys.argv[1]
    check(stage in ('gate30','fit30','dev30'),'entry')
    verify()
    with exclusive() as env:subprocess.run([sys.executable,'-Bu',str(R/'code'/(stage+'.py')),*sys.argv[2:]],env=env,check=True)
