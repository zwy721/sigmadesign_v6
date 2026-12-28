from audit31 import *
import time,subprocess,contextlib,uuid
CARDS={'4':CARD,'5':'GPU-e092afa9-a957-77a7-dd16-54c1a4718b36'}
RANK=int(os.environ.get('M31_RANK',0))
IDS=os.environ.get('M31_CARDS','4').split(',')
WORLD=len(IDS)
def paths(i):return [LOCKS/('gpu_'+k+'.lock') for k in (i,CARDS[i])]
def idle(i):
    def query(q):return subprocess.check_output(['nvidia-smi','-i',i,'--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
    ix,u,name,m,p=query('gpu=index,uuid,name,memory.free,utilization.gpu').split(', ')
    check(ix==i and u==CARDS[i] and 'A100' in name and '80GB' in name,'GPU mismatch')
    return int(m)>75*1024 and int(p)==0 and not query('compute-apps=pid')
def owner():
    for i in IDS:
        for p in paths(i):
            v=read(p)
            check(v['uuid']==CARDS[i] and v['pid']==int(os.environ['M31_PARENT']) and v['task']==R.name,'lost GPU lock')
@contextlib.contextmanager
def exclusive(required):
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules,'device before lock')
    while True:
        avail=[i for i in (required or CARDS) if not any(p.exists() for p in paths(i)) and idle(i)]
        if not avail or (required and avail!=required):
            status('WAIT_GPU',required=required);time.sleep(20);continue
        held=[]
        try:
            try:
                for i in avail:
                    for p in paths(i):
                        with p.open('x') as fp:
                            held.append((p,os.fstat(fp.fileno()).st_ino))
                            json.dump(dict(pid=os.getpid(),uuid=CARDS[i],physical=int(i),task=R.name),fp)
            except FileExistsError:continue
            if not all(map(idle,avail)):continue
            yield avail
            return
        finally:
            for p,i in held:
                if p.exists() and p.stat().st_ino==i:p.unlink()
def device(stage):
    owner()
    i=IDS[RANK]
    check(os.environ['CUDA_VISIBLE_DEVICES']==i,'visibility')
    import torch
    torch.set_num_threads(1)
    p=torch.cuda.get_device_properties(0)
    check(torch.cuda.device_count()==1 and 'GPU-'+str(p.uuid).removeprefix('GPU-')==CARDS[i],'visible ordinal mismatch')
    torch.cuda.set_per_process_memory_fraction(48*2**30/p.total_memory)
    check(torch.arange(5.,device='cuda').square().sum()==30,'CUDA selftest')
    status('CUDA_SELFTEST',stage_name=stage,rank=RANK,physical=i,uuid=CARDS[i])
    return torch.device('cuda:0')
def launch(stage):
    verify()
    required=None if stage=='gate31' else read('CONFIG.json')['devices']
    if stage=='dev31':required=required[:1]
    with exclusive(required) as ids:
        token=str(TMP/('group_'+uuid.uuid4().hex))
        status('ACQUIRED',cards=ids)
        children=[]
        try:
            for rank,i in enumerate(ids):
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=i,CUDA_DEVICE_ORDER='PCI_BUS_ID',M31_PARENT=str(os.getpid()),
                    M31_RANK=str(rank),M31_CARDS=','.join(ids),M31_TOKEN=token,GLOO_SOCKET_IFNAME='lo')
                children.append(subprocess.Popen([sys.executable,'-Bu',str(R/'code'/(stage+'.py'))],env=env))
            while True:
                rc=[p.poll() for p in children]
                if any(rc):raise SystemExit('stage failed '+str(rc))
                if all(c==0 for c in rc):break
                time.sleep(.5)
        finally:
            for p in children:
                if p.poll() is None:p.terminate()
            for p in children:p.wait()
if __name__=='__main__':
    stage=sys.argv[1]
    check(stage in ('gate31','fit31','dev31') and len(sys.argv)==2,'entry')
    launch(stage)
