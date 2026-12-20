"""Local runtime and immutable inputs. No CUDA import."""
from base4 import *
import csv, gzip, time, functools, itertools, contextlib, collections
A,E,OLD,DEV,OUT = [Path(os.environ[k]) for k in ('A','E','OLD','DEV_ARCHIVE','OUT')]
SRC=DEV/'denovo/run'
T=D/'runs/v6_1_decoration'
SEED=710001
UUID='GPU-82c895ff-d3e8-d420-8ea8-a23ee0ba63ff'
NAME='NVIDIA A100-SXM4-80GB'
TAU=.26766180051651006
ARMS=['Base_A3','DirV2_S1_A3','DirV2_Final_A3']
BACK='A3_Ref_B90_M'
KS=(6,10,14,16)
PANEL=[14317,28109,46703]
S1=BIG/'best_dir_stage1.pt'
S2=BIG/'best_dir_v2.pt'
DENY=('/v6_5_', '/v6_6b', '/v7_2_', '/data/test/', '/official/', '/test_plans.json',
      '/c0_unseen_official_promotion/', '/prepared/test/', '/test_manifest.csv','/test_lock.json',
      '/geom_linker.sqlite','/crossdocked_pocket10/', '/split_by_name.pt')
assert __debug__ and R==D/'runs/v7_1a_linker_dir_v2' and BIG==CACHE/R.name
class RedLine(Exception):pass

def require(cond,reason):
    if not cond:raise RedLine(reason)

def boundary(event,args):
    if event not in ('open','sqlite3.connect','os.listdir','os.scandir','os.rename','os.remove','os.mkdir','os.rmdir','os.chmod'):return
    for path in (args[:2] if event=='os.rename' else args[:1]):
        if not isinstance(path,(str,bytes)):continue
        p=os.path.abspath(os.fsdecode(path).removeprefix('file:'))
        v=p.lower()
        if any(s in v for s in DENY) or v.endswith('/official') or ('/v6_2e_' in v and not v.endswith(('/code/eval_pk.py','/code/decorate_pk.py'))):
            raise RedLine('sealed path blocked')
        writing=event.startswith('os.') and event not in ('os.listdir','os.scandir')
        if event=='open' and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):writing=True
        if writing and any(p.startswith(str(k)+'/') for k in (V,D,CACHE)):
            if p in (str(CACHE/'.gpu_locks'),str(CACHE/'.gpu_locks/gpu_3.lock'),str(BIG)):continue
            require(p.startswith((str(R)+'/',str(BIG)+'/')),'protected write '+p)
sys.addaudithook(boundary)

@functools.lru_cache(None)
def manifest(d):
    m=d/'ARTIFACTS.sha256'
    require(sha(m)=={A:'06b023864820a4044e4107be77b569d80b7c9e56d6af0432637fdf32ca2f5144',
        E:'8c5b97212258d6da2c1d2c9804883ef6b362287c7fb77816626feee92e64aacd',
        OLD:'2170131b6af75bd1cbb199c7655ddcb6108ddd1f9d24ce65b5277b59136a0735'}[d],'dev manifest')
    return {str(Path(n)):h for h,n in (line.split('  ',1) for line in m.read_text().splitlines())}
def locked(d,n):
    require(sha(d/n)==manifest(d)[n],n+' digest')
    return d/n
def historical(d,n):return read(locked(d,n))
def lines(p):
    with p.open() as f:return list(map(json.loads,f))
def jsonlines(p,rows):
    write(p,''.join(json.dumps(r,allow_nan=False,ensure_ascii=False,default=lambda x:x.item())+'\n' for r in rows))

def stop(stage,error):
    if not (R/'STOP.json').exists():
        write('STOP.json',dict(stage=stage,time=now(),kind=type(error).__name__,reason=str(error),trace=traceback.format_exc()))
        state(stage,'硬停，见 STOP.json','STOPPED')
def incident(stage,error):
    n=len(list(R.glob(f'incident_s{stage}_*')))+1
    d=R/f'incident_s{stage}_{n:02d}'
    d.mkdir()
    for f in ['STATE.json','DEVICE.json','UNIT_TESTS.json','CONFIG.json','LIVE_PROGRESS.md']:
        if (R/f).is_file():shutil.copyfile(R/f,d/f)
    shutil.copytree(R/'code',d/'code',ignore=shutil.ignore_patterns('__pycache__'))
    write(d/'failure.json',dict(stage=stage,error=str(error),time=now(),type=type(error).__name__,trace=traceback.format_exc()))
    if n>3:stop(stage,error)
    else:state(stage,'工程异常已存档，等待断点修复','INCIDENT',incident=d.name)
    return n
def mark(stage,**extra):
    write(f'STAGE{stage}_DONE.json',dict(stage=stage,completed=now(),**extra))
    state(stage,f'Stage {stage} 已完成','COMPLETED' if stage==3 else 'RUNNING',**extra)
def done(stage):return (R/f'STAGE{stage}_DONE.json').exists()

def query():
    q=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=index,name,uuid,pci.bus_id,memory.used,memory.free',
                               '--format=csv,noheader,nounits'],text=True).strip().split(', ')
    require(q[:3]==['3',NAME,UUID],'GPU 3 identity mismatch')
    return dict(index=3,name=q[1],uuid=q[2],bus=q[3],used_MiB=int(q[4]),free_MiB=int(q[5]),time=now())
@contextlib.contextmanager
def exclusive():
    lock=CACHE/'.gpu_locks/gpu_3.lock'
    lock.parent.mkdir(exist_ok=True)
    held=False
    try:
        checks=[]
        for attempt in range(2):
            d=query()
            if d['used_MiB']<500:
                try:
                    with lock.open('x') as f:
                        held=True
                        print(json.dumps(dict(pid=os.getpid(),task=R.name,time=now())),file=f)
                except FileExistsError:d['locked']=True
            checks.append(d)
            write('DEVICE.json',dict(**d,checks=checks,pid=os.getpid(),runtime_checked=False))
            if held:break
            if attempt==0:
                state('GPU','GPU 3 显存或锁被占用，30 秒后复检一次')
                time.sleep(30)
        require(held,'GPU 3 busy or locked after 30 seconds')
        yield
    finally:
        if held and lock.exists() and read(lock)['pid']==os.getpid():lock.unlink()
def cuda():
    require(os.environ['CUDA_VISIBLE_DEVICES']==UUID and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8','CUDA settings')
    import torch
    require(not torch.cuda.is_initialized(),'premature CUDA init')
    q=query()
    require(q['used_MiB']<500,'GPU memory changed before initialization')
    require(torch.cuda.device_count()==1,'unexpected visible device count')
    p=torch.cuda.get_device_properties(0)
    require('GPU-'+str(p.uuid).removeprefix('GPU-')==UUID and p.name==NAME,'runtime GPU mismatch')
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    dev=torch.device('cuda:0')
    require(torch.arange(5,dtype=torch.float32,device=dev).square().sum().item()==30 and not torch.is_autocast_enabled(),'GPU probe')
    write('DEVICE.json',dict(read('DEVICE.json'),runtime_checked=True,torch_uuid=str(p.uuid),torch=str(torch.__version__),
        cuda=torch.version.cuda,probe=True,pre_cuda=q,tf32=False,amp=False,benchmark=False,deterministic=True))
    return dev

def settings():
    return dict(version='v7-1a',seed=SEED,device=dict(index=3,uuid=UUID,used_mib_lt=500,retry_s=30,fallback=False),
        dtype='FP32 deterministic',tf32=False,amp=False,benchmark=False,train_only='cd_linker_bare.train',pocket_dropout=0.,
        frozen=['SigmaDock','C1b','Deco_ArmA','C0'],decoder='ConnectionDecoder(128) from C0',tau_A=TAU,
        objective=dict(soft_target=1.,geom_bad_mass=.5,edge_balanced_bce=.1,cos_min=.35,abs_error_max_A=.35),
        noise=[[.50,.002,.25],[.30,.25,.60],[.20,.60,.90]],optimizer='AdamW',batch=16,initial_microbatch=4,clip=1.,weight_decay=.01,
        stage1=dict(steps=16000,lr=1e-4,warmup=500,decay='cosine to zero',validation=2000,static=512,selection='min mean per-complex soft NLL'),
        stage2=dict(steps=8000,lr=3e-5,warmup=0,decay='cosine to zero',validation=1000,proxy=128,parents=1000,ks=KS,
            label='clean ground-truth reference slots; compute violation on observed pose',
            mixture='70:30 loss per update; five steps use 5,5,5,5,4 trajectory states out of 16',
            selection='min 0.5 static NLL + 0.5 fixed trajectory NLL; include stage1 and retain it on ties'),
        stage3=dict(arms=ARMS,proposer='R1_CD_Reg',temperature=.85,seeds=PANEL,backend=BACK,decoration='D0',zero_slots=[0,4,8,12],
            bootstrap=dict(unit='pocket',n=2000,seed=642011),vina=dict(version='1.2.5',seed=642014,steps=200)),
        data_access='train/validation only; locked development exclusion metadata; never open Official 100 data')
