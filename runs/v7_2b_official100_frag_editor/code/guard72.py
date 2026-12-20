"""v7-2b read-only inference context for the pinned v7-2 modules."""
from base4 import *
import time,csv,gzip,itertools,contextlib,random,math
from collections import Counter
from functools import lru_cache
A,U,S,E,C,O=map(lambda n:Path(os.environ[n]),('A','U','S','E','C','O'))
assert R==D/'runs/v7_2b_official100_frag_editor' and BIG==CACHE/R.name
FIVE=D/'runs/v6_5_official100_denovo'
EXT=CACHE/FIVE.name
ORIG=EXT/'R1_CD_Reg/denovo'
ARCH=O/'tmp/work'
UUID='GPU-82c895ff-d3e8-d420-8ea8-a23ee0ba63ff'
LOCK=CACHE/'.gpu_locks/gpu_3.lock'
MODEL='db4df79d21ad94521e32a067a196704f3f54adaf20b24a80e85bd646d7910b79'
CAL='9214c9eeea90b5c8f1038f780426f980a822e0c2bb979ca35796eb7ba418308c'
ROOTS={A:'06b023864820a4044e4107be77b569d80b7c9e56d6af0432637fdf32ca2f5144',
       U:'8c970e66b6fd85d6f4a36252182c174858ef081aaccaff7893a9a938f45c0ed0',
       S:'2170131b6af75bd1cbb199c7655ddcb6108ddd1f9d24ce65b5277b59136a0735',
       C:'4f47cc18fa09782d0ea0262c35e571d35399bc722883c7fded65495b3361c091',
       O:'c65ca4a4c0e279fe8993f858b46f82c904d9f4aa10399130f5d9ea83590786c1',
       FIVE:'4275d74a1794051e609c806c4630e114a7db1ac072be5997198488412dbfda76'}
BASE='A3_D0'
ACTIVE='V7_Edit_Active'
CONS='V7_Edit_Cons'
RESCUE='Active_RescueOnly'
POL=(BASE,ACTIVE,CONS,RESCUE)
class Red(RuntimeError):pass
def require(ok,msg):
    if not ok:raise Red(msg)
def boundary(event,args):
    if event not in ('open','os.mkdir','os.remove','os.rename','os.rmdir','sqlite3.connect'):return
    for item in args[:2 if event=='os.rename' else 1]:
        if not isinstance(item,(str,bytes)):continue
        p=os.path.abspath(os.fsdecode(item).removeprefix('file:')).split('?')[0]
        if '/v7_1a_' in p or '/v7_1b_' in p:raise Red('unrelated run')
        if os.environ.get('BLIND')=='1':
            if event=='sqlite3.connect' or any(k in p.lower() for k in ('/vina','/scoring','/scores','/receptor','/eval/','/native_ligand','/crossdocked_pocket10/','/cases/')):
                raise Red('blind phase forbidden read '+p)
        change=event in ('os.mkdir','os.remove','os.rename','os.rmdir') or (event=='open' and isinstance(args[2],int) and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if change and p.startswith((str(D.parent)+'/',str(CACHE)+'/')) and p!=str(LOCK) and not any(p==str(x) or p.startswith(str(x)+'/') for x in [R,BIG]):
            raise Red('read-only tree '+p)
sys.addaudithook(boundary)
def manifest(d):
    require(sha(d/'ARTIFACTS.sha256')==ROOTS[d],'source manifest mismatch '+d.name)
    return {str(Path(k)):v for v,k in (line.split('  ',1) for line in (d/'ARTIFACTS.sha256').read_text().splitlines())}
def assets72():
    files={p:v for p,v in PINS.items() if p.suffix!='.sqlite'}
    for d,names in [(A,'VOCAB_AUDIT.json BACKEND_LOCK.json vocabulary.csv.gz core_static.npz code/witness4.py code/model4.py code/backend4.py code/gpu4.py code/protein4.py'),(U,'code/witness_b.py'),(S,'FROZEN_AFTER.json CONFIG.json code/force6.py code/gpu6.py'),(FIVE,'OFFICIAL100_POCKETS_AUDIT.json'),(O,'CONFIG.json TASKS.jsonl FROZEN_AFTER.json'),(C,'SPLIT_AUDIT.json best_critic_editor.pt CALIBRATED_THRESHOLDS.json code/edit72.py code/network72.py code/engine72.py code/common_b.py code/gates72.py code/data72.py')]:
        m=manifest(d)
        for n in names.split():files[d/n]=m[n]
    require(files[C/'best_critic_editor.pt']==MODEL and files[C/'CALIBRATED_THRESHOLDS.json']==CAL,'registration hash')
    for p,h in files.items():require(sha(p)==h,'asset drift '+pathkey(p))
    files[EXT/'proteins.pt']=read(FIVE/'OFFICIAL100_POCKETS_AUDIT.json')['cache_sha']
    require(sha(EXT/'proteins.pt')==files[EXT/'proteins.pt'],'pockets digest')
    require(not any(sum(v.values()) for v in read(C/'SPLIT_AUDIT.json')['overlap'].values()),'training leak')
    cal=read(C/'CALIBRATED_THRESHOLDS.json')
    require(cal['split']=='val_select' and cal['sha']==MODEL and cal['high']['tau']==.1928240805864334 and cal['mid']['tau']==.027525128796696663,'calibration drift')
    return {pathkey(k):v for k,v in files.items()}
def config():
    prev=read(O/'CONFIG.json')
    return dict(version='v7-2b',training_steps=0,tuning=False,cross_selection=False,reroll=False,primary=ACTIVE,diagnostics=[CONS,RESCUE],
        baseline='v6-6b/R1_CD_Reg/A3_D0',slots=1000,seeds=prev['seeds'],panels=prev['panels'],precision='deterministic FP32, TF32/AMP/cuDNN benchmark off',
        gpu=3,uuid=UUID,max_used_exclusive_MiB=500,recheck_s=30,fallback=False,weight=MODEL,calibration=CAL,
        thresholds=read(C/'CALIBRATED_THRESHOLDS.json'),active='p_bad >= mid and gap > 0',cons='(p_bad >= high or failure or E75 > 0) and gap >= 0.15',
        rescue_only='accepted Active where baseline failed',candidate='union, one edit72.edit per slot, unchanged rollback',k=6,t=.2713574469089508,main=11,suffix=9,refine='A3_Ref_B90_M',deco='D0',
        tests=[0,10,20,30,40,50],se3_seed=72001,scoring=dict(version='1.2.5',meeko='0.7.1',seed=642014,box='max(span+12,24)',min_steps=200,exhaustiveness=8,NA=[24],controls='first unchanged scorable per distinct ID until 10, exact archive reuse'),
        bootstrap=dict(unit='official ID',n=2000,seed=642011,ci=[.025,.975]),cases='Active after lock. First disconnected rescue, then paired wins ranked by min(Score gain,Dock gain), sum, slot. Prioritize panel coverage and distinct IDs. Report any shortage.',
        source_manifests={p.name:h for p,h in ROOTS.items()})
def mark(s,msg,**kw):
    write('DONE_'+s+'.json',dict(time=now(),**kw))
    state(s,msg)
def protect(phase,fn):
    if (R/'STOP.json').exists() or (R/'ERROR.json').exists():raise SystemExit('stopped, check incident')
    try:fn()
    except BaseException as ex:
        s=read('STATE.json')['stage'] if (R/'STATE.json').exists() else phase
        hard=isinstance(ex,(Red,AssertionError,FloatingPointError)) or any(k in str(ex).lower() for k in ('nonfinite','nan','out of range float','infinity')) or len(list(R.glob('incident_'+s+'_*')))>=3
        name='STOP.json' if hard else 'ERROR.json'
        write(name,dict(phase=s,time=now(),kind=type(ex).__name__,detail=str(ex),trace=traceback.format_exc()))
        state(s,str(ex) or type(ex).__name__,'STOP' if hard else 'INCIDENT')
        raise
@contextlib.contextmanager
def exclusive():
    for i in range(2):
        try:
            fd=os.open(LOCK,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
            break
        except FileExistsError:
            if i:raise Red('GPU 3 locked')
            time.sleep(30)
    ino=os.fstat(fd).st_ino
    try:
        with os.fdopen(fd,'w') as g:json.dump(dict(pid=os.getpid(),task=R.name,uuid=UUID,time=now()),g)
        hardware()
        yield
    finally:
        if LOCK.exists() and LOCK.stat().st_ino==ino:LOCK.unlink()
def hardware():
    for i in range(2):
        q=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=index,name,uuid,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        require(q[:3]==['3','NVIDIA A100-SXM4-80GB',UUID],'physical GPU mismatch')
        log=dict(time=now(),pid=os.getpid(),physical=3,name=q[1],uuid=q[2],used_MiB=int(q[3]),free_MiB=int(q[4]))
        write('DEVICE.json',log)
        if int(q[3])<500:return log
        if not i:time.sleep(30)
    raise Red('GPU 3 occupied after recheck')
def gpu():
    import torch
    require(os.environ['CUDA_VISIBLE_DEVICES']==UUID and not torch.cuda.is_initialized(),'visibility/preinit')
    log=hardware()
    require(torch.cuda.device_count()==1,'device count')
    prop=torch.cuda.get_device_properties(0)
    require('GPU-'+str(prop.uuid).removeprefix('GPU-')==UUID and prop.name==log['name'],'runtime identity')
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(72000)
    dev=torch.device('cuda:0')
    require(not torch.is_autocast_enabled() and torch.arange(5,device=dev,dtype=torch.float32).square().sum().item()==30,'FP32 check')
    write('DEVICE.json',dict(log,runtime=str(prop.uuid),torch=str(torch.__version__),deterministic=True,tf32=False,amp=False,benchmark=False))
    return dev
