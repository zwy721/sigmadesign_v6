"""Official seal. Run-local write fence, phase separation, trusted manifests."""
from base4 import *
import time,csv,gzip,itertools,contextlib,random,math
from collections import Counter
from functools import lru_cache
A,U,S,E,C,O=map(lambda n:Path(os.environ[n]),('A','U','S','E','C','O'))
assert R==D/'runs/v7_final_official100_seal' and BIG==R/'.work'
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
        if '/v7_1a_' in p:raise Red('unrelated run')
        if os.environ.get('BLIND')=='1':
            if event=='sqlite3.connect' or any(k in p.lower() for k in ('/vina','/scoring','/scores','/scored','/molecules','/report_v','/receptor','/eval/','/native_ligand','/crossdocked_pocket10/','/cases/')):
                raise Red('blind phase forbidden read '+p)
        change=event in ('os.mkdir','os.remove','os.rename','os.rmdir') or (event=='open' and isinstance(args[2],int) and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if change and p.startswith((str(D.parent)+'/',str(CACHE)+'/')) and p!=str(LOCK) and not any(p==str(x) or p.startswith(str(x)+'/') for x in [R,BIG]):
            raise Red('read-only tree '+p)
sys.addaudithook(boundary)
def manifest(d):
    require(sha(d/'ARTIFACTS.sha256')==ROOTS[d],'source manifest mismatch '+d.name)
    return {str(Path(k)):v for v,k in (line.split('  ',1) for line in (d/'ARTIFACTS.sha256').read_text().splitlines())}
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
            if i:raise Red('Selected GPU locked')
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
        q=subprocess.check_output(['nvidia-smi','-i',str(CARD),'--query-gpu=index,name,uuid,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        require(q[:3]==[str(CARD),'NVIDIA A100-SXM4-80GB',UUID],'physical GPU mismatch')
        log=dict(time=now(),pid=os.getpid(),physical=CARD,name=q[1],uuid=q[2],used_MiB=int(q[3]),free_MiB=int(q[4]))
        write('DEVICE.json',log)
        if int(q[3])<500:return log
        if not i:time.sleep(30)
    raise Red('Selected GPU occupied after recheck')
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

Z=C
ARMPT=ARM/'best_armA_cd_scratch.pt'
B2,D2=map(lambda k:Path(os.environ[k]),('B2','D2'))
EDIT=CACHE/B2.name
ROOTS.update({D2:'4dcdf8ec60992575558dc548339c2eca85845e31a425098e585ebcaa54212bfa',
              B2:'ad43f4531e75f2a8093053c882f4808354ca9c7f5e7a16353ee7cb0a72cb8b78'})
NET=D2/'best_deco_v2.pt'
ARMS=['ArmA_D0','ArmA_D2','DecoV2_D0','DecoV2_D2']
PRIMARY='Active/DecoV2_D2'
DESIGN={'A3':[ARMS[i] for i in (0,1,3)],'Active':ARMS}
CARD=3
def select():
    global CARD,UUID,LOCK
    for i,u in [(3,'GPU-82c895ff-d3e8-d420-8ea8-a23ee0ba63ff'),(4,'GPU-3a00b74a-9865-9d79-6e45-554eee70f6bb')]:
        q=subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=index,name,uuid,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        require(q[:3]==[str(i),'NVIDIA A100-SXM4-80GB',u],'GPU identity')
        lock=CACHE/'.gpu_locks'/f'gpu_{i}.lock'
        if int(q[3])<500 and not lock.exists():
            CARD,UUID,LOCK=i,u,lock
            os.environ['CUDA_VISIBLE_DEVICES']=u
            return
    raise RuntimeError('no free approved GPU')
def checked(root,name):
    p=root/name
    require(sha(p)==manifest(root)[name],'seal mismatch '+pathkey(p))
    return p
def lines(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(map(json.loads,f))
def assets():
    pins={CKPT:PINS[CKPT],ARMPT:PINS[ARMPT],NET:'551264206fbca55b163d7eaf3415e4e09bae0e1e6eec17d32efa13418af98f7c',
          O/'TASKS.jsonl':'c3723fc4ced7cfc4f156a153909a5768aae5d558c03803d78097bb256bf4644a',
          B2/'TASKS.jsonl':'da9c83b824c8b9a7a744b27947d2b3c6329dc1a32a14e3ae8cf8e31375f56161'}
    for d,files in [(D2,'best_deco_v2.pt SPLIT_AUDIT.json FROZEN_AFTER.json code/deco71.py code/replay71.py code/learn71.py'),
                    (B2,'TASKS.jsonl DECISION_LOCK.json'),(O,'TASKS.jsonl CONFIG.json'),(S,'code/force6.py FROZEN_AFTER.json'),
                    (A,'code/backend4.py code/gpu4.py'),(FIVE,'OFFICIAL100_POCKETS_AUDIT.json')]:
        for n in files.split():
            v=sha(checked(d,n))
            require(pins.setdefault(d/n,v)==v,'specified pin')
    pins[EXT/'proteins.pt']=read(FIVE/'OFFICIAL100_POCKETS_AUDIT.json')['cache_sha']
    for p,v in pins.items():require(sha(p)==v,'asset mismatch '+pathkey(p))
    require(read(B2/'DECISION_LOCK.json')['tasks']==pins[B2/'TASKS.jsonl'],'Active lock')
    return {pathkey(p):v for p,v in pins.items()}
def roster():
    old={(r['arm'],r['slot']):r for r in lines(O/'TASKS.jsonl')}
    active=lines(B2/'TASKS.jsonl')
    require(len(old)==3000 and len(active)==1000,'roster')
    ps=read(FIVE/'OFFICIAL100_POCKETS_AUDIT.json')
    require(ps['sources']=={'frozen_read_pocket':24,'official.sqlite':76} and ps['n']==ps['unique']==100,'origin')
    seeds=read(O/'CONFIG.json')['seeds']
    out={}
    for j,x in enumerate(active):
        a=old[BASE,j];b=old['A3_D2',j];i=j//10;h=ps['records'][i]['pocket']
        for r in [x,a,b,old['Base',j]]:
            require((r['slot'],r['id'],r['pocket'],r['seed'])==(j,i,h,seeds[j%10]),'pair alignment')
        require(x['base']['files']==a['files'] and x['base']['output']['success']==a['output']['success']==b['output']['success'],'baseline')
        if a['output']['success']:out['a'+str(j)]=(a,b,j)
        if x['use'][ACTIVE]:
            q=x['edit']
            require(x['accepted'] and q['output']['success'] and (q['pocket'],q['seed'])==(h,a['seed']),'archive edit')
            out['e'+str(j)]=(q,None,j)
    n=sum(k.startswith('a') for k in out)
    both=sum('a'+str(j) in out and 'e'+str(j) in out for j in range(1000))
    require((n,len(out),both)==(835,1002,131),'panel totals')
    return old,active,out
def ident(panel,j,active):
    return ('e' if panel=='Active' and active[j]['use'][ACTIVE] else 'a')+str(j)
def sealed():
    require(not os.environ['CUDA_VISIBLE_DEVICES'] and not (R/'STOP.json').exists(),'CPU phase only')
    lock=read('DECISION_LOCK.json')
    require(lock['primary']==PRIMARY and lock['design']==DESIGN and lock['n']==1002,'panel')
    require(sha(R/'DECISION_LOCK.json')==read('DONE_1.json')['lock'],'decision digest')
    for name,v in lock['pins'].items():require(sha(R/name)==v,'decision drift '+name)
    return lock

