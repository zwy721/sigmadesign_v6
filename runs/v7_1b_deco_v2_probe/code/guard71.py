from base4 import *
import time,csv,gzip,itertools,contextlib
from collections import Counter
A,U,S,E=map(lambda n:Path(os.environ[n]),('A','U','S','E'))
assert R==D/'runs/v7_1b_deco_v2_probe' and BIG==CACHE/R.name
UUID='GPU-82c895ff-d3e8-d420-8ea8-a23ee0ba63ff'
class Red(RuntimeError):pass
def require(ok,msg):
    if not ok: raise Red(msg)
def boundary(event,args):
    if event not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename','sqlite3.connect'):return
    for item in args[:2 if event=='os.rename' else 1]:
        if not isinstance(item,(str,bytes)):continue
        p=os.path.abspath(os.fsdecode(item).removeprefix('file:')).split('?')[0]
        low=p.lower()
        if any(x in low for x in ['/v6_2e_', '/v6_5_', '/v6_6b_', '/v7_1a_', '/v7_2b_', '/official/', '/data/test/','/prepared/test/','/test_plans.json','/test_manifest.csv','/test_lock.json','/c0_unseen_official_', '/crossdocked_pocket10/', '/split_by_name.pt']):
            raise Red('forbidden path blocked before access')
        change=event in ('os.mkdir','os.remove','os.rename') or (event=='open' and isinstance(args[2],int) and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if change and p.startswith((str(D.parent)+'/',str(CACHE)+'/')) and not any(p==str(x) or p.startswith(str(x)+'/') for x in [R,BIG,CACHE/'.gpu_locks']):
            raise Red('read-only tree '+p)
sys.addaudithook(boundary)
def manifest(d):
    tags={Z:"4f47cc18fa09782d0ea0262c35e571d35399bc722883c7fded65495b3361c091",A:'06b023864820a4044e4107be77b569d80b7c9e56d6af0432637fdf32ca2f5144',
          U:'8c970e66b6fd85d6f4a36252182c174858ef081aaccaff7893a9a938f45c0ed0',
          S:'2170131b6af75bd1cbb199c7655ddcb6108ddd1f9d24ce65b5277b59136a0735',
          E:'8c5b97212258d6da2c1d2c9804883ef6b362287c7fb77816626feee92e64aacd'}
    require(sha(d/'ARTIFACTS.sha256')==tags[d],'source manifest mismatch')
    return {str(Path(k)):v for v,k in (line.split('  ',1) for line in (d/'ARTIFACTS.sha256').read_text().splitlines())}
Z=Path(os.environ['Z'])
DECO=B/'cd_deco_clean.sqlite'
ARMPT=ARM/'best_armA_cd_scratch.pt'
def check_inputs():
    files={CKPT:PINS[CKPT],ARMPT:PINS[ARMPT],DECO:'7b17a755da7f7e8715333a021eb96079891b03476454c31b808ceab1eead223a'}
    for d,names in [(A,'POCKET_SPLIT_AUDIT.json train.csv.gz val_select.csv.gz test_dev.csv.gz'),(S,'FROZEN_AFTER.json code/force6.py'),(Z,'TASKS.jsonl')]:
        m=manifest(d)
        for n in names.split():files[d/n]=m[n]
    for p,h in files.items():require(sha(p)==h,'frozen hash mismatch '+pathkey(p))
    lock={pathkey(k):v for k,v in files.items()}
    if (R/'INPUT_LOCK.json').is_file():require(read('INPUT_LOCK.json')==lock,'input lock changed')
    else:write('INPUT_LOCK.json',lock)
    return lock
def split():
    import reader
    audit=read(A/'POCKET_SPLIT_AUDIT.json')
    seen={k:set() for k in ['pocket','identity','inchi14','parent','scaffold']}
    sets={};before={};exclusions={};checks={}
    db=reader.connect(B,'cd_deco_clean')
    idx={(s,str(i)):(str(parent),hashlib.sha256(sc.encode()).hexdigest(),uid) for s,i,parent,sc,uid in db.execute('select split,id,parent,scaffold,uid from examples')}
    for s in ('test_dev','val_select','train'):
        with gzip.open(A/(s+'.csv.gz'),'rt') as f:rows=list(csv.DictReader(f))
        require(len(rows)==audit['final'][s]['rows'] and sha(A/(s+'.csv.gz'))==audit['digests'][s+'.csv.gz'],'roster mismatch')
        before[s]=len(rows)
        kept=[];skip=Counter()
        for x in rows:
            ref=idx.get((x['original'],x['id']))
            if ref is None:
                require(s=='test_dev','id outside deco db')
            else:
                require(ref[:2]==(x['parent'],x['scaffold']),'parent/scaffold join failed')
                x['uid']=ref[2]
            for k in seen:
                if x[k] in seen[k]:skip[k]+=1;break
            else:kept.append(x)
        for k in seen:seen[k].update(x[k] for x in kept)
        sets[s]=kept;exclusions[s]=skip
    for a,b in itertools.combinations(sets,2):
        checks[a+'__'+b]={k:len({x[k] for x in sets[a]}&{x[k] for x in sets[b]}) for k in seen}
    for s in sets:checks[s+'__Official100']={k:audit['official_overlap'][s][k] for k in ('pocket','identity','inchi14')}
    st=dict(policy='v6-4a certified subset of cd_deco_clean. test_dev > val_select > train. Exclude shared pocket, parent, identity, connectivity and Murcko scaffold between these three.',original_db=dict(Counter(x[0] for x in idx)),certified=before,removed_by_first_match=exclusions,kept={s:len(r) for s,r in sets.items()},pockets={s:len({x['pocket'] for x in r}) for s,r in sets.items()},overlap=checks,official='Inherited pocket, parent and connectivity exclusion from sealed aggregate audit. No Official files or pockets opened. Official scaffold holdout is not claimed.',audit_sha=sha(A/'POCKET_SPLIT_AUDIT.json'),exclusion_digest=audit['exclusion_digest'],digests={s:digest(r) for s,r in sets.items()})
    write('SPLIT_AUDIT.json',st)
    require(st['pockets']['test_dev']==30 and audit['exclusions']['pocket']==100 and not any(sum(v.values()) for v in checks.values()),'split leakage')
    write(BIG/'sets.json',{s:sets[s] for s in ['train','val_select']})
    db.close()
def hardware():
    q=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=index,name,uuid,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    require(q[:3]==['3','NVIDIA A100-SXM4-80GB',UUID],'physical GPU mismatch')
    log=dict(time=now(),pid=os.getpid(),physical=3,name=q[1],uuid=q[2],used_MiB=int(q[3]),free_MiB=int(q[4]))
    write('DEVICE.json',log)
    return log
@contextlib.contextmanager
def exclusive():
    p=CACHE/'.gpu_locks'
    if not p.exists():p.mkdir(exist_ok=True)
    f=p/'gpu_3.lock'
    waited=False
    while True:
        try:fd=os.open(f,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        except FileExistsError:fd=None
        if fd is not None:
            inode=os.fstat(fd).st_ino
            try:
                with os.fdopen(fd,'w') as g:json.dump(dict(pid=os.getpid(),task=R.name,uuid=UUID),g)
                if hardware()['used_MiB']<500:
                    yield
                    return
            finally:
                if f.exists() and f.stat().st_ino==inode:f.unlink()
        if not waited:state(read('STATE.json')['stage'],'等待物理 GPU 3 空闲，未初始化 CUDA','WAIT_GPU3')
        waited=True
        time.sleep(30)
def gpu():
    import torch
    require(os.environ['CUDA_VISIBLE_DEVICES']=='3' and not torch.cuda.is_initialized(),'visibility/preinit')
    log=hardware()
    require(log['used_MiB']<500,'GPU3 pre-init memory gate')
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
def incident(tag,detail):
    stage=read('STATE.json')['stage'] if (R/'STATE.json').exists() else '0'
    path=R/f'incident_{stage}_{tag}_{time.time_ns()}'
    path.mkdir()
    for n in ['STATE.json','DEVICE.json','UNIT_TESTS.json','LIVE_PROGRESS.md']:
        if (R/n).exists():shutil.copy2(R/n,path/n)
    shutil.copytree(R/'code',path/'code')
    write(path/'failure.json',dict(time=now(),stage=stage,trace=detail))
    return len(list(R.glob(f'incident_{stage}_*')))
def mark(tag,msg):
    write(f'DONE_{tag}.json',dict(time=now(),stage=tag))
    state(tag,msg,'COMPLETED_STAGE')
def run(fn):
    if (R/'STOP.json').exists():raise SystemExit('hard stop')
    try:fn()
    except BaseException as ex:
        stage=read('STATE.json')['stage'] if (R/'STATE.json').is_file() else '0'
        detail=traceback.format_exc()
        hard=isinstance(ex,(Red,FloatingPointError,AssertionError,PermissionError)) or 'nonfinite' in str(ex).lower()
        count=0 if hard else incident('failure',detail)
        if hard or count>3:
            write('STOP.json',dict(time=now(),stage=stage,reason=str(ex),trace=detail,incidents=count))
            state(stage,'硬停，详见 STOP.json','STOPPED')
        else:state(stage,'已归档工程异常，等待从已保存进度恢复','INCIDENT',count=count)
        raise
