from base4 import *
import time,csv,gzip,itertools,contextlib
from collections import Counter
A,U,S,E=map(lambda n:Path(os.environ[n]),('A','U','S','E'))
assert R==D/'runs/v7_2_frag_critic_editor' and BIG==CACHE/R.name
UUID='GPU-3a00b74a-9865-9d79-6e45-554eee70f6bb'
class Red(RuntimeError):pass
def require(ok,msg):
    if not ok: raise Red(msg)
def boundary(event,args):
    if event not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename','sqlite3.connect'):return
    for item in args[:2 if event=='os.rename' else 1]:
        if not isinstance(item,(str,bytes)):continue
        p=os.path.abspath(os.fsdecode(item).removeprefix('file:')).split('?')[0]
        low=p.lower()
        if any(x in low for x in ['/v6_2e_', '/v6_5_', '/v6_6b_', '/v7_1a_', '/official/', '/data/test/','/prepared/test/','/test_plans.json','/test_manifest.csv','/test_lock.json','/c0_unseen_official_', '/crossdocked_pocket10/', '/split_by_name.pt']):
            raise Red('forbidden path blocked before access')
        change=event in ('os.mkdir','os.remove','os.rename') or (event=='open' and isinstance(args[2],int) and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if change and p.startswith((str(D.parent)+'/',str(CACHE)+'/')) and not any(p==str(x) or p.startswith(str(x)+'/') for x in [R,BIG,CACHE/'.gpu_locks']):
            raise Red('read-only tree '+p)
sys.addaudithook(boundary)
def manifest(d):
    tags={A:'06b023864820a4044e4107be77b569d80b7c9e56d6af0432637fdf32ca2f5144',
          U:'8c970e66b6fd85d6f4a36252182c174858ef081aaccaff7893a9a938f45c0ed0',
          S:'2170131b6af75bd1cbb199c7655ddcb6108ddd1f9d24ce65b5277b59136a0735',
          E:'8c5b97212258d6da2c1d2c9804883ef6b362287c7fb77816626feee92e64aacd'}
    require(sha(d/'ARTIFACTS.sha256')==tags[d],'source manifest mismatch')
    return {str(Path(k)):v for v,k in (line.split('  ',1) for line in (d/'ARTIFACTS.sha256').read_text().splitlines())}
def check_inputs():
    files={p:v for p,v in PINS.items() if p.name!='geom_linker.sqlite'}
    for d,names in [(A,'POCKET_SPLIT_AUDIT.json VOCAB_AUDIT.json train.csv.gz val_select.csv.gz train_tokens.csv.gz val_select_tokens.csv.gz test_dev.csv.gz vocabulary.csv.gz core_static.npz code/witness4.py code/model4.py'),(U,'best_R1_CD_Reg.pt code/witness_b.py'),(S,'FROZEN_AFTER.json CONFIG.json code/force6.py code/gpu6.py')]:
        m=manifest(d)
        for n in names.split():files[d/n]=m[n]
    for p,h in files.items():require(sha(p)==h,'frozen hash mismatch '+pathkey(p))
    lock={pathkey(k):v for k,v in files.items()}
    if (R/'INPUT_LOCK.json').is_file():require(read('INPUT_LOCK.json')==lock,'input lock changed')
    else:write('INPUT_LOCK.json',lock)
    return lock
def table(n):
    with gzip.open(A/(n+'.csv.gz'),'rt') as f:return list(csv.DictReader(f))
def split():
    audit=read(A/'POCKET_SPLIT_AUDIT.json')
    sets={s:table(s) for s in ['train','val_select','test_dev']}
    for k,rows in sets.items():
        require(len(rows)==audit['final'][k]['rows'] and sha(A/(k+'.csv.gz'))==audit['digests'][k+'.csv.gz'],'roster mismatch')
        require(all(int(r['n']) in range(2,11) for r in rows),'N')
        if k!='test_dev':
            tokens=table(k+'_tokens')
            require(len(tokens)==len(rows) and all(x['id']==y['id'] and x['inchi14']==y['inchi14'] and len(y['bag'].split())==int(x['n']) and all(0<=int(v)<2183 for v in y['bag'].split()) for x,y in zip(rows,tokens)),'active keys')
    # Keep test priority, remove matching ligand connectivities before any payload read.
    before={k:len(v) for k,v in sets.items()}
    excluded={x['inchi14'] for x in sets['test_dev']}
    for k in ['val_select','train']:
        sets[k]=[x for x in sets[k] if x['inchi14'] not in excluded]
        excluded.update(x['inchi14'] for x in sets[k])
    overlap={a+'__'+b:{key:len({x[key] for x in sets[a]}&{x[key] for x in sets[b]}) for key in ('pocket','identity','inchi14')} for a,b in itertools.combinations(sets,2)}
    for k in sets:overlap[k+'__Official100']={field:audit['official_overlap'][k][field] for field in ('pocket','identity','inchi14')}
    out=dict(before=before,kept={s:len(r) for s,r in sets.items()},pockets={s:len({x['pocket'] for x in r}) for s,r in sets.items()},overlap=overlap,
             policy='test_dev > val_select > train by InChIKey14. Pocket identity by SHA256. No scaffold or protein sequence holdout.',
             official='v6-4a sealed exclusion audit, subset inheritance. No Official files opened.',exclusion_digest=audit['exclusion_digest'],rosters=audit['digests'],audit_sha=sha(A/'POCKET_SPLIT_AUDIT.json'))
    write('SPLIT_AUDIT.json',out)
    require(out['pockets']['test_dev']==30 and audit['exclusions']['pocket']==100 and not any(sum(v.values()) for v in overlap.values()),'split leakage')
    return sets
def hardware():
    for i in range(2):
        q=subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=index,name,uuid,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        require(q[:3]==['4','NVIDIA A100-SXM4-80GB',UUID],'physical GPU mismatch')
        log=dict(time=now(),pid=os.getpid(),physical=4,name=q[1],uuid=q[2],used_MiB=int(q[3]),free_MiB=int(q[4]))
        write('DEVICE.json',log)
        if int(q[3])<500:return log
        if not i:
            incident('busy4',str(log))
            time.sleep(30)
    raise Red('GPU 4 occupied after recheck, no fallback')
@contextlib.contextmanager
def exclusive():
    p=CACHE/'.gpu_locks'
    if not p.exists():p.mkdir(exist_ok=True)
    f=p/'gpu_4.lock'
    try:fd=os.open(f,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError:
        time.sleep(30)
        if f.exists():raise Red('GPU 4 locked')
        fd=os.open(f,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try:
        with os.fdopen(fd,'w') as g:json.dump(dict(pid=os.getpid(),task=R.name,uuid=UUID),g)
        hardware()
        yield
    finally:f.unlink()
def gpu():
    import torch
    require(os.environ['CUDA_VISIBLE_DEVICES']=='4' and not torch.cuda.is_initialized(),'visibility/preinit')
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
