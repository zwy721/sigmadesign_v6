"""v6-6a dev-only boundaries and fixed inputs. All artifacts stay in this new run."""
from base4 import *
import time,csv,gzip,signal
from collections import Counter,defaultdict
A,E,DEV=map(lambda k:Path(os.environ[k]),('A','E','DEV_ARCHIVE'))
assert R==D/'runs/v6_6a_prot_soft_repulsion' and BIG==R/'tmp/work'
assert DEV==CACHE/E.name and E.name=='v6_4b_r1_eval30'
PANEL=DEV/'denovo'
SRC=PANEL/'run'
SEEDS=[14317,28109,46703]
MAIN='M2_OPEN_BASE';SP='M2_OPEN_W1_SPARSE';W='M2_OPEN_W1_UNCOND'
ARMS=['Base','A1_Ref_B85_L','A2_Ref_B85_M','A3_Ref_B90_M','A4_Main_B85_L']
DECO=['D0','D1','D2']
roots={A:'06b023864820a4044e4107be77b569d80b7c9e56d6af0432637fdf32ca2f5144',E:'8c5b97212258d6da2c1d2c9804883ef6b362287c7fb77816626feee92e64aacd'}
def boundary(event,args):
    if event in ('open','sqlite3.connect','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes)):
        p=os.path.abspath(os.fsdecode(args[0])).lower()
        if any(v in p for v in ('/v6_5_', '/data/test/', '/official/', '/test_plans.json','/c0_unseen_official_promotion/','/prepared/test/')) or p.endswith(('/official','/test_manifest.csv','/test_lock.json')):
            raise PermissionError('sealed input blocked')
        if '/v6_2e_' in p and not p.endswith(('/code/eval_pk.py','/code/decorate_pk.py')):raise PermissionError('only shared Hybrid/Deco functions permitted')
        if event=='open' and len(args)>2 and isinstance(args[2],int) and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            if any(p.startswith(str(k).lower()+'/') for k in [V,D,CACHE]) and not p.startswith(str(R).lower()+'/'):raise PermissionError('read-only guard')
sys.addaudithook(boundary)
def manifest(d):
    p=d/'ARTIFACTS.sha256'
    assert sha(p)==roots[d]
    return {str(Path(k)):h for h,k in (s.split('  ',1) for s in p.read_text().splitlines())}
def old(d,n):
    assert sha(d/n)==manifest(d)[n],n
    return read(d/n)
def a_read(n):return old(A,str(Path(n).relative_to(A)) if Path(n).is_absolute() else n)
def elog(n):
    assert sha(E/n)==manifest(E)[n]
    return lines(E/n)
def lines(p):
    with p.open() as f:return list(map(json.loads,f))
def emit(f,x):
    f.write(json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda v:v.item())+'\n');f.flush()
def get_tasks():
    jobs=[v for v in elog('TASKS.jsonl') if v['method']=='Proposer-Real']
    assert len(jobs)==90 and sum(v['output']['success'] for v in jobs)==76
    assert all(v['accepted'] and v['slot']==j*4 and v['seed']==SEEDS[j%3] and v['pocket']==v['conditioning_id']==v['backend_target'] for j,v in enumerate(jobs))
    assert [h for h in dict.fromkeys(v['pocket'] for v in jobs)]==[r['pocket'] for r in a_read('TEST_REFERENCES.json')]
    return jobs
def srcdir(job):return PANEL/f"slot_{job['slot']:03}"
def inputfile(job):return srcdir(job)/'inputs'/f"{job['output']['stable_id']}.pt"
def runtime():
    p=Path(os.environ['OUT'])
    if not p.exists():
        p.mkdir(parents=True)
        (p/'checks').mkdir()
        for n in ['CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','PROTOCOL.json','INPUT_MANIFEST.csv','checks/calibration.json']:
            shutil.copyfile(SRC/n,p/n)
    assert (p/'INPUT_MANIFEST.csv').read_text().strip()=='id'
    assert all(sha(p/n)==sha(SRC/n) for n in ['CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','PROTOCOL.json','checks/calibration.json'])
    return p
def bind():
    import witness4,vocab4,backend4,protein4
    for m in (witness4,vocab4,protein4):
        m.R=A;m.read=a_read
    backend4.read=a_read
def solver():
    bind()
    import witness4
    return witness4.Solver()
def lock():
    files={}
    def add(path,expected):
        h=sha(path)
        assert h==expected,pathkey(path)
        files[pathkey(path)]=h
    for d in [A,E]:
        index=manifest(d)
        names=['CONFIG.json','DEVICE.json','FROZEN_AFTER.json','SCORING.json']
        if d==A:names+=['BACKEND_LOCK.json','UNIT_TESTS.json','core_static.npz','VOCAB_AUDIT.json','TEST_REFERENCES.json','test_dev.csv.gz','POCKET_SPLIT_AUDIT.json','FINAL_SELECTION.json','FINAL_SELECTION.sha256']
        else:names+=['TASKS.jsonl','EVAL_PROTOCOL.json','scoring/details.json','INPUT_LOCK.json']
        for n in names+[f for f in index if f.startswith('code/')]:add(d/n,index[n])
    lock=a_read('BACKEND_LOCK.json')
    for k,h in lock['hashes'].items():
        if '/official/' in k:
            n=k.split('/official/')[1]
            if n!='PROTOCOL.json':add(SRC/n,h)
        elif not k.endswith('/official_data.py'):add(Path(os.path.expandvars(k)),h)
    add(SRC/'PROTOCOL.json',lock['scoped_protocol_sha'])
    add(SRC/'checks/calibration.json',lock['calibration_sha'])
    for p,h in PINS.items():
        if p.suffix!='.sqlite':add(p,h)
    assert old(E,'EVAL_PROTOCOL.json')['recipe']=='R1_CD_Reg' and old(E,'EVAL_PROTOCOL.json')['temperature']==.85
    assert old(E,'FROZEN_AFTER.json')['before']==old(E,'FROZEN_AFTER.json')['after']
    s=old(E,'SCORING.json')
    from lock4 import VINA
    for n,h in s['settings']['detected'].items():add(VINA/n,h)
    for job in get_tasks():
        y=job['output'];add(inputfile(job),y['input_sha'])
        for data in y.get('raw',{}),y.get('suffix'):
            if data:
                d=srcdir(job);n=data['arm']
                assert read(d/(n+'.json'))['row']==data
                for ext in ('.pt','.json'):
                    p=d/(n+ext)
                    if p.exists():files[pathkey(p)]=sha(p)
        for f in job['files'].values():add(DEV/f['path'],f['sha256'])
    return files
def protected():
    # Exclude all sealed trees from enumeration. Record boundary directory stats only.
    out={}
    for root in [V,D/'sigmadesign6',*[p for p in sorted((D/'runs').iterdir()) if p!=R]]:
        key=pathkey(root);h=hashlib.sha256();n=0
        if root.name.startswith(('v6_5','v6_2e')):continue
        for here,dirs,files in os.walk(root):
            dirs[:]=[d for d in sorted(dirs) if d not in ('test','official','tmp','.git') and not ('official' in d.lower())]
            for f in sorted(files):
                if 'official' in f.lower() or f in ('test_manifest.csv','test_plans.json','TEST_LOCK.json'):continue
                p=Path(here)/f
                s=p.lstat();n+=1
                h.update(str((str(p.relative_to(root)),s.st_mode,s.st_size,s.st_mtime_ns,s.st_ino)).encode())
        out[key]=[n,h.hexdigest()]
    return out
def device():
    assert os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID' and os.environ['CUDA_VISIBLE_DEVICES']=='7'
    q=subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu,driver_version','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    d=dict(index=int(q[0]),name=q[1],uuid=q[2],bus=q[3],total_MiB=int(q[4]),used_MiB=int(q[5]),util_percent=int(q[6]),driver=q[7],checked=now())
    write('DEVICE.json',d)
    assert d['index']==7 and hashlib.sha256(d['uuid'].encode()).hexdigest()=='ea54ea9366da24b0e9df859dcdc817edc0aabb0d31414319512dd28bb0f90cc4' and hashlib.sha256(d['bus'].encode()).hexdigest()=='c8a6a53f576ba896cf91f242104d01e50a7ebb96d1bf9e1f4ea72409957f2d39' and d['name']==old(E,'DEVICE.json')['name']
    if d['used_MiB']>=1024 or d['util_percent']>=10:raise Blocked('GPU 7 busy')
def stop(stage,func):
    assert not (R/'STOP.json').exists()
    try:func()
    except BaseException as ex:
        write('STOP.json',dict(time=now(),stage=stage,error=str(ex),kind=type(ex).__name__,trace=traceback.format_exc()))
        state(stage,'实验硬停，见 STOP.json','FAILED_INTEGRITY')
        raise
