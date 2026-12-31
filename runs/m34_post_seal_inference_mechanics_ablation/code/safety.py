"""CPU-only guard, audited allowlists and transactional run metadata."""
import csv, datetime, gzip, hashlib, itertools, json, os, shutil, sqlite3, sys
from pathlib import Path
from types import ModuleType

R, V6, V5, CACHE, CKPT, A, Z, TMP = [Path(os.environ[k]) for k in
    ('R','V6','V5','CACHE_ROOT','SIGMADOCK_CHECKPOINT','A','Z','BIG')]
REF = V6/'runs/v7_1b_deco_v2_probe'
CACHE71 = CACHE/REF.name
CACHE72 = CACHE/Z.name
GEOM = CACHE/'v6_2b_geom_cache'
LOCKS = CACHE/'.gpu_locks'
TRAIN_DB = V5/'experiments/2026-12/11/crossdocked2020_30000/runs/data/train/official.sqlite'
M29=V6/'runs/m29_b1_sm10a_multifrag_anchor'
START=M29/'.work/ema_5000.pt'
assert R == V6/'runs/m34_post_seal_inference_mechanics_ablation' and TMP == R/'.work' and R.resolve()==R
H=V6/'runs/u1_unified_smallmol'
M25=V6/'runs/m25_surgical_polish'
WEIGHT=START
W_SHA='54f41cb0440a887d4b448662bbdba89d1f27c1d7a09d0206e21d6132522ea54e'
DEV_SEEDS=[14317,28109,46703]
class Stop(RuntimeError):
    """Terminal scientific failure, never retried."""
def check(ok, msg):
    if not ok:
        raise Stop(msg)
# No import of the historical dataset builder.
prep=ModuleType('sigmadesign6.prepare')
def blocked(*a,**kw):
    raise Stop('historical dataset loader blocked')
prep.ro=blocked
prep.ORIGINAL=TMP/'blocked'
sys.modules[prep.__name__]=prep

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def read(p):
    return json.loads((R/p).read_bytes())
def write(p,obj):
    dest=R/p
    if not dest.parent.exists():dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+f'.{os.getpid()}.part')
    tmp.write_text(obj if isinstance(obj,str) else json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item(),allow_nan=False)+'\n')
    tmp.replace(dest)
def status(stage, **kw):
    rec=dict(stage=stage,pid=os.getpid(),time=datetime.datetime.now().astimezone().isoformat(),**kw)
    write(TMP/f'state_{os.getpid()}.json',rec)
    print(json.dumps(rec,ensure_ascii=False),flush=True)
def fixed(p,h):
    check(sha(p)==h,'checksum mismatch '+p.name)
def db(p):
    return sqlite3.connect(p.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
def roster():
    raise Stop('no training / selection roster in M33')

def assets():
    target=Path(os.environ['SIGMADOCK_CACHE'])
    for p,h in zip(sorted((V6/'tmp/igso_cache').glob('*/*.pt')),['9401ba48578cb9e9e42c1a123658d605c0988558a2de2acc455e94706e6c5730','b0374d13a27810148f8074aac5a23f85ed98c5830be78eea00175f358c6a6dca','ae6509b2d8e221eb6021572a206c3fbdc1b07fc765940bc8978ea447c3ed5dfe'],strict=True):
        q=target/p.parent.name/p.name
        q.parent.mkdir(parents=True,exist_ok=True)
        if not q.exists():
            fixed(p,h)
            t=q.with_suffix(f'.{os.getpid()}.tmp')
            shutil.copyfile(p,t);t.replace(q)
        fixed(q,h)
import time,fcntl,re
TITLE='Post-Seal Zero-Training Inference Mechanics Ablation'
META=dict(title=TITLE,training_steps=0,tuning=0,reselection=0,precision='FP32',tf32=False,autocast=False,deterministic=True,
          checkpoint=W_SHA,protected_commit='3c6e0779b5c3ee4b1139f1159ffd10a7fdfdcfa8')
M=V6/'runs/m32_v2_b1_official_seal'
OLD=M/'.work'
P=OLD/'pb'
C=V6/'runs/m33c_c_mode_baghead_clash_dev'
D=V6/'runs/m33b_zero_train_docking_ablation'
F=V6/'runs/v7_final_official100_seal'
PRIOR=V6/'runs/m25_official100_seal'
FULL=V6/'runs/m26_full_pb_and_dockq_audit'
Q=V6/'runs/v6_6b_official100_prot_repulsion'
EXT=CACHE/'v6_5_official100_denovo'
PB=Path('/data2/zhouwanyao/geom_crossdocked_20261022/raw/posebusters_8278563/posebusters_benchmark_set')
REFROOT=V6/'runs/m26_pb428_docking_bench/.work/inputs'
BIN=Path.home()/'anaconda3/envs/vina_work/bin'
MODEL,MODEL_SHA=START,W_SHA
BL=TMP/'blind'
CD=TMP/'cd'
EV=TMP/'eval'
SEAL=TMP/'sealed'
WORK=Path(sys.argv[0]).name
def boundary(event,args):
    if event not in ('open','os.rename','os.remove','os.mkdir','os.rmdir','os.truncate','os.chmod','os.listdir','os.scandir'):return
    for name in args[:2 if event=='os.rename' else 1]:
        if not isinstance(name,(str,bytes,Path)):continue
        p=Path(os.path.abspath(os.fsdecode(name)))
        if not str(p).startswith((str(V6.parent)+'/', '/data2/')):continue
        write_op=event not in ('open','os.listdir','os.scandir') or (event=='open' and args[2] & (os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC))
        if write_op:check(p.is_relative_to(R) or (p.parent==LOCKS and WORK in ('launch.py','extra.py','reclaim.py','supervise.py') and p.match('gpu_*.lock')),'protected write '+str(p))
        if p.name=='ref.sdf':check(WORK in ('redock.py','priors.py') and p.is_relative_to(REFROOT) and (SEAL/(p.parents[1].name+'.json')).is_file(),'no ref')
        check(not p.name.endswith('_ligands.sdf'),'no raw ligand')
        if p.suffix in ('.pt','.ckpt','.pth') and not p.is_relative_to(TMP):
            check(p in (START,GEOM/'bodies_bare_geom_union.pt',Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock/net/Jd.pt')
                or p.is_relative_to(V6/'tmp/igso_cache') or (p.is_relative_to(OLD) and p.name in ('graph.pt','M2_OPEN_BASE.pt')),'weight denied '+str(p))
        if WORK in ('worker.py','extra_worker.py','graphs.py','rank.py'):
            check(not p.is_relative_to(EV) and not p.is_relative_to(M) and not p.is_relative_to(REFROOT) and not p.is_relative_to(PB),'blind barrier')
sys.addaudithook(boundary)
def loc(k,s):return BL/'inputs'/k/str(s)
def g2(k):return BL/'G2'/k
def graph_dir(k,s):return loc(k,s)
def pred(k,s,a):return BL/'poses'/a/k/str(s)
def protein(k):return BL/'protein'/(k+'.pdb')
def rec(k):return BL/'recs'/k/'rec.pdbqt'
def ref(k):return REFROOT/k/'0/ref.sdf'
def manifest(root,name):
    p=root/name
    index={x.split()[1].removeprefix('./'):x.split()[0] for x in (root/'ARTIFACTS.sha256').read_text().splitlines()}
    fixed(p,index[name])
    return p
def isolate():
    """Kernel-enforced read allowlist inherited across fork/exec, including native RDKit and Vina."""
    import ctypes as ct
    lib=ct.CDLL(None,use_errno=True)
    call=lib.syscall
    mode=1<<2
    fd=call(444,ct.byref(ct.c_uint64(mode)),8,0)
    check(fd>=0,'Landlock ABI 1 required')
    class Rule(ct.Structure):
        _pack_=1
        _fields_=[('access',ct.c_uint64),('parent',ct.c_int)]
    allow=[Path(k) for k in ('/dev','/proc','/sys','/etc','/usr','/opt','/run','/lib','/lib64')]
    allow += [Path.home()/'anaconda3',Path.home()/'.local/lib',Path(os.environ['SIGMADESIGN_ROOT']),V5,R/'code',BL,TMP/'igso',TMP/'mpl',TMP/'cuda',TMP/'torch',TMP/'triton',TMP/'extensions',TMP/'numba',TMP/'torchinductor',Path(os.environ['SIGMADESIGN_LIBRARY'])]
    if WORK in ('worker.py','extra_worker.py'):
        allow += [Path(os.environ['OUT']),START,A/'core_static.npz',A/'VOCAB_AUDIT.json',GEOM/'bodies_bare_geom_union.pt',CD,LOCKS,V6/'sigmadesign6',
            Path(os.environ['S'])/'tmp/work/engine',Path(os.environ['S'])/'CONFIG.json',A/'BACKEND_LOCK.json']
        allow += [Path(x) for x in sys.path if x and Path(x).name=='code' and Path(x).is_relative_to(V6)]
        allow += [M25/'code',V6/'runs/v6_2a_bare_port_union/BARE_REFS.json']
    if WORK=='rank.py':allow += [SEAL]
    for path in allow:
        if not path.exists():continue
        h=os.open(path,os.O_PATH|os.O_CLOEXEC)
        rc=call(445,fd,1,ct.byref(Rule(mode,h)),0)
        os.close(h)
        check(rc==0,'landlock rule '+str(path))
    check(lib.prctl(38,1,0,0,0)==0 and call(446,fd,0)==0,'landlock restriction')
    os.close(fd)
    for path in (ref('5SAK_ZRY'),M/'SLOTS_CD100.csv',P/'G2/inputs/5SAK_ZRY/0/ref.sdf'):
        # direct libc probe bypasses the Python audit hook and must fail with EACCES
        desc=lib.open(os.fsencode(path),os.O_RDONLY)
        check(desc==-1 and ct.get_errno()==13,'kernel blind probe '+str(path))
