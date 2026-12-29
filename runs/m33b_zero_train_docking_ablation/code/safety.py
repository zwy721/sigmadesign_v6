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
assert R == V6/'runs/m33b_zero_train_docking_ablation' and TMP == R/'.work' and R.resolve()==R
H=V6/'runs/u1_unified_smallmol'
M25=V6/'runs/m25_surgical_polish'
WEIGHT=START
W_SHA='54f41cb0440a887d4b448662bbdba89d1f27c1d7a09d0206e21d6132522ea54e'
class Stop(RuntimeError):
    """Terminal scientific failure, never retried."""
def check(ok, msg):
    if not ok:
        raise Stop(msg)
M26=V6/'runs/m26_pb428_docking_bench'
M27=V6/'runs/m27_pb428_diag_5min'
M28=V6/'runs/m28_stage1_zero_train_probes'
PB=Path('/data2/zhouwanyao/geom_crossdocked_20261022/raw/posebusters_8278563/posebusters_benchmark_set')
BIN=Path.home()/'anaconda3/envs/vina_work/bin'
PROTOCOL=M28/'task1a/PROTOCOL.json'
PH='66d9187f010f19245ebcf51440ee018f8fa44546fb55cdbde5aca08cf8d990f9'
check(hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()==PH,'panel lock')
PLAN=json.loads(PROTOCOL.read_bytes())
IDS=PLAN['ids']
check(len(set(IDS))==len(IDS)==30,'30 IDs')
def protein(k):
    check(k in IDS,'PB ID')
    return PB/k/(k+'_protein.pdb')
def loc(k,s):
    check(k in IDS and s in range(40),'slot')
    return M29/'.work/G2/inputs'/k/str(s) if s<20 else TMP/'inputs'/k/str(s)
def pred(k,s,arm):
    check(k in IDS and s in range(40) and arm in ('base','repel','orig'),'key')
    if arm=='orig':return M27/'.work/G1/40/SigmaDock_orig'/k/str(s)
    if arm=='base' and s<20:return M29/'.work/G2/40/B1'/k/str(s)
    return TMP/'poses'/arm/k/str(s)
def graph_dir(k,s):
    check(k in IDS and s in range(40),'graph')
    return ((M27/'.work/G1' if s else M26/'.work')/'inputs'/k/str(s)) if s<20 else loc(k,s)
def g2(k):return M27/'.work/G2/inputs'/k/'0'
def rec(k):return M29/'.work/pdbqt'/k/'receptor.pdbqt'
STAGE=Path(sys.argv[0]).name
ALLOW={START,PROTOCOL}
if STAGE in ('audit.py','finish.py'):
    ALLOW.update([M29/'PB30_B1.csv',M28/'task1a/PB308_M25_10A_PAIRED.csv'])
for k in IDS:
    ALLOW.update([protein(k),rec(k),M27/'.work/pdbqt'/k/'receptor.pdbqt',M28/'.work/pdbqt'/k/'receptor.pdbqt'])
    if STAGE in ('initial.py','redock.py'):ALLOW.add(loc(k,0)/'ref.sdf')
    for s in range(20):
        for d in [graph_dir(k,s),g2(k),M28/'.work/G2/inputs'/k/str(s),loc(k,s)]:
            ALLOW.update(d/f for f in ['lig.bin','meta.json'])
        ALLOW.update([g2(k)/'graph.pt',graph_dir(k,s)/'graph.pt',
            M28/'.work/G2/40/M2.5_M2.6_Unified'/k/str(s)/'pred.json'])
        for arm in (['base','orig'] if STAGE in ('redock.py','finish.py') else ['base']):
            ALLOW.update(pred(k,s,arm)/f for f in ['pred.sdf','pred.json'])
        if STAGE in ('audit.py','finish.py'):
            ALLOW.add(M29/'.work/pdbqt'/k/('B1'+str(s)+'.json'))
PERMITTED={str(p) for p in ALLOW}
def boundary(event, args,resolved=False):
    if event not in {'open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename',
                     'os.rmdir','os.chmod','os.truncate','sqlite3.connect'}:
        return
    for name in args[:2 if event=='os.rename' else 1]:
        if not isinstance(name,(str,bytes,Path)):
            continue
        p=os.path.abspath(os.fsdecode(name).removeprefix('file:').split('?')[0])
        if not resolved and p.startswith(('/data2/',str(V6.parent)+'/')):
            dst=str(Path(p).resolve())
            if dst!=p:boundary(event,(dst,*args[1:]),True)
        low=p.lower()
        bad=('/published_test','/test_original_protected','/crossdocked_published_split','/data/test/','/prepared/test/','/test_manifest.csv','/test_lock.json','/test_plans.json',
             '/crossdocked_pocket10','/split_by_name.pt','/v6_2e_','/v6_5_','/v6_6b_','/v7_2b_','/v7_final_',
             '/v7_1a_','/m25_official','/u1_official','/c0_unseen_','/blocked','/latest.pt','/checkpoint.pt','/resume.pt')
        bad+=('/m32_', '/pb308','/pb428','/posebusters_benchmark_set','/m26_', '/m27_',
              '/m28_stage1_zero_train_probes/', '/m29_b1_sm10a_multifrag_anchor/.work/', '/ref.sdf','/pb30_b1.csv','/redock.json')
        if p not in PERMITTED and (any(k in low+'/' for k in bad) or 'official' in low):
            raise Stop('out of scope: '+p)
        if low.endswith(('.pt','.pth','.ckpt')) and not p.startswith(str(TMP)+'/'):
            f=Path(p)
            check(p in PERMITTED or f==Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock/net/Jd.pt'
                  or f.is_relative_to(V6/'tmp/igso_cache'),'other tensor '+p)
        if event=='sqlite3.connect':raise Stop('no database access')
        if p.startswith(str(TMP/'eval')+'/'):check(STAGE in ('redock.py','finish.py'),'no evaluation in blind phase')
        change=event not in ('open','os.listdir','os.scandir','sqlite3.connect') or (
            event=='open' and isinstance(args[2],int) and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if change and p.startswith((str(V6.parent)+'/', '/data2/')):
            check(p.startswith(str(R)+'/') or (Path(p).parent==LOCKS and Path(p).match('gpu_*.lock')),'protected write '+p)
sys.addaudithook(boundary)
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
    return hashlib.sha256(json.dumps([x],separators=(',',':'),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def read(p):
    return json.loads((R/p).read_bytes())
def write(p,obj):
    dest=R/p
    dest.parent.mkdir(parents=True,exist_ok=True) if not dest.parent.exists() else None
    tmp=dest.with_suffix(dest.suffix+f'.{os.getpid()}.part')
    tmp.write_text(obj if isinstance(obj,str) else json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(dest)
def status(stage, **kw):
    rec=dict(stage=stage,pid=os.getpid(),time=datetime.datetime.now().astimezone().isoformat(),**kw)
    write(TMP/f'state_{os.getpid()}.json',rec)
    print(json.dumps(rec,ensure_ascii=False),flush=True)
def fixed(p,h):
    check(sha(p)==h,'checksum mismatch '+p.name)
def db(p):
    return sqlite3.connect(p.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
def boundary_tests():
    # Synthetic open audit events only. No stat/open of a real canary path.
    blocked=0
    for name in ['official100_canary','data/test/x','split_by_name.pt','m32_fake','posebusters_benchmark_set/FAKE/xyz','ref.sdf']:
        try:sys.audit('open',str(TMP/name),'r',os.O_RDONLY)
        except Stop:blocked+=1
    check(blocked==6,'canary accepted')
    return blocked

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
