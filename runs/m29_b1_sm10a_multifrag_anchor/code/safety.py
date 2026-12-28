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
assert R == V6/'runs/m29_b1_sm10a_multifrag_anchor' and TMP == R/'.work' and R.resolve()==R
H=V6/'runs/u1_unified_smallmol'
M25=V6/'runs/m25_surgical_polish'
M27=V6/'runs/m27_pb428_diag_5min'
S=V6/'runs/v6_6a_prot_soft_repulsion'
WEIGHT=M25/'.work/best_m25_unified.pt'
W_SHA='d0d4b74c18d4e72a443ed847b9a1d2f4555c6ba5633a8f8c26b1f1aa64f01d03'
DEV_SEEDS=[14317,28109,46703]
class Stop(RuntimeError):
    """Terminal scientific failure, never retried."""
def check(ok, msg):
    if not ok:
        raise Stop(msg)
CD_ALLOW=set()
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
        if event=="open" and p in CD_ALLOW and not args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT): continue
        if any(k in low+'/' for k in bad) or ('official' in low and p!=str(TRAIN_DB)):
            raise Stop('forbidden input blocked before access')
        if low.endswith(('.pt','.pth','.ckpt')) and not p.startswith(str(TMP)+'/'):
            f=Path(p)
            allow={Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock/net/Jd.pt',
                CKPT,WEIGHT,H/'best_unified.pt',GEOM/'bodies_bare_geom_union.pt',CACHE72/'pools.pt'}
            check(f in allow or f.is_relative_to(V6/'tmp/igso_cache') or
                (f.name=='graph.pt' and any(f.is_relative_to(h) for h in [
                  M27/'.work/G1/inputs',M27/'.work/G2/inputs',V6/'runs/m26_pb428_docking_bench/.work/inputs'])),
                  'unapproved tensor '+p)
        if event=='sqlite3.connect':
            check(p in {str(TRAIN_DB),str(V6/'runs/v6_1_decoration/additional_pockets.sqlite'),
                        *[str(GEOM/(s+'.sqlite')) for s in ('cd_linker_bare','cd_deco_clean','geom_linker')]}
                  and 'mode=ro&immutable=1' in str(name),'database outside immutable allowlist')
        change=event not in ('open','os.listdir','os.scandir','sqlite3.connect') or (
            event=='open' and isinstance(args[2],int) and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if change and p.startswith((str(V6.parent)+'/', '/data2/')):
            check(p.startswith((str(R)+'/',str(LOCKS)+'/gpu_')) or p==str(LOCKS),'protected write '+p)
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
def original_roster():
    check(read(TRAIN_DB.parent/'manifest.json')['official_split']=='train','non-train source')
    fixed(CACHE71/'sets.json','aff161d6a2e6d2eee593f8e0b038af7dc4c6668fd13418db3f151876a089698c')
    fixed(A/'test_dev.csv.gz','39baad7b487f5e08d6ffc8c97a3feee1b3e294f0cdecd9080e80c9d1ffec7a05')
    sets=read(CACHE71/'sets.json')
    with gzip.open(A/'test_dev.csv.gz','rt') as f:
        sets['test_dev']=list(csv.DictReader(f))
    return sets


def boundary_tests():
    for p in [TMP/'official100_canary',TMP/'data/test/x',TMP/'test_manifest.csv',TMP/'split_by_name.pt',TMP/'crossdocked_pocket10/check',TMP/'v7_1a_fake/x']:
        try:sys.audit('open',str(p),'r',os.O_RDONLY)
        except Stop:continue
        raise Stop('canary accepted')
    return 6

def pin(p,o):
    if (R/p).exists():check(read(p)==o,'pin mismatch '+str(p))
    else:write(p,o)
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
boundary_tests()

U1=H/'best_unified.pt'
M28=V6/'runs/m28_stage1_zero_train_probes'
DATA=Path('/data2/zhouwanyao')
RAW=DATA/'geom_crossdocked_20261022'
PB=RAW/'raw/posebusters_8278563/posebusters_benchmark_set'
LIB=Path(os.environ['SIGMADESIGN_LIBRARY'])
SPLIT='d27c88d139b42a5c7d193b71b915fe7cb4a2aaece216a85e6a1d803568cce37f'
def roster():
    audit=read('SPLIT_AUDIT.json')
    check(audit['passed'] is True,'split failed')
    fixed(TMP/'rows.json',audit['rows_sha'])
    v=read(TMP/'rows.json')
    return {k:v[k] for k in ('train','val_select','test_dev')}
