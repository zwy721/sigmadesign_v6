"""P5 immutable inputs, blind gates, path isolation and atomic journal."""
import csv,datetime,gzip,hashlib,itertools,json,os,re,shutil,sqlite3,sys,time,traceback
from pathlib import Path
from types import ModuleType

R,H,V6,V5,CACHE,CKPT,A,Z,TMP,S,O,I,P2=[Path(os.environ[k]) for k in
    ('R','H','V6','V5','CACHE_ROOT','SIGMADOCK_CHECKPOINT','A','Z','BIG','S','O','P1','P2')]
P3=Path(os.environ['P3'])
P3W=P3/'.work'
P4=Path(os.environ['P4'])
P4HASH='386e98cf85c0778502531845ab142ddf8a59767c637f133c3cca2bafbdc306aa'
P4MODEL=P4/'.work/best_p4_shortpep.pt'
ARMS=['A_PureNative','B_GlobalSeqAttn','C_GlobalSeq_Pocket6A']
SEED5=642051
GPUS=[5,6,7]
STEPS=list(range(0,16001,2000))
P3MODEL=P3W/'best_p3_crossmodal.pt'
P3HASH='9ea1c2a809bf1cbb370ff0bc6587b107660733f9777564aaa0176df28f67a059'
K=CACHE
W=TMP
U1=H/'best_unified.pt'
BANK=K/'v6_2b_geom_cache/bodies_bare_geom_union.pt'
STATIC=A/'core_static.npz'
D=Path('/data2/zhouwanyao/peptide')
T=Path('/data2/zhouwanyao/data/peptide_cyclic/cpsea/CPSea_samples.tar.gz')
REF=V6/'runs/v7_1b_deco_v2_probe'
CACHE71=CACHE/REF.name
CACHE72=CACHE/Z.name
GEOM=CACHE/'v6_2b_geom_cache'
LOCKS=CACHE/'.gpu_locks'
TRAIN_DB=V5/'experiments/2026-12/11/crossdocked2020_30000/runs/data/train/official.sqlite'
DATABASES={TRAIN_DB,V6/'runs/v6_1_decoration/additional_pockets.sqlite',GEOM/'cd_linker_bare.sqlite',
           GEOM/'cd_deco_clean.sqlite'}
BASE=Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock'
JD=BASE/'net/Jd.pt'
SEED=642021 # P0/P2 CPU geometry audit stream
RUN=642031
PEP_SEEDS=[642031,742031,842031]
SM_SEEDS=[14317,28109,46703]
SHA='e96faa8f7d40b94584d65eec23cfaf49902949590874c5ad6eaefab41cafb805'
SIGMA_SHA='db15427ca349e6f1e5f894bff841112c7360384886aa472667d8011307cad382'
WEIGHT=W/'unused.pt'
LOCK=R/'DECISION_LOCK.json'
MONITOR=R/'VAL_CURVES.jsonl'
PHASE='sealed'
STEP=None
assert R==V6/'runs/p5_peptide_only_3gpu_showdown' and R.resolve()==R and W.resolve()==W==R/'.work'
assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ['OFF']==str(W/'blocked')
class Stop(RuntimeError):pass
class Boundary(Stop):pass
def check(ok,msg):
    if not ok:
        if re.search(r'\bnan\b|\binf\b|nonfinite|not finite',str(msg),re.I):raise FloatingPointError(msg)
        raise Stop(msg)
def deny(msg):raise Boundary(msg)
def authorize(p,change,db=False):
    low=str(p).lower()+'/'
    if ('official' in low) or any(x in low for x in (
         '/data/test/','/prepared/test/','/test_manifest','/test_lock','/test_plans','/crossdocked_pocket10',
         '/split_by_name.pt','/v6_2e_','/v6_5_','/v6_6b_','/v7_2b_','/v7_final_','/v7_1a_','/blocked/')):
        deny('forbidden historical source')
    if change and (p.is_relative_to(V6.parent) or p.is_relative_to('/data2')):
        if not (p.is_relative_to(R) or p==LOCKS or (p.parent==LOCKS and re.fullmatch('gpu_[0-9]+[.]lock',p.name))):
            deny('read-only source '+str(p))
    if db:deny('database not allowlisted')
    if p.suffix.lower() in ('.pt','.pth','.ckpt','.safetensors','.pkl','.onnx'):
        if not (p.is_relative_to(W) or p in (U1,BANK,JD,CACHE72/'pools.pt') or
                p.is_relative_to(CACHE71/'igso_cache') or (p in (P4MODEL,P3MODEL) and PHASE=='blind' and LOCK.is_file()) or
                (PHASE=='audit' and p.parent in (P3W/'train',P3W/'val'))):
            deny('unapproved tensor source '+p.name)
    # Audit can derive identifiers and eligibility only. Training never loads a held-out graph.
    if PHASE!='blind':
        if p.is_relative_to(P4) and not (p in (P4,P4/'SPLIT_AUDIT.json',P4/'ARTIFACTS.sha256') or p.is_relative_to(P4/'code')):
            deny('sealed P4 results')
        if (p.is_relative_to(P3) and not (p.is_relative_to(P3/'code') or p in
                (P3/'ARTIFACTS.sha256',P3/'SPLIT_AUDIT.json',P3/'CONFIG.json',P3W/'sets.json',P3W/'graphs.json')
                or PHASE=='audit' and p.parent in (P3W/'train',P3W/'val') or p in (P3,P3W))):
            deny('sealed P3 results')
        if p in (H/'DOCKING_ROWS.jsonl',H/'DOCKING_BENCH.json',H/'TASKS.jsonl',H/'METRICS.jsonl'):
            deny('sealed outcome')
        if PHASE!='audit' and (p.is_relative_to(W/'blind') or (p==T or p.is_relative_to(D)) or
                                p.is_relative_to(W/'cpsea_samples') or p==A/'test_dev.csv.gz'):
            deny('blind inputs disabled')
def boundary(event,args):
    if event not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename','os.rmdir',
                     'os.chmod','os.truncate','os.link','os.symlink','sqlite3.connect'):return
    change=event not in ('open','os.listdir','os.scandir','sqlite3.connect') or (event=='open'
        and isinstance(args[2],int) and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    for name in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
        if not isinstance(name,(str,bytes,Path)):continue
        if event=='sqlite3.connect' and 'mode=ro&immutable=1' not in str(name):deny('mutable database')
        p=Path(os.path.abspath(os.fsdecode(name).removeprefix('file:').split('?')[0]))
        authorize(p,change,event=='sqlite3.connect')
        if p.is_relative_to(V6.parent) or p.is_relative_to('/data2'):
            q=p.resolve()
            if q!=p:authorize(q,change,event=='sqlite3.connect')
sys.addaudithook(boundary)
prep=ModuleType('sigmadesign6.prepare')
def blocked(*a,**kw):deny('external dataset loader')
prep.ro=blocked
prep.ORIGINAL=W/'blocked'
sys.modules[prep.__name__]=prep
def test_boundary():
    # Simulated events: no open/stat on a protected source.
    tests=[W/'official100_canary',W/'blocked/test.pdb',H/'canary',H/'old-head.pt']
    if PHASE!='blind':tests.append(CKPT)
    if PHASE=='train':tests.extend([W/'blind/canary',P3/'EVAL_P3.json',P3MODEL])
    for i,p in enumerate(tests):
        try:sys.audit('open',str(p),'w' if i==2 else 'r',os.O_WRONLY if i==2 else os.O_RDONLY)
        except Boundary:continue
        deny('incomplete audit hook')
    return len(tests)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):
    return hashlib.sha256(json.dumps([x],separators=(',',':'),sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def read(p):return json.loads((R/p).read_bytes())
def fixed(p,h):check(sha(p)==h,'checksum mismatch '+str(p))
def write(p,obj):
    dest=R/p
    tmp=dest.with_name(dest.name+f'.{os.getpid()}.part')
    tmp.write_text(obj if isinstance(obj,str) else json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(dest)
def pin(p,obj):
    if (R/p).exists():check(read(p)==obj,'immutable configuration '+str(p))
    else:write(p,obj)
ARM=os.environ.get('P5_ARM')
def work(arm=None):
    name=arm or ARM
    return W/('arm'+str(1+ARMS.index(name))) if name else W
def status(stage,**kw):
    rec=dict(stage=stage,pid=os.getpid(),time=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),**kw)
    write(work()/'state.json',rec)
    print(json.dumps(rec,ensure_ascii=False,allow_nan=False),flush=True)
def archived(name):
    mf=P3/'ARTIFACTS.sha256'
    fixed(mf,P3HASH)
    expect=next(h for h,n in (z.split() for z in mf.read_text().splitlines()) if n==name)
    fixed(P3/name,expect)
    return P3/name

def archive4(name):
    mf=P4/'ARTIFACTS.sha256'
    fixed(mf,P4HASH)
    expect=next(h for h,n in (z.split() for z in mf.read_text().splitlines()) if n==name)
    fixed(P4/name,expect)
    return P4/name

def guard(fn):
    if (R/'STOP.json').exists():raise SystemExit('STOP.json latched')
    try:fn()
    except Exception as e:
        trace=traceback.format_exc()
        hard=isinstance(e,(FloatingPointError,Stop)) or re.search(
            r'\bnan\b|\binf\b|nonfinite|not finite|overflow.*float|out of range float|infinity',str(e),re.I)
        write(R/'STOP.json' if hard else W/f'failure_{time.time_ns()}.json',
              dict(phase=PHASE,step=STEP,error=type(e).__name__,trace=trace[-3500:]))
        raise

# Satisfy U1 import contracts without opening a small-molecule dataset.
db=roster=blocked
