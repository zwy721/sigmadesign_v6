"""M2.5 immutable inputs, blind gates, path isolation and atomic journal."""
import csv,datetime,gzip,hashlib,itertools,json,os,re,shutil,sqlite3,sys,time,traceback
from pathlib import Path
from types import ModuleType

R,H,V6,V5,CACHE,CKPT,A,Z,TMP,S,O,I,P2=[Path(os.environ[k]) for k in
    ('R','H','V6','V5','CACHE_ROOT','SIGMADOCK_CHECKPOINT','A','Z','BIG','S','O','P1','P2')]
P3=Path(os.environ['P3'])
P4=Path(os.environ['P4'])
P5=Path(os.environ['P5'])
P4W=P4/'.work'
P5W=P5/'.work'
P3W=P3/'.work'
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
           GEOM/'geom_linker.sqlite',GEOM/'cd_deco_clean.sqlite'}
BASE=Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock'
JD=BASE/'net/Jd.pt'
SEED=642021 # P0/P2 CPU geometry audit stream
RUN=642031
PEP_SEEDS=[642031,742031,842031]
SM_SEEDS=[14317,28109,46703]
SHA='e96faa8f7d40b94584d65eec23cfaf49902949590874c5ad6eaefab41cafb805'
SIGMA_SHA='db15427ca349e6f1e5f894bff841112c7360384886aa472667d8011307cad382'
WEIGHT=W/'best_m25_unified.pt'
LOCK=R/'DECISION_LOCK.json'
MONITOR=R/'VAL_PEP_EDITOR.jsonl'
PHASE='sealed'
STEP=None
assert R==V6/'runs/m25_surgical_polish' and R.resolve()==R and W.resolve()==W==R/'.work'
M1_ROOT=V6/'runs/m1_crossmodal_sm_shortpep_gen'
assert os.environ.get('CUDA_VISIBLE_DEVICES','') in ('','5,6,7','5','6','7') and os.environ['OFF']==str(W/'blocked')
M2ROOT=V6/'runs/m2_crossmodal_ar_gen'
INITIAL=M2ROOT/'.work/Arm2_Balanced/joint_14000_0.pt'
HASH0='2ae62455bd88135a410740d7b9fad99d2866b943b54e5d5c7c31d49bd2a2e24b'
M2MF='de4e101413620d1d690e79903e75a918296d93e8a5024767f3361540b17a4e26'
class Stop(RuntimeError):pass
class Boundary(Stop):pass
def check(ok,msg):
    if not ok:
        if re.search(r'\bnan\b|\binf\b|nonfinite|not finite',str(msg),re.I):raise FloatingPointError(msg)
        raise Stop(msg)
def deny(msg):raise Boundary(msg)
def authorize(p,change,db=False):
    low=str(p).lower()+'/'
    if ('official' in low and p!=TRAIN_DB) or any(x in low for x in (
         '/data/test/','/prepared/test/','/test_manifest','/test_lock','/test_plans','/crossdocked_pocket10',
         '/split_by_name.pt','/v6_2e_','/v6_5_','/v6_6b_','/v7_2b_','/v7_final_','/v7_1a_','/blocked/')):
        deny('forbidden historical source')
    if change and (p.is_relative_to(V6.parent) or p.is_relative_to('/data2')):
        if not p.is_relative_to(R):
            deny('read-only source '+str(p))
    if db and p not in DATABASES:deny('database not allowlisted')
    if p.suffix.lower() in ('.pt','.pth','.ckpt','.safetensors','.pkl','.onnx'):
        if not (p.is_relative_to(W) or (p in (U1,INITIAL) and PHASE!='blind') or p in (BANK,JD,CACHE72/'pools.pt') or p.parent==P5W/'pep_cache_4_12' or
                p.is_relative_to(CACHE71/'igso_cache') or (p.parent==P5W/'blind' and PHASE=='blind' and LOCK.is_file()) or
                (PHASE=='audit' and p.parent in (P3W/'train',P3W/'val'))):
            deny('unapproved tensor source '+p.name)
    # Audit can derive identifiers and eligibility only. Training never loads a held-out graph.
    if PHASE=='blind' and not LOCK.is_file():deny('no decision')
    if PHASE!='blind':
        if p.is_relative_to(M2ROOT) and p not in (M2ROOT,INITIAL,M2ROOT/'ARTIFACTS.sha256',M2ROOT/'SPLIT_AUDIT.json',M2ROOT/'VAL_CURVES.jsonl',M2ROOT/'CONFIG.json') and not p.is_relative_to(M2ROOT/'code'):deny('M2 held out')
        if p.is_relative_to(M1_ROOT) and p not in [M1_ROOT,M1_ROOT/'SPLIT_AUDIT.json',M1_ROOT/'ARTIFACTS.sha256']:deny('M1 blind outcomes')
        for base in (P4,P5):
            if p.is_relative_to(base) and not (p.is_relative_to(base/'code') or
                p in (base,base/'.work',base/'ARTIFACTS.sha256',base/'SPLIT_AUDIT.json',base/'CONFIG.json',
                base/'.work/sets.json',base/'.work/graphs.json') or p.is_relative_to(P5W/'pep_cache_4_12')):
                deny('sealed peptide outcomes '+p.name)
        if (p.is_relative_to(P3) and not (p.is_relative_to(P3/'code') or p in
                (P3/'ARTIFACTS.sha256',P3/'SPLIT_AUDIT.json',P3/'CONFIG.json',P3W/'sets.json',P3W/'graphs.json')
                or PHASE=='audit' and p==P3W/'raw.json' or PHASE=='audit' and p.parent in (P3W/'train',P3W/'val') or p in (P3,P3W))):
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
def status(stage,**kw):
    rec=dict(stage=stage,pid=os.getpid(),time=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),**kw)
    write(W/f'state_{os.getpid()}.json',rec)
    print(json.dumps(rec,ensure_ascii=False,allow_nan=False),flush=True)
def db(p):return sqlite3.connect(p.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
def roster():
    check(read(TRAIN_DB.parent/'manifest.json')['official_split']=='train','non-train source')
    fixed(CACHE71/'sets.json','aff161d6a2e6d2eee593f8e0b038af7dc4c6668fd13418db3f151876a089698c')
    sets=read(CACHE71/'sets.json')
    if PHASE in ('audit','blind'):
        fixed(A/'test_dev.csv.gz','39baad7b487f5e08d6ffc8c97a3feee1b3e294f0cdecd9080e80c9d1ffec7a05')
        with gzip.open(A/'test_dev.csv.gz','rt') as f:sets['test_dev']=list(csv.DictReader(f))
    return sets
def archived(name):
    mf=P3/'ARTIFACTS.sha256'
    fixed(mf,P3HASH)
    expect=next(h for h,n in (z.split() for z in mf.read_text().splitlines()) if n==name)
    fixed(P3/name,expect)
    return P3/name

def guard(fn):
    if (R/'STOP.json').exists():raise SystemExit('STOP.json latched')
    try:fn()
    except Exception as e:
        trace=traceback.format_exc()
        hard=isinstance(e,(FloatingPointError,Boundary)) or re.search(
            r'\bnan\b|\binf\b|nonfinite|not finite|overflow.*float|out of range float|infinity',str(e),re.I)
        write(R/'STOP.json' if hard else W/f'failure_{time.time_ns()}.json',
              dict(phase=PHASE,step=STEP,error=type(e).__name__,trace=trace[-3500:]))
        raise
def small_audit():
    import zlib,pickle
    fixed(REF/'SPLIT_AUDIT.json','cfdcdde3b9de32c067aacd82264ce471abe7acc970dc6be377931d2798798cac')
    fixed(Z/'SPLIT_AUDIT.json','edebda99fb5ee1bf124607e003268a8ce9d86e4506938eb1876a0edddb17eff9')
    fixed(V6/'runs/v6_2b_geom_cache/SCAN_AUDIT.json','a100363a3553dd1d3e8bf87177e1a7433278c6221dc74b40893747269c87cf0b')
    fixed(GEOM/'cd_linker_bare.sqlite','39e14d50dde38dc4e5f0b88389ea5892556ddff095e54489d8de9af7cc0d77df')
    fixed(GEOM/'cd_deco_clean.sqlite','7b17a755da7f7e8715333a021eb96079891b03476454c31b808ceab1eead223a')
    fixed(GEOM/'geom_linker.sqlite','1997d7878ae25e67be603fcdfeec5e01d32df39937d7a9902c6fee2e29948adb')
    fixed(GEOM/'bodies_bare_geom_union.pt','86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05')
    fixed(CACHE72/'pools.pt','96e84afb9f7132dcdbf2950a48006bce7007d2ff2fd66bfbcfa453b2f47d07ed')
    fixed(A/'core_static.npz','a6772ac95667dfa4a4341c8d62b405d1b3cbe21d8a69d366493c748aee7ec499')
    a,b=[read(d/'SPLIT_AUDIT.json') for d in (REF,Z)]
    check(a['exclusion_digest']==b['exclusion_digest'] and all(not any(x.values()) for x in a['overlap'].values()),'inherited exclusions')
    sets=roster()
    with db(GEOM/'cd_deco_clean.sqlite') as deco:
        for row in sets['test_dev']:
            uid=deco.execute('SELECT uid FROM examples WHERE split=? AND id=?',(row['original'],row['id'])).fetchone()
            if uid: row['uid']=uid[0]
    fields=['pocket','parent','identity','inchi14','scaffold']
    keys={}
    for name,rows in sets.items():
        check(len(rows)==a['kept'][name] and digest(rows)==a['digests'][name],'invalid v7-1b roster '+name)
        keys[name]={k:{q[k] for q in rows} for k in fields}
    checks={i+'__'+j:{k:len(keys[i][k]&keys[j][k]) for k in fields} for i,j in itertools.combinations(keys,2)}
    check(all(not any(x.values()) for x in checks.values()) and len(keys['test_dev']['pocket'])==30,'CD leakage')
    # The original GEOM exclusion predates the v7 dev split. Filter candidates
    # by held-out connectivity and scaffold before admitting any GEOM row.
    forbidden={k:keys['val_select'][k]|keys['test_dev'][k] for k in ('scaffold','inchi14')}
    ids=[]
    with db(GEOM/'geom_linker.sqlite') as geom:
        for idx,sc,payload in geom.execute("SELECT id,scaffold,payload FROM examples WHERE split='train' ORDER BY id"):
            if hashlib.sha256(sc.encode()).hexdigest() in forbidden['scaffold']:
                continue
            row=pickle.loads(zlib.decompress(payload))
            if row['inchi14'] not in forbidden['inchi14']:
                ids.append(idx)
    check(len(ids)>0,'empty GEOM whitelist')
    write(TMP/'geom.json',ids)
    info=dict(kept=a['kept'],digests=a['digests'],overlap=checks,exclusion_digest=a['exclusion_digest'],
              geom_train=len(ids),geom_digest=digest(ids),geom_excluded=137260-len(ids),
              geom_source='v6-2b train only, further filtered against val_select and test_dev scaffold + InChIKey14',
              official_access=False)
    shutil.copytree(CACHE71/'igso_cache',TMP/'igso',dirs_exist_ok=True)
    return info
