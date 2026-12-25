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
H=V6/'runs/u1_unified_smallmol'
CKPT=H/'best_unified.pt'
M2=V6/'runs/m2_crossmodal_ar_gen'
STAGE=M2/'.work/stage1_shared.pt'
assert R == V6/'runs/m2_smonly_ctrl' and TMP == R/'.work' and R.resolve()==R
class Stop(RuntimeError):
    """Terminal scientific failure, never retried."""
def check(ok, msg):
    if not ok:
        raise Stop(msg)
def boundary(event, args):
    if event not in {'open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename',
                     'os.rmdir','os.chmod','os.truncate','sqlite3.connect'}:
        return
    for name in args[:2 if event=='os.rename' else 1]:
        if not isinstance(name,(str,bytes,Path)):
            continue
        p=os.path.abspath(os.fsdecode(name).removeprefix('file:').split('?')[0])
        low=p.lower()
        bad=('/peptide','/lnr/', '/protfrag/', '/pepbench/', '/cpsea/', '/runs/p0_', '/runs/p1_', '/runs/p2_', '/runs/p3_', '/runs/p4_', '/runs/p5_', '/data/test/','/prepared/test/','/test_manifest.csv','/test_lock.json','/test_plans.json',
             '/crossdocked_pocket10','/split_by_name.pt','/v6_2e_','/v6_5_','/v6_6b_','/v7_2b_','/v7_final_',
             '/v7_1a_','/blocked','/latest.pt','/checkpoint.pt','/resume.pt')
        if any(k in low+'/' for k in bad) or ('official' in low and p!=str(TRAIN_DB)):
            raise Stop('forbidden input blocked before access')
        if os.environ.get('U1_INFERENCE') and low.endswith(('.pt','.pth','.ckpt')):
            local={str(TMP)+'/',str(Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock/net/Jd.pt'),
                   str(GEOM/'bodies_bare_geom_union.pt'),str(R/os.environ['U1_MODEL'])}
            check(p.startswith(str(TMP)+'/') or p in local,'unexpected weights during single-file inference')
        if low.endswith(('.pt','.pth','.ckpt')) and not p.startswith(str(R)+'/'):
            if p==str(V6/'runs/m25_surgical_polish/.work/best_m25_unified.pt') and (R/'DECISION_LOCK.json').exists() and os.environ.get('PROJECT_M25')=='1' and event=='open' and not args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):continue
            if p not in {str(Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock/net/Jd.pt'),str(CKPT),str(STAGE),str(CACHE72/'pools.pt'),str(GEOM/'bodies_bare_geom_union.pt')} and not p.startswith(str(CACHE71/'igso_cache')+'/'):
                raise Stop('external tensor archive blocked: '+Path(p).name)
            if p==str(CKPT) and os.environ.get('U1_INFERENCE'):
                raise Stop('EMA source disabled during single-file inference')
        if event=='sqlite3.connect':
            check(p in {str(TRAIN_DB),str(V6/'runs/v6_1_decoration/additional_pockets.sqlite'),
                        *[str(GEOM/(s+'.sqlite')) for s in ('cd_linker_bare','cd_deco_clean','geom_linker')]}
                  and 'mode=ro&immutable=1' in str(name),'database outside immutable allowlist')
        change=event not in ('open','os.listdir','os.scandir','sqlite3.connect') or (
            event=='open' and isinstance(args[2],int) and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if change and p.startswith((str(V6.parent)+'/',str(CACHE)+'/')):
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
    tmp=dest.with_suffix(dest.suffix+'.part')
    tmp.write_text(obj if isinstance(obj,str) else json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(dest)
def status(stage, **kw):
    rec=dict(stage=stage,pid=os.getpid(),time=datetime.datetime.now().astimezone().isoformat(),**kw)
    write('STATE.json',rec)
    print(json.dumps(rec,ensure_ascii=False),flush=True)
def fixed(p,h):
    check(sha(p)==h,'checksum mismatch '+p.name)
def db(p):
    return sqlite3.connect(p.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
def roster():
    check(read(TRAIN_DB.parent/'manifest.json')['official_split']=='train','non-train source')
    fixed(CACHE71/'sets.json','aff161d6a2e6d2eee593f8e0b038af7dc4c6668fd13418db3f151876a089698c')
    fixed(A/'test_dev.csv.gz','39baad7b487f5e08d6ffc8c97a3feee1b3e294f0cdecd9080e80c9d1ffec7a05')
    sets=read(CACHE71/'sets.json')
    with gzip.open(A/'test_dev.csv.gz','rt') as f:
        sets['test_dev']=list(csv.DictReader(f))
    return sets

def audit():
    import zlib,pickle
    fixed(REF/'SPLIT_AUDIT.json','cfdcdde3b9de32c067aacd82264ce471abe7acc970dc6be377931d2798798cac')
    fixed(Z/'SPLIT_AUDIT.json','edebda99fb5ee1bf124607e003268a8ce9d86e4506938eb1876a0edddb17eff9')
    fixed(V6/'runs/v6_2b_geom_cache/SCAN_AUDIT.json','a100363a3553dd1d3e8bf87177e1a7433278c6221dc74b40893747269c87cf0b')
    fixed(CKPT,'e96faa8f7d40b94584d65eec23cfaf49902949590874c5ad6eaefab41cafb805')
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
    write('SPLIT_AUDIT.json',info)
    shutil.copytree(CACHE71/'igso_cache',TMP/'igso',dirs_exist_ok=True)
    return info
