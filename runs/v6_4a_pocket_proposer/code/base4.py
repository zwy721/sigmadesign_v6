"""Runtime, immutable assets and hard stops. No GPU imports."""
from pathlib import Path
import os,json,datetime,sys,hashlib,traceback,subprocess,shutil
R,D,V,F,BIG,CACHE,CKPT=map(lambda k:Path(os.environ[k]),('R','V6','V5','FINAL','BIG','CACHE_ROOT','SIGMADOCK_CHECKPOINT'))
B=CACHE/'v6_2b_geom_cache'
PRE=D/'runs/v6_2a_bare_port_union'
LINK=D/'runs/v6_2d_linker_c1b'
ARM=D/'runs/v6_2d_deco_ft'
PK=D/'runs/v6_2e_official_pk'
OFF=V/'experiments/2026-12/16/c0_unseen_official_promotion/run_160847'
C0=V/'experiments/2026-12/13/shared_connector_joint/runs/step_000000/checkpoint.pt'
PINS={B/'bodies_bare_geom_union.pt':'86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05',
 B/'cd_linker_bare.sqlite':'39e14d50dde38dc4e5f0b88389ea5892556ddff095e54489d8de9af7cc0d77df',
 B/'geom_linker.sqlite':'1997d7878ae25e67be603fcdfeec5e01d32df39937d7a9902c6fee2e29948adb',
 CKPT:'db15427ca349e6f1e5f894bff841112c7360384886aa472667d8011307cad382',
 LINK/'best_linker_c1b.pt':'a76ee789530e4f3cfa327572efb805fba3bbf8cbbad9972be0332d51a20c5d9a',
 C0:'1d41845891fe6456185a12d528e6c171a49586b2f9addf03dc6643a1a2dbf8dd',
 ARM/'best_armA_cd_scratch.pt':'3b7ad8db00970ab4381d51c733001050f9649731416090a138c11aa7f2b6a837'}
class Blocked(RuntimeError):pass
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(*parts):
    return hashlib.sha256(json.dumps(parts,separators=(',',':'),ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()
def seed(*parts):return int(digest(*parts)[:15],16)
def pathkey(p):
    for tag,base in [('V6',D),('V5',V),('CACHE_ROOT',CACHE),('SIGMADESIGN_ROOT',Path(os.environ['SIGMADESIGN_ROOT']))]:
        if base in p.parents:return '$'+tag+'/'+str(p.relative_to(base))
    if p==CKPT:return '$SIGMADOCK_CHECKPOINT'
    return str(p)
def read(p):return json.loads((R/p).read_text())
def write(p,val):
    p=R/p
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(val if isinstance(val,str) else json.dumps(val,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n')
    tmp.replace(p)
def state(stage,note,status='RUNNING',**detail):
    x=dict(status=status,stage=stage,time=now(),message=note,**detail)
    write('STATE.json',x)
    print(x,flush=True)
    with (R/'LIVE_PROGRESS.md').open('a') as f:f.write(f"- {x['time']}　{status}　{stage}　{note}\n")
def execute(stage,fn):
    if (R/'STATE.json').exists() and read('STATE.json')['status']!='RUNNING':
        raise SystemExit('Stopped or sealed. Check STATE.json')
    try:
        fn()
    except BaseException as ex:
        status='BLOCKED' if isinstance(ex,(Blocked,FileNotFoundError)) else 'FAILED_INTEGRITY'
        err=dict(status=status,stage=stage,time=now(),kind=type(ex).__name__,detail=str(ex),trace=traceback.format_exc(),
                 previous=read('STATE.json') if (R/'STATE.json').exists() else None)
        write('ERROR.json',err)
        state(stage,str(ex) or type(ex).__name__,status)
        raise
def assets():
    out={}
    for p,h in PINS.items():
        v=sha(p);out[pathkey(p)]=dict(bytes=p.stat().st_size,actual=v,expected=h,match=v==h)
        if v!=h:
            write('HASH_MISMATCH.json',out)
            raise AssertionError('SHA256 mismatch '+pathkey(p))
    return out
def init():
    state('0','核验硬件记录及 7 项主资产')
    write('START.json',dict(remote='zwy721/sigmadesign_v6',main='4aea3ee6fdf265de0b2bcc4307eb4011cd5fb2bc',
        worktree='local source directory without usable .git. git status -sb returned 128. No checkout or reset.',
        existing_run=False,existing_cache=False,root_before=sorted(x.name for x in D.iterdir()),
        runs_before=sorted(x.name for x in (D/'runs').iterdir() if x!=R),time=now()))
    d=read('DEVICE.json');e=read(ARM/'DEVICE.json')
    assert all(d[k]==e[k] for k in ['index','uuid','name','bus']) and d['index']==3
    if d['used_MiB']>=1024 or d['util_percent']>=10:raise Blocked('GPU 3 busy')
    if BIG.exists() or BIG.is_symlink():raise Blocked('cache path is occupied')
    checks=assets()
    write('INPUT_LOCK.json',checks)
    state('0','七项资产 SHA256 及物理卡历史记录核验通过。尚未执行 CUDA 作业')
if __name__=='__main__':execute('0',init)
