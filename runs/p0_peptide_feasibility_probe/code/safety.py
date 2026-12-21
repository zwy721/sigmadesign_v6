"""Read-only inputs and explicit, single-directory outputs."""
import hashlib,json,os,sys,time
from pathlib import Path
R,H,W,K,A,S,CKPT=map(lambda k:Path(os.environ[k]).resolve(),['R','H','BIG','CACHE_ROOT','A','S','SIGMADOCK_CHECKPOINT'])
D=Path('/data2/zhouwanyao/peptide')
T=Path('/data2/zhouwanyao/data/peptide_cyclic/cpsea/CPSea_samples.tar.gz')
LOCKS=K/'.gpu_locks'
U1=H/'best_unified.pt'
BANK=K/'v6_2b_geom_cache/bodies_bare_geom_union.pt'
STATIC=A/'core_static.npz'
SEED=642021
HASHES={U1:'e96faa8f7d40b94584d65eec23cfaf49902949590874c5ad6eaefab41cafb805',
 CKPT:'db15427ca349e6f1e5f894bff841112c7360384886aa472667d8011307cad382',
 BANK:'86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05',
 STATIC:'a6772ac95667dfa4a4341c8d62b405d1b3cbe21d8a69d366493c748aee7ec499'}
def check(ok,msg):
    if not ok: raise ValueError(msg)
def guard(event,args):
    if event=='open':
        if not(args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)): return
        paths=args[:1]
    elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.truncate'): paths=args[:1]
    elif event=='os.rename': paths=args[:2]
    else: return
    for path in paths:
        if isinstance(path,int): continue
        p=Path(os.fsdecode(path)).resolve()
        if p.is_relative_to(R) or p==LOCKS or (p.parent==LOCKS and p.match('gpu_*.lock')): continue
        if p.is_relative_to('/data2') or p.is_relative_to(R.parents[2]):
            raise PermissionError('read-only source '+str(p))
sys.addaudithook(guard)
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def fixed(p,s):
    check(sha(p)==s,'SHA256 mismatch '+str(p))
def read(p): return json.loads((R/p).read_text())
def write(p,x):
    p=R/p
    tmp=p.with_name(p.name+'.part')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)
def status(k,**d):
    print(time.strftime('%F %T'),k,json.dumps(d,ensure_ascii=False),flush=True)
