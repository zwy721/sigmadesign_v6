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
 BANK:'86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05',
 STATIC:'a6772ac95667dfa4a4341c8d62b405d1b3cbe21d8a69d366493c748aee7ec499'}
O=Path(os.environ["O"]).resolve()
I=Path(os.environ["P1"]).resolve()
ARMS=("Bplus_NoInter","Bplus_Inter","C_Inter")
MODES=dict(zip(ARMS,("Bplus","Bplus","C")))
TRAIN=["A_B_pdb1uoq","A_B_pdb4bvg","A_E_pdb6wmq","3ask","3v7d","5gr9","CP01","CP02"]
SOURCES=("CONFIG.json","DATA_AUDIT.json","CLEAVAGE_AUDIT.json","OVERFIT_PROBE.json")
def check(ok,msg):
    if not ok: raise ValueError(msg)
def guard(event,args):
    if event=='open':
        if not isinstance(args[0],int) and os.fsdecode(args[0]).endswith((".ckpt",".safetensors")):raise PermissionError("only U1 initialization is permitted")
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
P0_DIGEST='c05e1bfc7174bf549b8516e4ff63916828a53891a2647723364408152dfd5076'
def verify():
    fixed(O/'ARTIFACTS.sha256',P0_DIGEST)
    docs={r.split()[1]:r.split()[0] for r in (O/'ARTIFACTS.sha256').read_text().splitlines()}
    for name in [*SOURCES,*[f'code/{k}.py' for k in ('samples','geometry','native','integrity','cleave')]]:
        fixed(O/name,docs[name])
    for key,h in HASHES.items(): fixed(key,h)
    check(read(O/'CONFIG.json')['train']==TRAIN,'P0 train list')
    return {f:docs[f] for f in SOURCES}

def verify_inputs():
    p0=verify()
    manifest=I/'ARTIFACTS.sha256'
    fixed(manifest,'881cce99f6bb7957740d7911710343bd7b1d7382648ad612b7a95458fa5e6caa')
    for line in manifest.read_text().splitlines():
        digest,file=line.split()
        fixed(I/file,digest)
    first=read(I/'CONFIG.json')
    check(first['train']==TRAIN and p0==first['p0_sha'] and first['seed']==SEED,'P1 roster')
    return dict(p0=p0,p1_manifest=sha(manifest),u1=sha(U1),p1_graph=first['graph_sha'])
