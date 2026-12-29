"""Blind evaluation boundary. Install before importing chemistry, Torch or the U1 code."""
import datetime,hashlib,json,os,sys,time,traceback,re,fcntl
from pathlib import Path
from types import ModuleType
R,H,V6,V5,CACHE,CKPT,A,Z,TMP,S=[Path(os.environ[k]) for k in
 ('R','H','V6','V5','CACHE_ROOT','SIGMADOCK_CHECKPOINT','A','Z','BIG','S')]
L,Q,J,F=[V6/'runs'/k for k in ('v6_5_official100_denovo','v6_6b_official100_prot_repulsion',
                            'v7_2b_official100_frag_editor','v7_final_official100_seal')]
PANEL=os.environ.get('PANEL','')
WORKER=os.environ.get('M25_WORKER','')
assert not WORKER or (PANEL in ('B','C') and re.fullmatch(PANEL+r'[012]_[0-2]',WORKER))
EXT=CACHE/L.name
LOCKS=CACHE/'.gpu_locks'
GEOM=CACHE/'v6_2b_geom_cache'
CACHE71=CACHE/'v7_1b_deco_v2_probe'
CACHE72=CACHE/Z.name
TRAIN_DB=TMP/'no_reference'
SOURCE=V6/'runs/u1_official100_seal'
M25=V6/'runs/m25_surgical_polish'
M29=V6/'runs/m29_b1_sm10a_multifrag_anchor'
PRIOR=V6/'runs/m25_official100_seal'
PB_ROOT=V6/'runs/m26_pb428_docking_bench'
M27=V6/'runs/m27_pb428_diag_5min'
M28=V6/'runs/m28_stage1_zero_train_probes'
MODEL=M29/'.work/ema_5000.pt'
MODEL_SHA='54f41cb0440a887d4b448662bbdba89d1f27c1d7a09d0206e21d6132522ea54e'
JD=Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock/net/Jd.pt'
BANK=GEOM/'bodies_bare_geom_union.pt'
IG='eps_1000_omega_2000_min_sigma_0_1_max_sigma_1_5_schedule_logarithmic'
IGSO={'cdf_vals.pt':'9401ba48578cb9e9e42c1a123658d605c0988558a2de2acc455e94706e6c5730',
      'pdf_vals.pt':'b0374d13a27810148f8074aac5a23f85ed98c5830be78eea00175f358c6a6dca',
      'score_norms.pt':'ae6509b2d8e221eb6021572a206c3fbdc1b07fc765940bc8978ea447c3ed5dfe'}
STATIC={JD,BANK,*[base/IG/k for base in (CACHE71/'igso_cache',TMP/'igso') for k in IGSO]}
ROOTS={H:'759b4e92e84008ee84389834999b168ac6f31ae7cc5bbded6d871ea06a3bab3d',
 L:'4275d74a1794051e609c806c4630e114a7db1ac072be5997198488412dbfda76',
 Q:'c65ca4a4c0e279fe8993f858b46f82c904d9f4aa10399130f5d9ea83590786c1',
 J:'ad43f4531e75f2a8093053c882f4808354ca9c7f5e7a16353ee7cb0a72cb8b78',
 F:'8e23628d0a858bcc98c62ba54aaddc7ff53fd6cc9adc224796f35d9be39dae91'}
ROOTS.update({M25:'be64ea008f5ff542b41916dfd4531c6e53030e692e673ac3df2e722f5e46e936',
              SOURCE:'5d43a5e0367af1c53a5377c3bcabf3bb09bc404c4ac8fcacb3c5117a1ef1333d'})
ROOTS[M29]='7ca90c9d0c0a15671dbb4f33a51af29691c1e497822ee38a60b73fa101888ae4'
ROOTS[PRIOR]='093c3f6c9f345a0b549a175311cd86b07028f5be9acadffa0916fa2787fc38d2'
assert R.resolve()==R==V6/'runs/m32_v2_b1_official_seal' and TMP.resolve()==TMP==R/'.work'
assert os.environ['OFF']==str(TRAIN_DB)
class Stop(RuntimeError):pass
def check(ok,msg):
    if not ok:raise Stop(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fixed(p,h):
    check(Path(p).is_file() and sha(p)==h,'SHA256 mismatch: '+str(p))
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads((R/p).read_bytes())
def write(p,obj):
    p=R/p
    tmp=p.with_name(p.name+f'.{os.getpid()}.part')
    tmp.write_text(obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,allow_nan=False,
                    default=lambda x:x.item(),separators=(',',':'))+'\n')
    tmp.replace(p)
def pin(p,obj):
    if (R/p).exists():check(read(p)==obj,'immutable plan drift: '+str(p))
    else:write(p,obj)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def status(stage,**kw):
    rec=dict(time=now(),pid=os.getpid(),stage=stage,**kw)
    write(TMP/f'state_{WORKER or PANEL or "main"}.json',rec)
    print(json.dumps(rec,ensure_ascii=False),flush=True)
def halt(reason):
    path=R/'STOP.json'
    if not path.exists():
        write(path,dict(when=now(),panel=PANEL,reason=str(reason),trace=traceback.format_exc()[-3000:]))
    raise Stop(str(reason))
def recover(kind,detail,where):
    with (TMP/'recovery.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        entries=read('RECOVERY.json') if (R/'RECOVERY.json').exists() else []
        n=1+sum(v['kind']==kind for v in entries)
        entries.append(dict(time=now(),where=where,kind=kind,attempt=n,detail=str(detail)[-2200:]))
        write('RECOVERY.json',entries)
        if n>3:halt('retry limit: '+kind)
        return n
def blocked(*args,**kw):raise Stop('blind evaluation: disabled historical dataset loader')
db=roster=blocked
prep=ModuleType('sigmadesign6.prepare')
prep.ro=blocked
prep.ORIGINAL=TRAIN_DB
sys.modules[prep.__name__]=prep
BASEFILES={d/'ARTIFACTS.sha256' for d in ROOTS}|{L/'SLOTS.json',L/'OFFICIAL100_POCKETS_AUDIT.json',
 L/'R1_CD_Reg/TASKS.jsonl',Q/'VINA_INPUTS.json',Q/'TASKS.jsonl',Q/'CONFIG.json',J/'TASKS.jsonl',
 J/'CONFIG.json',J/'DECISION_LOCK.json',F/'UNIT_TESTS.json',F/'DECISION_LOCK.json',F/'CONFIG.json'}
BASEFILES.update({SOURCE/'CONFIG.json',PRIOR/'CONFIG.json',PRIOR/'.work/bags.json'})
EXPECTED={'0':'GPU-97064dc3-a6e1-49aa-a982-c64211930d9f','1':'GPU-06a4507a-0d48-0422-520f-93143ce945a1','2':'GPU-543b3145-8f29-84a9-c3c6-ddfda4327da0'}
GPU_LOCKS={LOCKS/('gpu_'+k+'.lock') for k in [*EXPECTED,*EXPECTED.values()]}
RECEPTORS={EXT/f'scoring/P{i:03}/receptor.pdbqt' for i in range(100)}
def authorize(p,change):
    low=str(p).lower()
    own=p.is_relative_to(R)
    if change and (p.is_relative_to(V6.parent) or p.is_relative_to('/data2/zhouwanyao')):
        check(own or (p in GPU_LOCKS and not PANEL),'protected directory write')
    check(not any(k in low for k in ('/crossdocked_pocket10','/split_by_name.pt','/data/test/',
            '/prepared/test/','/test_manifest','/test_lock','/test_plans','/no_reference','/blocked')),
          'reference source forbidden')
    check(not low.endswith(('.sqlite','.sqlite3','.lmdb')),'dataset DB disabled')
    if PANEL:
        check(not any(p.is_relative_to(d) for d in (PB_ROOT,M27,M28,PRIOR,TMP/'pb')) and
              not any(v in low for v in ('/published_test','/posebusters_benchmark_set','/slots.csv','/scores.csv','/summary.json','/sets.json','.smi','/published_')),'cross-task input')
        if p.is_relative_to(M29):check(p==MODEL or p==M29/'ARTIFACTS.sha256' or p.is_relative_to(M29/'code'),'other B1 assets')
    if PANEL=='C':
        check(not any(p.is_relative_to(d) for d in (TMP/'B',TMP/'gate',TMP/'engine_B',L,Q,J,F,SOURCE))
              and not any(t.startswith('engine_B') for t in p.parts) and p!=TMP/'bags.json','C requires blind protein-only inputs')
    if low.endswith(('.pt','.pth','.ckpt','.safetensors','.pkl','.pickle','.bin','.onnx')):
        graph=(own and PANEL in ('B','C') and (p.is_relative_to(TMP/PANEL) or
             (PANEL=='B' and p.is_relative_to(TMP/'gate'))) and
             (p.name in ('M2_OPEN_BASE.pt','M2_OPEN_W1_UNCOND.pt') or
              (p.parent.name=='inputs' and re.fullmatch(r'\d+\.pt',p.name))))
        tensor=(p==MODEL or p in STATIC or (p==EXT/'proteins.pt' and not PANEL))
        stage=TMP/('engine_'+(WORKER or PANEL))
        transient=change and PANEL in ('B','C') and (
            (p.parent in [stage/'samples'/arm for arm in ('M2_OPEN_BASE','M2_OPEN_W1_UNCOND')]
             and re.fullmatch(r'\d+_\d+\.pt',p.name)) or
            (p.is_relative_to(stage/'incidents') and p.name=='failure.pt'))
        check(tensor or graph or transient or (own and p.is_relative_to(TMP/'cuda') and p.suffix=='.bin'),
              'unapproved checkpoint or tensor: '+p.name)
    if low.endswith(('.sdf','.mol2','.mol','.pdb','.rdmol','.pdbqt','.sdf.gz','.mol.gz')):
        check(own or (p in RECEPTORS and not PANEL),'non-generated molecular file forbidden')
    if not own and (p.is_relative_to(M25) or p.is_relative_to(H)):
        check(p==MODEL or p.name in ('ARTIFACTS.sha256','DECISION_LOCK.json') or
              (p.suffix in ('.py','.pyc') and p.is_relative_to((M25 if p.is_relative_to(M25) else H)/'code')),
              'non-allowlisted model input '+p.name)
    if not own and ('official100' in low or '/official/' in low):
        check(not PANEL and (p in BASEFILES or p in RECEPTORS or p==EXT/'proteins.pt'),
              'non-allowlisted historical input '+p.name)
def boundary(event,args):
    if event=='sqlite3.connect':blocked()
    if event not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename','os.rmdir',
                     'os.chmod','os.truncate','os.symlink','os.link'):return
    change=event not in ('open','os.listdir','os.scandir') or (event=='open' and
        isinstance(args[2],int) and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
    for n in args[:2 if event in ('os.rename','os.symlink','os.link') else 1]:
        if not isinstance(n,(str,bytes,Path)):continue
        p=Path(os.path.abspath(os.fsdecode(n)))
        authorize(p,change)
        if p.is_relative_to(V6.parent) or p.is_relative_to(CACHE):
            q=p.resolve()
            if q!=p:authorize(q,change)
sys.addaudithook(boundary)
def hook_test():
    denied=[]
    tests={'reference':TRAIN_DB/'canary.sdf','other_weights':TMP/'canary.ckpt',
           'old_head':Z/'canary.pt','legacy_source':CKPT,'write':H/'canary'}
    tests['U1']=H/'best_unified.pt'
    tests['native_smiles']=TRAIN_DB/'canary.smi'
    if PANEL:tests.update(historical=PRIOR/'SLOTS.csv',PB=TMP/'pb/native.sdf',raw=TMP/'published_test/p.csv')
    if PANEL=='C':tests.update(R1=TMP/'bags.json',B=TMP/'B/0000/NN.json',archive=Q/'TASKS.jsonl')
    for key,p in tests.items():
        try:sys.audit('open',str(p),'w' if key=='write' else 'r',os.O_WRONLY if key=='write' else os.O_RDONLY)
        except Stop:denied.append(key)
    check(set(denied)==set(tests),'blind audit failed')
    return denied
def checked(root,file):
    mf=root/'ARTIFACTS.sha256'
    fixed(mf,ROOTS[root])
    pins={str(Path(k)):h for h,k in (l.split(None,1) for l in mf.read_text().splitlines() if l)}
    check(file in pins,'missing artifact pin '+file)
    fixed(root/file,pins[file])
    return root/file
def verify_code():
    fixed(MODEL,MODEL_SHA)
    if not PANEL:
        dec=read(checked(M29,'DECISION_LOCK.json'))
        check(dec['sha256']==MODEL_SHA and dec['file']==MODEL.name and dec['step']==5000,'B1 decision')
    checked(M29,'code/b1.py')
    for name in ['dataset','sampler','frames','unified_model','geometry','runtime']:
        checked(H,'code/'+name+'.py')
    fixed(BANK,'86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05')
    fixed(JD,'b4059c45be246dcb6c49c545670b65c56550eb0c2e7a9c92b4b50a92d370dbe2')
    fixed(A/'core_static.npz','a6772ac95667dfa4a4341c8d62b405d1b3cbe21d8a69d366493c748aee7ec499')
def guard(fn,where):
    if (R/'STOP.json').exists():raise SystemExit('STOP latched')
    try:fn()
    except (Stop,FloatingPointError) as e:halt(e)
    except Exception as e:
        if re.search(r'\bnan\b|\binf\b|nonfinite|not finite|out of range float|infinity',str(e),re.I):halt(e)
        traceback.print_exc()
        write(TMP/(where+'_error.json'),dict(kind=type(e).__name__,detail=traceback.format_exc()))
        raise SystemExit(75)
