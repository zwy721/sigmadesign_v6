"""Official R1 paired evaluation. Import only locked functions, never historical launchers."""
from base4 import *
import csv,gzip,zipfile,signal,time,random,math,ast
from collections import Counter,defaultdict
from functools import lru_cache
A,U,O,Y=map(lambda k:Path(os.environ[k]),('A','U','O','Y'))
assert R==D/'runs/v6_6b_official100_prot_repulsion' and BIG==R/'tmp/work'
NAME='R1_CD_Reg';Z=O/NAME;EXT=CACHE/O.name;DEV=EXT/NAME
SRC=DEV/'denovo/run'
MAIN='M2_OPEN_BASE';SP='M2_OPEN_W1_SPARSE';W='M2_OPEN_W1_UNCOND'
D0='A3_D0';D2='A3_D2';ARMS=['Base',D0,D2]
SEEDS=[14317,28109,46703,51971,63241,74507,85819,97127,108433,119747]
ROOTS={A:'06b023864820a4044e4107be77b569d80b7c9e56d6af0432637fdf32ca2f5144',U:'8c970e66b6fd85d6f4a36252182c174858ef081aaccaff7893a9a938f45c0ed0',O:'4275d74a1794051e609c806c4630e114a7db1ac072be5997198488412dbfda76',Y:'2170131b6af75bd1cbb199c7655ddcb6108ddd1f9d24ce65b5277b59136a0735'}
def guard(evt,args):
    if evt=='open' and isinstance(args[0],(str,bytes)) and isinstance(args[2],int) and args[2]&(os.O_RDWR|os.O_CREAT|os.O_WRONLY|os.O_TRUNC):
        p=os.path.abspath(os.fsdecode(args[0]))
        if any(p.startswith(str(q)+'/') for q in (V,D,CACHE)) and not p.startswith(str(R)+'/'):raise PermissionError(p)
sys.addaudithook(guard)
# Namespace for the pinned v6-6a functions without executing their dev-only entry.
sys.modules['common6']=sys.modules[__name__]
@lru_cache(None)
def manifest(d):
    f=d/'ARTIFACTS.sha256';assert sha(f)==ROOTS[d],d.name
    return {str(Path(n)):h for h,n in (x.split('  ',1) for x in f.read_text().splitlines())}
def old(d,name):
    p=d/name;assert sha(p)==manifest(d)[str(p.relative_to(d))],name
    return read(p)
def a_read(n):return old(A,n)
def lines(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as file:return list(map(json.loads,file))
def emit(f,x):
    f.write(json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda q:q.item())+'\n');f.flush()
def jobs():return lines(Z/'TASKS.jsonl')
def srcdir(j):return DEV/'denovo'/f"slot_{j['slot']:03d}"
def inputfile(j):return srcdir(j)/'inputs'/f"{j['output']['stable_id']}.pt"
def stop(stage,fn):
    if (R/'STOP.json').exists() or (R/'FINAL_AUDIT.json').exists():raise SystemExit('stopped or sealed')
    try:fn()
    except BaseException as exc:
        q=dict(phase=stage,time=now(),kind=type(exc).__name__,error=str(exc),trace=traceback.format_exc())
        try:
            with (R/'STOP.json').open('x') as f:json.dump(q,f,indent=2,ensure_ascii=False)
        except FileExistsError:pass
        state(stage,'已停机，详见 STOP.json','BLOCKED' if isinstance(exc,Blocked) else 'FAILED_INTEGRITY')
        raise
def history():
    out={}
    for path in [V,D/'sigmadesign6',*sorted((D/'runs').iterdir())]:
        if path==R:continue
        acc=hashlib.sha256();num=0
        for root,ds,fs in os.walk(path):
            ds[:]=[n for n in sorted(ds) if n!='.git']
            for f in sorted(fs):
                q=Path(root)/f;st=q.lstat();num+=1
                acc.update(str((str(q.relative_to(path)),st.st_size,st.st_mtime_ns,st.st_ino,st.st_mode)).encode())
        out[path.name]=[num,acc.hexdigest()]
    return out
def checks():
    table={}
    def pin(p,h):
        v=sha(p);assert v==h,(pathkey(p),h,v)
        table[pathkey(p)]=v
    for root in (A,U,O,Y):
        pin(root/'ARTIFACTS.sha256',ROOTS[root])
        for name,h in manifest(root).items():
            if root in (O,Y) or name in ('CONFIG.json','UNIT_TESTS.json','BACKEND_LOCK.json','VOCAB_AUDIT.json','core_static.npz','best_R1_CD_Reg.pt','train.csv.gz','geom_train_tokens.csv.gz') or name.startswith('code/'):
                pin(root/name,h)
    five=old(O,'INPUT_LOCK.json');six=old(Y,'INPUT_LOCK.json')
    for p,h in PINS.items():
        if p.suffix=='.sqlite':continue
        pin(p,h);assert h==six[pathkey(p)]==five['pinned'][pathkey(p)]['actual']
    for k,h in five['backend'].items():
        p=Path(os.path.expandvars(k))
        if '/official/' in k:
            a=k.split('/official/')[-1]
            if a=='PROTOCOL.json':continue
            p=SRC/a
        pin(p,h)
    pin(SRC/'PROTOCOL.json',a_read('BACKEND_LOCK.json')['scoped_protocol_sha'])
    pin(Y/'code/force6.py','7ab52eb0bad3e57419d297078f7b68c90a2591c62c9acc8e213ef1ffea16898f')
    pin(EXT/'proteins.pt',old(O,'OFFICIAL100_POCKETS_AUDIT.json')['cache_sha'])
    pin(U/'best_R1_CD_Reg.pt',old(O,'CONFIG.json')['arms'][NAME]['sha256'])
    assert old(O,NAME+'/FROZEN_AFTER.json')['before']==old(O,NAME+'/FROZEN_AFTER.json')['after']==old(Y,'FROZEN_AFTER.json')['after']==old(Y,'FROZEN_AFTER.json')['before']
    assert old(O,'RECEPTOR_NA.json')['ids']==[24] and old(Y,'UNIT_TESTS.json')['passed']
    from lock4 import VINA
    for n,h in a_read('SCORING.json')['settings']['detected'].items():pin(VINA/n,h)
    return table
def config():
    c=old(Y,'CONFIG.json');p=old(O,'CONFIG.json');g=old(O,'EXPOSURE_OFFICIAL100.json')['groups']
    assert p['seeds']==SEEDS and p['arms'][NAME]['temperature']==.85 and p['top_p']==.9
    assert old(Y,'STAGE1_SELECTION.json')['winner']=='A3_Ref_B90_M'
    assert c['arms']['A3_Ref_B90_M']==[.90,0,c['alpha']['M']] and c['cap']==.978546142578125
    assert read(SRC/'PROTOCOL.json')['grids']==c['grids'] and c['grids'][W]==c['grids'][SP]
    assert [len(g[k]) for k in ('all','missing23','strict')]==[100,23,37]
    return dict(version='v6-6b',training_steps=0,tuning=False,reroll=False,cross_selection=False,primary=D0,secondary_only=D2,
        baseline='v6-5/R1_CD_Reg',seeds=SEEDS,temperature=.85,top_p=.90,slots=1000,arms={D0:c['arms']['A3_Ref_B90_M']},
        panels={k:g[k] for k in ('all','missing23','strict')},geometry=c['deco_gates'],se3_seed=c['se3_seed'],alpha=c['alpha'],cap=c['cap'],
        atom_cap=c['atom_cap'],grids=c['grids'],limits=c['limits'],bondi=c['bondi'],refine_k=list(range(8,17)),random_streams=p['random_streams'],
        precision=p['precision'],bootstrap=p['bootstrap'],chemistry=p['chemistry'],scoring=c['vina'],skip_id=[24],
        zero='first passing archived success per source x W1 plus next two distinct-ID successes; six slots total',
        sign='same as v6-6a, two distinct successful raw poses min<2.2, largest margin to second contact, k8 with locked A3 c=.90',
        score_control='first valid Base slot per successive distinct ID, 10 slots, bare and full',selection='eligible and (not success or E90>0), unchanged v6-6a choose_prot',
        cases='largest D0 full paired Score improvement. reserve strict and missing coverage, then remaining in rank order. Unique ID, ties by slot',
        hardware='A100-SXM4-80GB, <500 MiB used, 0% utilization, no active compute PID',roots={q.name:h for q,h in ROOTS.items()})
def check_tasks():
    records=jobs();plan=old(O,'SLOTS.json');dec=old(O,NAME+'/PROPOSAL_DECISIONS.json')
    assert plan['seeds']==SEEDS and len(records)==len(dec)==1000
    archives={}
    for i,(j,v) in enumerate(zip(records,dec,strict=True)):
        assert all(j[k]==val for k,val in v.items())
        assert j['slot']==i and j['seed']==SEEDS[i%10] and j['id']==i//10 and j['pocket']==j['backend_target']==plan['pockets'][i//10]['pocket']
        assert j['accepted'] and j['method']==NAME and 2<=len(j['bag'])<=10
        d=srcdir(j);o=j['output'];p=d/(MAIN+'.pt')
        if not p.is_file():raise FileNotFoundError(f'slot {i} missing MAIN archive')
        assert o['raw']['complete'] and o['raw']['steps']==17 and o['raw']['init']==o['prior_sha'] and sha(inputfile(j))==o['input_sha']
        with zipfile.ZipFile(p) as bundle:assert bundle.testzip() is None
        for phase in [o['raw'],o['suffix']]:
            if not phase:continue
            a=d/(phase['arm']+'.json')
            assert read(a)['row']==phase
            archives[pathkey(a)]=sha(a)
            if phase['complete']:archives[pathkey(a.with_suffix('.pt'))]=sha(a.with_suffix('.pt'))
        for obj in j['files'].values():assert sha(DEV/obj['path'])==obj['sha256']
    assert sum(j['output']['success'] for j in records)==827
    return archives
def runtime():
    p=Path(os.environ['OUT'])
    if not p.exists():
        (p/'checks').mkdir(parents=True)
        for f in ('CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','PROTOCOL.json','INPUT_MANIFEST.csv','checks/calibration.json'):shutil.copyfile(SRC/f,p/f)
    assert (p/'INPUT_MANIFEST.csv').read_text().strip()=='id'
    for f in ('CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','PROTOCOL.json','checks/calibration.json'):assert sha(p/f)==sha(SRC/f)
    return p
def initialize():
    runtime()
    import torch,backend4,protein4,witness4,vocab4
    for m in (witness4,vocab4,protein4):m.R=A;m.read=a_read
    backend4.read=a_read
    sol=witness4.Solver();assert len(sol.keys)==2183 and '920/C1CCCCCCCCC1' not in sol.keys
    data=torch.load(EXT/'proteins.pt',weights_only=True,map_location='cpu')
    assert len(data)==100 and all(set(v)=={'graph','element','frame'} for v in data.values())
    return sol,data
def load_gpu6():
    sol,pks=initialize()
    import gpu6 as a,probe as z,rescore,dual
    assert Path(a.__file__)==Y/'code/gpu6.py' and Path(z.__file__)==F/'code/probe.py'
    z.activate(MAIN);z.c.layouts=z.c.m2=sol.layouts;z.c.refs=sol.bank.refs
    a.cfg=read('CONFIG.json');a.sol=sol;a.pockets=pks;a.z=z;a.rescore=rescore
    return a,z,dual
def idle(index=None):
    p=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu,driver_version','--format=csv,noheader,nounits'],text=True)
    hits=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader,nounits'],text=True).splitlines()
    ds={}
    for l in p.strip().splitlines():
        q=l.split(', ');k=int(q[0])
        if index is not None and index!=k:continue
        if q[1]!='NVIDIA A100-SXM4-80GB' or int(q[4])!=81920 or int(q[5])>=500 or int(q[6])!=0 or q[2] in hits:continue
        if k in (3,4):
            ref=old(O,'DEVICE.json')['history'][0]['devices'][str(k)]
            assert [q[2],q[3]]==[ref['uuid'],ref['bus']]
        if k==7:assert q[2]==old(Y,'DEVICE.json')['uuid']
        ds[k]=dict(index=k,name=q[1],uuid=q[2],bus=q[3],total_MiB=int(q[4]),used_MiB=int(q[5]),util_percent=int(q[6]),driver=q[7],time=now())
    return ds
