"""Independent, zero-update, authorized post-hoc diagnostic. All writes belong to this run."""
from base4 import *
A=Path(os.environ['A'])
U=Path(os.environ['U'])
OLD_BIG=Path(os.environ['OLD_BIG'])
assert (A,U,R)==tuple(D/'runs'/n for n in ('v6_4a_pocket_proposer','v6_4b_proposer_upgrade','v6_4b_r1_eval30'))
assert BIG==CACHE/R.name and OLD_BIG==CACHE/A.name and not R.is_symlink()
ROOTS={A:'06b023864820a4044e4107be77b569d80b7c9e56d6af0432637fdf32ca2f5144',
       U:'8c970e66b6fd85d6f4a36252182c174858ef081aaccaff7893a9a938f45c0ed0'}
WEIGHT='d7c3f17dfc74d9ae70f4effcf6d947951690e420c486ab5472bcde294665db53'
SOLVER='e1a2b735f581de24f27875c588f11b74a276bdda49b3eb6c580f2f136495720a'
SEAL='EVAL_PROTOCOL'
BASE='15ed6d5ee5a0bc626952816212ab23426d6fe3c1'
GROUPS=['Proposer-Real','Proposer-Null','Proposer-Donor','Reference-Bag']
SEEDS=[14317,28109,46703]
FILES_A="""CONFIG.json DEVICE.json INPUT_LOCK.json BACKEND_LOCK.json BACKEND_SMOKE_TEST.json UNIT_TESTS.json
FINAL_SELECTION.json FINAL_SELECTION.sha256 POCKET_SPLIT_AUDIT.json VOCAB_AUDIT.json TRAIN_NORMALIZATION.json
CACHE_test_dev.json test_dev.csv.gz TEST_REFERENCES.json test_dev_DONORS.json TEST_TASKS.json REFERENCE_BAGS.json
DENOVO_30_RESULTS.json SCORING.json TASKS.jsonl MOLECULES.jsonl PROPOSALS.jsonl REFERENCE_RESULTS.json
scoring/pairs.json scoring/details.json EXPOSURE_AUDIT.json core_static.npz vocabulary.csv.gz train_tokens.csv.gz
geom_train_tokens.csv.gz best_Proposer_B.pt FROZEN_AFTER.json""".split()
FILES_U="""CONFIG.json STATE.json ERROR.json CALIBRATION.json TRAINING_RESULTS.json RECIPE_SELECTION.json
STAGE3_STOP_AUDIT.json best_R1_CD_Reg.pt code/witness_b.py code/generate_b.py code/post_b.py code/paired_b.py
code/release_b.py code/metrics_b.py WITNESS_UPGRADE_TESTS.json DEVICE.json""".split()
def manifest(root=A):
    p=root/'ARTIFACTS.sha256'
    assert sha(p)==ROOTS[root],root.name
    return {str(Path(n)):v for v,n in (l.split('  ',1) for l in p.read_text().splitlines())}
def oldread(name):
    p=(A/name).resolve()
    if p==OLD_BIG/'test_dev/test_dev.json':
        assert sha(p)==oldread('CACHE_test_dev.json')['splits']['test_dev']['index_sha']
    else:
        n=p.relative_to(A).as_posix()
        assert n in FILES_A and sha(p)==manifest()[n],n
    return read(p)
def upgrade(n):
    assert n in FILES_U and sha(U/n)==manifest(U)[n],n
    return read(U/n)
def bind():
    import protein4,cache4,data4,model4,witness4,vocab4
    for m in (protein4,cache4,data4,model4,witness4,vocab4):
        assert Path(m.__file__).parent==A/'code'
        m.R=A
        m.read=oldread
    data4.BIG=OLD_BIG
    import witness_b
    assert Path(witness_b.__file__)==U/'code/witness_b.py' and sha(Path(witness_b.__file__))==SOLVER
    return data4
def locked_files():
    ma=manifest();mu=manifest(U)
    assert ma['best_Proposer_B.pt']=='ff352791c64b416cb3a60a4519ec9c81ed8186de11ea52a6763c709958e683c7'
    assert mu['best_R1_CD_Reg.pt']==WEIGHT and mu['code/witness_b.py']==SOLVER
    files={}
    for root,index,names in [(A,ma,FILES_A+sorted(n for n in ma if n.startswith('code/'))),(U,mu,FILES_U)]:
        files[root.name]={}
        for n in names:
            h=sha(root/n)
            assert index[n]==h,(root.name,n)
            files[root.name][n]=h
    return files
def software():
    from lock4 import VINA
    cfg=oldread('SCORING.json')
    for name,h in cfg['settings']['detected'].items():
        assert sha(VINA/name)==h
    version=json.loads(subprocess.check_output([str(VINA/'python'),'-B','-c',
        'import vina,rdkit,meeko,json;print(json.dumps({k.__name__:k.__version__ for k in (vina,rdkit,meeko)}))'],
        env=dict(os.environ,PYTHONPATH=''),text=True).strip().splitlines()[-1])
    assert version==cfg['versions'] and version['vina']=='1.2.5',version
    return version
def device():
    assert os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID' and os.environ['CUDA_VISIBLE_DEVICES']=='3'
    q=subprocess.run(['nvidia-smi','-i','3','--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu,driver_version',
        '--format=csv,noheader,nounits'],text=True,capture_output=True,check=True).stdout.strip().split(', ')
    d=dict(index=int(q[0]),name=q[1],uuid=q[2],bus=q[3],total_MiB=int(q[4]),used_MiB=int(q[5]),
        util_percent=int(q[6]),driver=q[7],recorded=now(),expected_from='v6-4a and v6-4b',source='nvidia-smi -i 3')
    write('DEVICE.json',d)
    assert d['index']==3 and all(d[k]==oldread('DEVICE.json')[k]==upgrade('DEVICE.json')[k] for k in ['index','name','uuid','bus'])
    if d['used_MiB']>=1024 or d['util_percent']>=10:raise Blocked('physical GPU 3 not idle')
def init():
    state('preflight','人工授权后验评测，核对物理 GPU 3 与两份历史归档')
    device()
    assert not BIG.exists() and not BIG.is_symlink()
    files=locked_files()
    from lock4 import source_lock,snapshot as protected
    assert sha(A/'FINAL_SELECTION.json')==(A/'FINAL_SELECTION.sha256').read_text().split()[0]
    frozen=assets()
    h=source_lock()
    assert frozen==oldread('INPUT_LOCK.json')==oldread('BACKEND_LOCK.json')['assets']
    assert oldread('BACKEND_LOCK.json')['hashes']==h
    assert oldread('BACKEND_SMOKE_TEST.json')['before']==oldread('FROZEN_AFTER.json')['before']==oldread('FROZEN_AFTER.json')['after']
    cal=upgrade('CALIBRATION.json')
    assert upgrade('STATE.json')['status']=='BLOCKED' and cal['selected'] is None and cal['winner']=='R1_CD_Reg'
    z,=[k for k in cal['grid'] if k['temperature']==.85]
    s=z['summary']['all']
    assert not z['eligible'] and not z['gates']['mae'] and s['first']['metrics']['heavy_MAE']>4
    diagnostics=dict(MAE=s['first']['metrics']['heavy_MAE'],first=s['first_rate'],by8=s['accepted_rate'],
        new_bag_double_unseen=z['summary']['double_unseen']['first']['metrics']['novel'],diversity=s['first']['metrics']['diversity'])
    old=oldread('FINAL_SELECTION.json');base=oldread('CONFIG.json')
    assert old['seeds']==SEEDS and old['sampler']['groups']==GROUPS and old['task_count']==360
    assert old['recipe']=='Proposer_B' and old['temperature']==.75 and old['features']=='EqV2'
    assert old['solver_limit']==25000 and old['layout_limit']==250000 and old['N']==[2,10]
    assert old['top_p']==.9 and old['retries']==8
    assert old['checkpoint']['sha256']==files[A.name]['best_Proposer_B.pt']
    assert base['scoring']==oldread('SCORING.json')['settings']==upgrade('CONFIG.json')['scoring']
    ck=upgrade('TRAINING_RESULTS.json')['R1_CD_Reg']['best']
    assert ck['sha256']==WEIGHT and ck['file']=='best_R1_CD_Reg.pt' and ck['step']==6000
    audit=upgrade('STAGE3_STOP_AUDIT.json')
    assert audit['status']=='BLOCKED' and not audit['held_out_released']
    tools=software()
    note='人工授权后验诊断评估。R1_CD_Reg 在 v6-4b 选模中胜出，当前固定 T=0.85 和 top_p=0.90。该档最接近原门限，选模集全体重原子 MAE 4.1079，首次树可行率 97.3%，8 次内 100.0%，双未见新袋率 58.7%，袋多样性 0.7804。原 BLOCKED 结论不变。test_dev 的 30 个口袋第二次使用。官方 CrossDocked 100 保持 100% 封存未访问。'
    config=dict(scope=note,version='v6_4b_r1_eval30',post_hoc=True,training_steps=0,cache_extractions=0,official_access=False,
        test_dev_use=2,history='BLOCKED',val_select=diagnostics,recipe='R1_CD_Reg',features='EqV2',temperature=.85,
        baseline_T=.75,solver_sha=SOLVER,weight_sha=WEIGHT,reference='same 30 test_dev identities and donors as 4a',
        bootstrap=dict(n=2000,seed=642011,cluster='pocket, all 3 seeds and all paired methods',ci='percentile 95%'),
        affinity='Fraction full < matched native using the same Vina stage. Ties do not count. Lower is more favorable.',
        comparison='Point means on passing observations, matched differences on common pocket and seed, counts over all planned slots.',
        promotion=upgrade('CONFIG.json')['promotion'],groups=GROUPS,score_versions=tools)
    for k in ('N','top_p','microbatch','case_seeds','retries','search_limit','layout_limit','random_streams','gate','cases','order','precision','scoring','backend_sha'):
        config[k]=base[k]
    assert config['microbatch']==16 and config['case_seeds']==SEEDS and config['backend_sha']==sha(A/'BACKEND_LOCK.json')
    write('CONFIG.json',config)
    write('PROTECTED_START.json',protected())
    inp=dict(base=BASE,worktree='No usable local Git index. Isolated checkout for publication.',frozen=frozen,versions=tools,archives={p.name:h for p,h in ROOTS.items()},
             files=files,backend_code=h,code_sha=sha(R/'RUN_CODE.sha256'))
    write('INPUT_LOCK.json',inp)
    doc=dict(scope=note,checkpoint=ck,recipe=config['recipe'],temperature=.85,features='EqV2',scoring=config['scoring'],
        **{k:old[k] for k in ('top_p','order','layout_limit','solver_limit','N','retries','donor','seeds','streams','gates','cases','sampler','task_count')},
        sources={k:sha(R/k) for k in ('CONFIG.json','INPUT_LOCK.json','RUN_CODE.sha256','PROTECTED_START.json')},
        test_locked=files[A.name],trained_steps_here=0)
    write(SEAL+'.json',doc)
    write(SEAL+'.sha256',sha(R/(SEAL+'.json'))+'  '+SEAL+'.json\n')
    state('preflight','R1、Witness、后端、Vina 版本与历史面板摘要一致，后验评测配置已固定')
def sealed():
    p=R/(SEAL+'.json')
    assert (R/(SEAL+'.sha256')).read_text()==sha(p)+'  '+p.name+'\n'
    d=read(p)
    assert d['recipe']=='R1_CD_Reg' and d['temperature']==.85 and d['top_p']==.90
    assert d['checkpoint']['sha256']==WEIGHT==sha(U/d['checkpoint']['file'])
    assert d['seeds']==SEEDS and d['sampler']['groups']==GROUPS and d['trained_steps_here']==0
    for n,h in d['sources'].items():assert sha(R/n)==h
    return d
def snapshot():
    from lock4 import source_lock
    sealed()
    lock=read('INPUT_LOCK.json')
    assert lock['files']==locked_files() and lock['backend_code']==source_lock()
    assert lock['frozen']==assets() and upgrade('STATE.json')['status']=='BLOCKED'
    subprocess.run(['sha256sum','--quiet','-c','RUN_CODE.sha256'],cwd=R,check=True)
def panel():
    doc=sealed()
    plan=oldread('TEST_REFERENCES.json')
    assert len(plan)==len(set(r['pocket'] for r in plan))==30
    bind()
    return doc,plan
def verify_cache():
    import numpy as np,torch
    s=bind().Store(final=True)
    meta=oldread('CACHE_test_dev.json')
    assert len(s.index)==len(s.donors)==30 and not torch.cuda.is_initialized()
    files={}
    for name,arr in s.maps.items():
        assert not arr.flags.writeable and np.isfinite(arr).all()
        files[name]=sha(s.root/name)
    ext=oldread(s.root/'test_dev.json')
    assert ext['shards']==files
    return dict(pockets=30,shards=files,index=sha(s.root/'test_dev.json'),cache_version=meta['version_sha'],regenerated=0,finite=True)
def restore(dev,tag,expect):
    import torch
    from model4 import get_model
    from train4 import param_digest
    assert tag=='R1_CD_Reg' and expect==WEIGHT==sha(U/'best_R1_CD_Reg.pt')
    ck=torch.load(U/'best_R1_CD_Reg.pt',weights_only=True,map_location='cpu')
    assert ck['tag']==tag and ck['config']==sha(U/'CONFIG.json')
    model=get_model('EqV2')
    for m in model.modules():
        if isinstance(m,torch.nn.Dropout):m.p=.20
    model.load_state_dict(ck['weights'],strict=True)
    assert param_digest(model)==ck['digest']==sealed()['checkpoint']['digest']
    return model.eval().requires_grad_(False).to(dev)
if __name__=='__main__':execute('preflight',init)
