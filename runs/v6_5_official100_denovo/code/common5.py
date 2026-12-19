"""Immutable benchmark inputs. No CUDA import in the coordinator."""
from base4 import *
import csv,gzip,random,time
from collections import Counter
A,U,ROOT,EXT,RAW=map(lambda k:Path(os.environ[k]),('A','U','MASTER','CACHE5','CROSSDOCKED_ROOT'))
assert ROOT==D/'runs/v6_5_official100_denovo' and EXT==CACHE/ROOT.name
assert R in (ROOT,ROOT/'4a-B',ROOT/'R1_CD_Reg',ROOT/'protein')
DB=V/'runs/crossdocked2020/data/test'
ADD=D/'runs/v6_1_decoration/additional_pockets.sqlite'
IDX=V/'experiments/2026-12/12/library_label_fix/runs/test_plans.json'
SEEDS=[14317,28109,46703,51971,63241,74507,85819,97127,108433,119747]
ARMS={'4a-B':(3,.75,A,'Proposer_B','ff352791c64b416cb3a60a4519ec9c81ed8186de11ea52a6763c709958e683c7'),
      'R1_CD_Reg':(4,.85,U,'R1_CD_Reg','d7c3f17dfc74d9ae70f4effcf6d947951690e420c486ab5472bcde294665db53')}
SOLVER='e1a2b735f581de24f27875c588f11b74a276bdda49b3eb6c580f2f136495720a'
ROOTS={A:'06b023864820a4044e4107be77b569d80b7c9e56d6af0432637fdf32ca2f5144',U:'8c970e66b6fd85d6f4a36252182c174858ef081aaccaff7893a9a938f45c0ed0'}
EXTRA={OFF/'TEST_LOCK.json':'95718d54884c001ccd1b44a3bc7e00745f4eee7444d28983ef650f3c68dd0264',
 OFF/'test_manifest.csv':'ed2ff2f2fe3f811ddbaf9a198afc36d56d93cbbb767748f5a3236b2eeea6ec67',
 DB/'official.sqlite':'373410bb1f32c03f2aaff2f28b39bb98112e2f509eb0e242affc8ab5c8c51fb5',
 ADD:'cd222c8511de6593345e60f8b36eb12016863014af1ab77fdeab4d3a6cb6c873',
 IDX:'07be69c16feb21471d62f315a1cc9023cc289141c5a76bc4ed988628311f75a6',
 U/'code/witness_b.py':SOLVER,**{d/('best_'+tag+'.pt'):h for _,_,d,tag,h in ARMS.values()}}
def manifest(d=A):
    p=d/'ARTIFACTS.sha256'
    assert sha(p)==ROOTS[d]
    return {str(Path(n)):v for v,n in (l.split('  ',1) for l in p.read_text().splitlines())}
def oldread(n):
    p=A/n
    assert sha(p)==manifest()[str(p.relative_to(A))],n
    return read(p)
def lock_inputs():
    from lock4 import source_lock
    checked=assets()
    assert checked==oldread('INPUT_LOCK.json')==oldread('BACKEND_LOCK.json')['assets']
    for p,h in EXTRA.items():
        actual=sha(p)
        checked[pathkey(p)]=dict(actual=actual,expected=h,match=h==actual,bytes=p.stat().st_size)
        if actual!=h:
            write('HASH_MISMATCH.json',checked)
            raise AssertionError('SHA256 mismatch '+pathkey(p))
    assert EXTRA[OFF/'test_manifest.csv']==read(OFF/'TEST_LOCK.json')['files']['test_manifest.csv']
    assert EXTRA[DB/'official.sqlite']==read(DB/'manifest.json')['files']['official.sqlite']
    histories={}
    for d,files in [(A,'CONFIG.json TRAIN_NORMALIZATION.json core_static.npz vocabulary.csv.gz train.csv.gz val_select.csv.gz geom_train_tokens.csv.gz geom_val_tokens.csv.gz train_tokens.csv.gz POCKET_SPLIT_AUDIT.json VOCAB_AUDIT.json BACKEND_LOCK.json UNIT_TESTS.json BACKEND_SMOKE_TEST.json FINAL_SELECTION.json FROZEN_AFTER.json SCORING.json best_Proposer_B.pt'),(U,'CONFIG.json code/witness_b.py best_R1_CD_Reg.pt')]:
        index=manifest(d)
        for n in files.split()+([i for i in index if i.startswith('code/')] if d==A else []):
            assert sha(d/n)==index[n],n
            histories[pathkey(d/n)]=index[n]
    h=source_lock()
    assert h==oldread('BACKEND_LOCK.json')['hashes']
    return dict(pinned=checked,history=histories,backend=h)
def bind():
    import protein4,cache4,data4,model4,witness4,vocab4
    for m in (protein4,cache4,data4,model4,witness4,vocab4):
        assert Path(m.__file__).parent==A/'code'
        m.R=A
        m.read=oldread
    import witness_b
    assert Path(witness_b.__file__)==U/'code/witness_b.py' and sha(Path(witness_b.__file__))==SOLVER
def gzrows(n):
    with gzip.open(A/(n+'.csv.gz'),'rt') as f:return list(csv.DictReader(f))
def panel():
    with (OFF/'test_manifest.csv').open() as f:rows=list(csv.DictReader(f))
    assert [int(x['id']) for x in rows]==list(range(100))
    return rows
def jsonl(p):
    with p.open() as f:return [json.loads(line) for line in f]
def config():
    from lock4 import VINA
    base=oldread('CONFIG.json')
    ref=oldread('SCORING.json')
    for n,h in ref['settings']['detected'].items():assert sha(VINA/n)==h
    return dict(benchmark='CrossDocked official 100, prelocalized, one pass',training_steps=0,tuning=False,
     main='4a-B',arms={k:dict(gpu=g,temperature=t,checkpoint=pathkey(d/('best_'+tag+'.pt')),sha256=h) for k,(g,t,d,tag,h) in ARMS.items()},
     seeds=SEEDS,slots_per_arm=1000,top_p=.9,retries=8,N=[2,10],microbatch=16,draw_batch=100,
     solver_limit=25000,layout_limit=250000,solver_sha=SOLVER,solver_verify=True,backend_sha=sha(A/'BACKEND_LOCK.json'),
     backend='Hybrid (C1b edge, C0 direction) + M2_W1_TRIG + Deco_ArmA',gate=base['gate'],
     precision='FP32, deterministic, TF32 AMP benchmark off. FP64 protein frames and statistical reductions.',
     random_streams=base['random_streams'],rigid_seed=642000,bootstrap=dict(seed=642011,draws=2000,unit='paired official ID, keep all ten slots per model'),
     scoring=dict(reference=ref['settings'],versions=ref['versions'],local_steps=200,dock_exhaustiveness=8,limit_seconds=2100,
       dock_pilot='10 MW decile midpoints (among passing finals), mean wall seconds * (all passing finals + 100) / workers; if >2100 first three passing in seed order per ID per arm + all native; exclude unselected pilots',
       HA='lower than matched native, same scoring mode; only valid matched scores',dock_input='original world coordinates, no local pose carryover'),
     chemistry=dict(population='gate-passing finals',sa_norm='(10-SA)/9',lipinski='MW <=500, logP <=5, HBD <=5, HBA <=10, zero violations; also report <=1 violation',novelty='InChIKey14, achiral Murcko vs v6-4a CD+GEOM; empty scaffold retained',diversity='1 - pairwise mean Morgan radius 2, 2048 bits, no chirality'),
     exposure='strict = no identity / InChIKey14 / achiral Murcko match in proposer train union, C0 training draws, C1b CD+GEOM draws, Deco_ArmA draws. Separately audit selection and unknowns.',
     cases='per model, distinct pockets, prefer strict then missing then strict then missing then all, within stratum lowest paired Vina Min minus native, then lowest Min, id, seed index. Prefer decorated successes. If empty use remaining all.',
     release='no native fields in protein cache or generation tasks; no selection across models')
