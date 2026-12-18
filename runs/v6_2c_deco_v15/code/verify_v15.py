"""Read-only verification. From the v6 root, source this run's code/env.sh
and run "$PY" -B "$R/code/verify_v15.py" after sealing.
"""
import math
import json
import os
import numpy as np
import torch
import reader
from rdkit import Chem
from pathlib import Path
from sigmadesign6.common import T, rows, path, read, sha

assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='3'
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
r=path('R')
cfg=read(r/'CONFIG.json')
for k,d in cfg['inputs'].items():assert sha(Path(k))==d
for k,d in cfg['code'].items():assert sha(r/'code'/k)==d
seed=cfg['seed']
order,drop,jitter=[np.random.default_rng(seed+j) for j in range(3)]
def train_index(s):
    db=reader.connect(path('CACHE_IN'),s)
    tr=reader.sample_index(db,'train')
    val=reader.sample_index(db,'val')
    if s=='cd_deco_clean':
        assert not set(x[1] for x in tr)&set(x[1] for x in val)
    db.close()
    return np.array([v[0] for v in tr]), np.cumsum([v[3] for v in tr])
gi,cdf=train_index('geom_deco')
ci,_=train_index('cd_deco_clean')
lrerr=drops=nj=0
with (r/'train.jsonl').open() as f:
    for j,row in enumerate(f,1):
        a=json.loads(row)
        assert a['step']==j and np.isfinite([a[k] for k in ['grad','loss','nll','lr','elapsed']]).all()
        ind=gi[np.searchsorted(cdf,order.random(6)*cdf[-1],side='right')].tolist()+order.choice(ci,6,replace=False).tolist()
        assert ind==a['ids']
        flags=drop.random(6)<.15
        assert flags.tolist()==a['drop']
        drops+=int(flags.sum())
        for t in a['t']:
            tm=.01
            if jitter.random()<.5:
                tm=jitter.uniform(.005,.05)
                jitter.normal(size=6)
                nj+=1
            assert float(np.float32(tm))==t
        lrerr=max(lrerr,abs(a['lr']-(1e-6+(.0003-1e-6)*.5*(1+math.cos((j-1)/39999*math.pi)))))
assert j==40000 and lrerr<1e-14
print('train records, drops, jitter, cosine max difference',j,drops,nj,lrerr)
best=peak=-1.
stale=0
for i in range(2000,40001,2000):
    val=read(r/f'val_{i:05d}.json')
    def score(m):
        return (m['pr_auc']+m['macro_f1'])/2
    s1,s2=map(score,[val['cd']['unseen'],val['cd']['all']])
    assert val['score']==s1 and val['overall']==s2
    stale=0 if s1>best or s2>peak else stale+1
    assert val['stale']==stale and stale<5
    if s1>best:
        best=s1
        winner=i
    peak=max(s2,peak)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
last=load(path('BIG')/'latest.pt')
ck=load(r/'best_decoration_v15.pt')
assert last['generators']==[g.bit_generator.state for g in (order,drop,jitter)]
assert ck['step']==last['beststep']==winner and ck['score']==last['best']==best
assert ck['metrics']==read(r/f'val_{winner:05d}.json') and last['step']==40000
assert ck['config_sha256']==last['config_sha256']==sha(r/'CONFIG.json')
assert all(t.isfinite().all() for t in ck['decoder'].values())
assert sha(r/'best_decoration_v15.pt')==sha(path('BIG')/'best_decoration_v15.pt')
print('selection verified',winner,best,'stale',stale,'checkpoint',sha(r/'best_decoration_v15.pt'))

# Full audit of the immutable record and the output bundle. No additional model execution.
unit=read(r/'UNIT_TESTS.json')
assert unit['passed'] and unit['training_steps']==0 and unit['frozen_eval']
assert not unit['frozen_trainable'] and not unit['frozen_gradients']
assert all(math.isfinite(x) and x>0 for x in unit['decoder_module_grad_norms'].values())
assert 'null_pocket' in unit['decoder_module_grad_norms']
for mode in ('geom_deco','cd_deco_clean'):
    trials=unit['se3'][mode]['trials']
    assert len(trials)==3
    for row in trials:
        assert row['fixed_h_decoder_fp64']<1e-10 and row['end_to_end_fp32']<5e-5
assert unit['mixed']['max_abs_diff']<5e-4
assert all(unit['isolation'][k]==0 for k in ('rigid','other_protein','same_core_no_digest','original_loader'))
for root in (r/'logs/training',r):
    dev=read(root/'DEVICE.json')
    assert dev['index']==3 and dev['visible']=='3' and dev['device_count']==1 and dev['device']=='cuda:0'
    assert dev['runtime_checked'] and dev['uuid']=='GPU-'+dev['torch_uuid'].removeprefix('GPU-')
    assert not (dev['matmul_tf32'] or dev['cudnn_tf32']) and dev['dtype']=='float32'
    assert read(root/'STATE.json')['worker_released']
assert read(r/'STATE.json')['worker_exit']==0
res=read(r/'RESULTS.json')
assert res['best_step']==winner and res['score']==best and res['steps']==j
assert res['checkpoint_sha256']==sha(r/'best_decoration_v15.pt')
assert res['replay']==read(r/'REPLAY_CHECK.json')
assert res['replay']['eval_code_sha256']==sha(r/'code/evaluate_v15.py')
assert res['replay']['validation_mode']==score(res['A']['unseen'])==best
assert res['replay']['repeat_max_delta']==0
for src,key in (('cd','A'),('geom','A_GEOM')):
    for group,original in ck['metrics'][src].items():
        assert res[key][group]==original
for k,v in read(r/'TEST_A.json').items():
    assert res[k]==v
for k,v in read(r/'TEST_B.json').items():
    assert res[k]==v
assert read(r/'TEST_C.json')==res['C']
assert res['A']['all']==res['B']['normal']['all']
assert res['CFG']['1.0']['metrics']==res['B']['normal']
assert set(res['CFG'])=={'1.0','1.2','1.4','1.6'}
assert res['B']['shuffle_sha256']==sha(T/'shuffle.csv')
assert res['A']['all']['sites']==63139 and res['A']['no920']['pairs']==5583
assert [res['A'][k]['sites'] for k in ('sp2','sp3_2','sp3_3')]==[37259,24536,1344]
assert [res['A'][k]['parents'] for k in ('seen','unseen')]==[266,246]
assert [res['A_GEOM'][k]['pairs'] for k in ('all','unseen')]==[3992,788]
for group in ('all','unseen','seen'):
    for mode in ('null','shuffle'):
        for k,x in res['B'][mode+'_drop'][group].items():
            assert res['A'][group][k]-res['B'][mode][group][k]==x
    for v in res['CFG'].values():
        assert v['delta_score'][group]==score(v['metrics'][group])-score(res['A'][group])

# Reconcile discrete predictions and per-class metrics with the saved original FP32 logits.
z=load(path('BIG')/'replay_logits.pt')
assert z['weight_sha256']==res['checkpoint_sha256']
for name in ('geom_deco','cd_deco_clean'):
    db=reader.connect(path('CACHE_IN'),name)
    rec=[reader.get_example(db,'val',i) for i,*_ in reader.sample_index(db,'val')]
    db.close()
    y=np.concatenate([v['target_dec'] for v in rec]).astype(np.int64)
    seen=np.repeat([v['seen_murcko'] for v in rec],[len(v['atom']) for v in rec])
    panels={'geom':res['A_GEOM']} if name=='geom_deco' else {key:res['B'][key] for key in ('normal','null','shuffle')}
    for key,panel in panels.items():
        assert z[key].dtype==torch.float32 and z[key].shape==(len(y),6) and torch.isfinite(z[key]).all()
        pred=z[key].argmax(1).numpy()
        for group,mask in [('all',y>=0),('seen',(seen==1)&(y>=0)),('unseen',(seen==0)&(y>=0))]:
            m=panel[group]
            cm=np.bincount(6*y[mask]+pred[mask],minlength=36).reshape(6,6)
            assert m['sites']==cm.sum() and m['nonH']==cm[1:].sum()
            for k,label in enumerate(cfg['labels']):
                v=m['classes'][label]
                tp=int(cm[k,k])
                n=int(cm[k].sum())
                admitted=int(cm[:,k].sum())
                assert v['support']==n and abs(v['f1']-2*tp/max(1,n+admitted))<1e-12
                assert abs(v['precision']-tp/max(1,admitted))<1e-12
                assert abs(v['recall']-tp/max(1,n))<1e-12

cases=rows(r/'physical_200.csv')
assert [(x['id'],x['parent']) for x in cases]==[(x['id'],x['graph']) for x in rows(T/'physical_200.csv')]
assert len(set(x['parent'] for x in cases))==len(cases)==200 and res['C']['seed']==62003
for mode in ('raw','gated'):
    for k,val in res['C'][mode].items():
        if k=='decorated':
            assert val==sum(int(x[mode+'_attached'])>0 for x in cases)
        else:
            assert val==sum(int(x[mode+'_'+k]) for x in cases)
    for x in cases:
        for kind,cut in [('protein',1.5),('intra',1.6)]:
            assert int(x[f'{mode}_{kind}_clash'])==(float(x[f'{mode}_{kind}_min'])<cut)
index=rows(r/'cases/index.csv')
assert len(index)==10 and len(list((r/'cases').glob('*.sdf')))==20
for entry in index:
    for tag in ('prediction','reference'):
        mols=Chem.SDMolSupplier(str(r/'cases'/entry[tag]),removeHs=False)
        assert len(mols)==1 and mols[0] and mols[0].GetProp('pair_id')==entry['id']
        assert np.isfinite(mols[0].GetConformer().GetPositions()).all()
        assert float(entry[tag+'_max_abs_A'])<.001
manifest=r/'ARTIFACTS.sha256'
files={p.relative_to(r).as_posix() for p in r.rglob('*') if p.is_file() and p!=manifest and 'tmp' not in p.relative_to(r).parts}
sealed={}
for line in manifest.read_text().splitlines():
    digest,k=line.split('  ',1)
    assert k in files and k not in sealed and sha(r/k)==digest
    sealed[k]=digest
assert files==set(sealed)
print('Verified gates, training, selected weights, predictions, 200 pairs, 20 SDFs,',len(files),'sealed files.')

