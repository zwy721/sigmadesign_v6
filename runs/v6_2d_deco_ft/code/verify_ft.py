"""Read-only CPU verification. Source this run's code/env.sh before running."""
import hashlib
import math
import os
import json
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem
from sklearn.metrics import average_precision_score, f1_score
from sigmadesign6.common import path, read, rows, sha, T
import reader

assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='3'
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
R=path('R')
BIG=path('BIG')
V15=path('V15')
S=read(R/'STATE.json')
cfg=read(R/'CONFIG.json')
res=read(R/'RESULTS.json')
unit=read(R/'UNIT_TESTS.json')
dev=read(R/'DEVICE.json')
assert S['worker_exit']==0 and S['worker_released']
assert dev['index']==3 and dev['device_count']==1 and dev['uuid']=='GPU-'+dev['torch_uuid'].removeprefix('GPU-')
assert dev['device']=='cuda:0' and not dev['matmul_tf32'] and not dev['cudnn_tf32']
assert unit['passed'] and unit['step0_score_diff']==0 and unit['all_cd_metrics_equal']
assert all(u['frozen_gradients']==u['chiral_nonzero']==0 for u in unit['arms'].values())
for k,h in cfg['inputs'].items():
    assert sha(Path(k))==h,k
for name,h in cfg['code'].items():
    assert sha(R/'code'/name)==h,name
assert cfg['B_sha256']==sha(V15/'best_decoration_v15.pt')
assert read(R/'val_B_00000.json')['cd']==read(V15/'val_34000.json')['cd']
assert cfg['cd_counts']==read(T/'SPLIT_AUDIT.json')['train']['labels']
counts=np.array(cfg['cd_counts'])
assert np.minimum(6.,np.sqrt(counts[0]/counts)).astype('f4').tolist()==cfg['weights']

dbs={name:reader.connect(path('CACHE_IN'),name) for name in ('cd_deco_clean','geom_deco')}
tr=reader.sample_index(dbs['cd_deco_clean'],'train')
ids=np.array([r[0] for r in tr])
assert len(ids)==84662
n=res['paired_steps']


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def score(m):
    return (m['pr_auc']+m['macro_f1'])/2


def check_stream(arm):
    spec=cfg['arms'][arm]
    order,drop,jit=[np.random.default_rng(cfg['seed']+i) for i in range(3)]
    digest=hashlib.sha256()
    dropped=0
    with (R/f'train_{arm}.jsonl').open() as stream:
        for i,line in enumerate(stream,1):
            row=json.loads(line)
            assert i==row['step'] and np.isfinite([row[k] for k in ('loss','grad','nll','lr')]).all()
            assert row['ids']==order.choice(ids,12,replace=False).tolist()
            assert row['drop']==(drop.random(12)<.05).tolist()
            dropped+=sum(row['drop'])
            for t in row['t']:
                x=.01
                if jit.random()<.5:
                    x=jit.uniform(.005,.05)
                    jit.normal(size=6)
                assert float(np.float32(x))==t
            lr=1e-6+(spec['lr']-1e-6)*(1+math.cos(math.pi*(i-1)/(spec['steps']-1)))/2
            assert abs(lr-row['lr'])<1e-14
            digest.update(bytes.fromhex(row['pose_sha256']))
            if i==n:
                prefix=digest.hexdigest()
    assert i==res['arms'][arm]['trained_steps']==S['arms'][arm]['step']
    assert digest.hexdigest()==S['arms'][arm]['stream_sha256']
    assert dropped==S['arms'][arm]['dropped']
    last=load(BIG/f'latest_{arm}.pt')
    assert last['step']==i and last['rng']==[x.bit_generator.state for x in [order,drop,jit]]
    best=-1.
    stale=0
    for step in range(spec['every'],i+1,spec['every']):
        val=read(R/f'val_{arm}_{step:05d}.json')
        assert val['score']==score(val['cd']['unseen'])
        if val['score']>best:
            best,selected,stale=val['score'],val,0
        else:
            stale+=1
        if arm=='B' and step<i:
            assert stale<4
    assert i==spec['steps'] or (arm=='B' and stale==4)
    dest=R/spec['file']
    assert sha(dest)==sha(BIG/spec['file'])==res['arms'][arm]['sha256']
    ck=load(dest)
    assert ck['arm']==arm and ck['metrics']==selected and ck['score']==res['arms'][arm]['best_score']
    assert ck['config_sha256']==sha(R/'CONFIG.json')
    assert all(torch.isfinite(t).all() for t in ck['decoder'].values())
    for k,m in selected['cd'].items():
        assert res['CD'][arm][k]==m
    print(arm,i,'steps,',dropped,'drops, best',ck['step'],best)
    return prefix


assert check_stream('A')==check_stream('B')
assert res['winner']==max('AB',key=lambda a:res['arms'][a]['best_score'])
print('identical pairing and pose hashes for',n,'steps')

for name,db in dbs.items():
    val=[reader.get_example(db,'val',i) for i,*_ in reader.sample_index(db,'val')]
    db.close()
    y=np.concatenate([r['target_dec'] for r in val]).astype(np.int64)
    seen=np.repeat([r['seen_murcko'] for r in val],[len(r['atom']) for r in val])
    valid=y>=0
    masks=dict(all=valid,seen=valid&(seen==1),unseen=valid&(seen==0))
    if name=='cd_deco_clean':
        assert not {r['parent'] for r in val}&{r[1] for r in tr}
        sp3=np.concatenate([r['x'][r['atom'],3]==3 for r in val])
        nb=np.array([len(v) for r in val for v in r['neighbors']])
        masks.update(sp2=valid&~sp3,sp3_2=valid&sp3&(nb==2),sp3_3=valid&sp3&(nb==3))
        masks['unseen_sp3_3']=masks['sp3_3']&masks['unseen']
        modes=['normal','null','shuffle']
    else:
        modes=['geom']
    for mode in modes:
        for arm in 'AB':
            z=load(BIG/f'{mode}_{arm}.pt')
            assert z.dtype==torch.float32 and torch.isfinite(z).all()
            assert z.shape==(len(y),6)
            table=(res['GEOM'][arm] if mode=='geom' else res['CD'][arm] if mode=='normal' else res['ablation'][arm][mode])
            pred=z.argmax(1).numpy()
            p=1-z.softmax(-1)[:,0].numpy()
            for k,m in table.items():
                mask=masks[k]
                assert m['sites']==int(mask.sum())
                assert abs(average_precision_score(y[mask]>0,p[mask])-m['pr_auc'])<1e-5
                assert abs(f1_score(y[mask],pred[mask],labels=np.arange(6),average='macro',zero_division=0)-m['macro_f1'])<1e-12


def difference(d,b,a):
    for k,v in d.items():
        if isinstance(v,dict):
            difference(v,b[k],a[k])
        else:
            assert v==b[k]-a[k]


for name in ['CD','GEOM','ablation']:
    difference(res['delta_B_minus_A'][name],res[name]['B'],res[name]['A'])
for arm in 'AB':
    paired=rows(R/f'physical_200_{arm}.csv')
    assert len(paired)==len({x['parent'] for x in paired})==200
    assert [(x['id'],x['parent']) for x in paired]==[(x['id'],x['graph']) for x in rows(T/'physical_200.csv')]
    for mode in ['raw','gated']:
        for k in ('valid','protein_clash','intra_clash','attached','fallbacks'):
            assert sum(int(x[mode+'_'+k]) for x in paired)==res['C'][arm][mode][k]
    assert res['C'][arm]['sdf_readback']==(20 if res['winner']==arm else 0)
cases=rows(R/'cases/index.csv')
assert len(cases)==10 and len(list((R/'cases').glob('*.sdf')))==20
for x in cases:
    for name in ('prediction','reference'):
        mol,=list(Chem.SDMolSupplier(str(R/'cases'/x[name]),removeHs=False))
        assert mol and mol.GetProp('pair_id')==x['id'] and float(x[name+'_max_abs_A'])<.001
manifest=R/'ARTIFACTS.sha256'
files={p.relative_to(R).as_posix() for p in R.rglob('*') if p.is_file() and p!=manifest and 'tmp' not in p.relative_to(R).parts}
for line in manifest.read_text().splitlines():
    h,k=line.split('  ',1)
    assert sha(R/k)==h,k
    files.remove(k)
assert not files
print('Models, training, splits, scores, deltas, 200 pairs per arm, 20 SDFs and manifest verified.')
