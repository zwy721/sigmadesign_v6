"""Independent CPU reconciliation of losses, selection, validation sets and sampler traces."""
from collections import Counter
from pathlib import Path
import hashlib,json,math,sys
job=Path(__file__).resolve().parents[1]
import os
big=Path(os.environ['CACHE_ROOT'])/'v6_2c_linker_c1'
sys.path.insert(0,str(job.parent/'v6_2b_geom_cache/code'))
import reader
def read(f):return json.loads((job/f).read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,s):
    p=job/name
    q=p.with_suffix('.partial');q.write_text(s);q.replace(p)
assert int((job/'EXIT_CODE').read_text())==0 and read('STATE.json')['phase']=='complete'
d=read('RESULTS_C1.json')
cfg=read('CONFIG.json')
tests=read('UNIT_TESTS.json')
assert tests['passed'] and tests['frozen_gradients']==0
for prefix in ['','incident_3d/']:
    device=read(prefix+'DEVICE.json')
    assert device['pytorch_uuid']==device['uuid'][4:] and device['visible_count']==1 and device['physical_index']==4
    assert not device['matmul_tf32'] and not device['cudnn_tf32']
    assert str(device['pid']) not in (job/(prefix+'PROCESSES_AFTER.csv')).read_text()
history=read('VALIDATION.json')
assert history==d['validation']
records=Counter();mb=Counter()
for line in open(big/'training.jsonl'):
    v=json.loads(line);s=v['stage'];records[s]+=1;mb[v['microbatches']]+=1
    spec=cfg['stages'][s-1]
    assert v['step']==records[s] and 2<=v['microbatches']<=8
    expected=spec['end']+(spec['lr']-spec['end'])*.5*(1+math.cos(math.pi*(v['step']-1)/(spec['steps']-1)))
    assert v['lr']==expected
    assert all(math.isfinite(x) for x in v['loss']+[v['pre_clip']])
for spec in cfg['stages']:
    s=spec['stage'];assert records[s]==spec['steps']
    vals=[v for v in history if v['stage']==s]
    assert [r['step'] for r in vals]==list(range(spec['interval'],spec['steps']+1,spec['interval']))
    for r in vals:
        for source in ('g',) if s==1 else ('g','c'):
            for t in ('0.05','0.30'):
                sub=r['metrics'][source][t]
                assert sub['all']['count']==(5197 if source=='c' else 1000)
                assert sub['unseen']['count']==(2383 if source=='c' else 379)
                assert sub['all']['count']==sub['seen']['count']+sub['unseen']['count']
                assert sub['all']['count']==sum(sub[k]['count'] for k in ['2-3','4-6','7+'])
        g=r['metrics'][spec['selection']]['0.05']['unseen']
        assert abs(r['score']-(g['pr_auc']+g['tree']+g['top1'])/3)<1e-10
    best=max(vals,key=lambda v:v['score'])
    assert best['step']==d['stages'][s-1]['best_step']
    assert sha(big/spec['best'])==d['stages'][s-1]['sha256']
assert sha(big/'best_linker_c1.pt')==sha(job/'best_linker_c1.pt')
for t in ('0.05','0.30'):
    assert best['metrics']['c'][t]==d['comparison'][t]['C1']==d['ablation'][t]['normal']
    assert len(d['thresholds'][t]['points'])==13
    for group in (d['comparison'][t],d['ablation'][t]):
        assert all(m['all']['count']==5197 and m['unseen']['count']==2383 for m in group.values())
cache=big.parent/'v6_2b_geom_cache'
db=reader.connect(cache,'cd_linker_bare')
indices={i:(p,n) for i,p,n,w,seen in reader.sample_index(db,'val') if seen==0}
panel=cfg['sampler']['ids']
assert len(panel)==len({indices[i][0] for i in panel})==32
assert set(cfg['validation_ids']['c'])=={v[0] for v in reader.sample_index(db,'val')}
geom=reader.connect(cache,'geom_linker')
assert {v[0] for v in reader.sample_index(geom,'val') if v[-1]==0}<=set(cfg['validation_ids']['g'])
assert len(set(cfg['validation_ids']['g']))==1000
rows=[d['sampling'][name]['rows'] for name in ('C0','C1')]
stats={}
out=Path(d['sampling_recovery']['trajectory_path'])
assert out==big/'sampler_replay'
for name,records0 in zip(('C0','C1'),rows):
    assert [r['id'] for r in records0]==panel
    base=out/('samples_'+name)
    counter=Counter()
    for r in records0:
        i=r['id']
        assert indices[i][1]==r['n'] and r['seed']==14317
        file=f'{i}_14317.json'
        a=read(base/'M2_OPEN_BASE'/file)
        assert a['row']['init']==r['prior']
        assert len(a['steps'])==r['steps']==17
        assert [x['k'] for x in a['steps']]==list(range(17))
        assert all(x['alpha']==0 for x in a['steps'])
        counter['base']+=1
        chosen=a
        if a['row'].get('eligible') and not a['row']['success']:
            b=read(base/'M2_OPEN_W1_SPARSE'/file)
            assert len(b['steps'])==r['W1_steps']==9
            assert [x['k'] for x in b['steps']]==list(range(8,17))
            assert b['steps'][0]['pre']==a['row']['terminal']==b['row']['init']
            assert any(x['alpha']>0 for x in b['steps'])
            counter['W1']+=1
            def dist(row):return math.inf if row.get('min_nonbond_A') is None else row['min_nonbond_A']
            assert r['adopted']==bool(b['row']['complete'] and (b['row']['success'] or dist(b['row'])>dist(a['row'])))
            if r['adopted']:chosen=b;counter['adopted']+=1
        else:assert r['W1_steps']==0 and r['adopted']==0
        for k in ('connected','physical','success'):
            assert r[k]==chosen['row'].get(k,0)
        assert r['topology']==int(r['ref_smiles']==r['output_smiles'])
        counter['main_success']+=a['row']['success']
        counter['success_and_correct_topology']+=r['success']*r['topology']
        for field in ('absolute','collision_ok','ok_overlap','ok_nonbond','ok_protein','ok_target','ok_direction','region_ok'):
            counter['failed_'+field]+=int(not chosen['row'][field])
    stats[name]=counter
for a,b in zip(*rows):
    assert all(a[k]==b[k] for k in ('id','n','prior','ref_smiles','seed'))
paired={}
for k in ('connected','physical','success','topology'):
    paired[k]=dict(C0=sum(x[k] for x in rows[0]),C1=sum(x[k] for x in rows[1]),
        C1_only=sum(a[k]<b[k] for a,b in zip(*rows)),C0_only=sum(a[k]>b[k] for a,b in zip(*rows)))
result=dict(passed=True,training_steps=records,microbatch_counts=mb,cd_pocket_drops=v['cd_drops'],
    validation_rounds=len(history),strict_unseen_cd=2383,strict_unseen_geom=379,paired=paired,
    trajectories=stats,checkpoints_verified=True,sha256_training_log=sha(big/'training.jsonl'),GPU_process_released=True)
save('POSTFLIGHT.json',json.dumps(result,ensure_ascii=False,indent=2)+'\n')
assert d['sampling_recovery']['original_C0_reproduced']==32
d['postflight']=result
save('RESULTS_C1.json',json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print(json.dumps(result,indent=2))
