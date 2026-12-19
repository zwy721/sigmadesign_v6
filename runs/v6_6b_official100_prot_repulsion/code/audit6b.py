"""Reconcile all slots, Vina provenance, case files, statistical tables and protected files."""
from common6b import *
import numpy as np
from xml.etree import ElementTree as ET
def audit():
    assert not (R/'STOP.json').exists()
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    lock=read('INPUT_LOCK.json')
    assert lock['pinned']==checks() and lock['archive_sha']==check_tasks()
    assert all(sha(R/'code'/n)==h for n,h in lock['gpu_source'].items())
    assert config()==read('CONFIG.json')
    assert read('UNIT_TESTS.json')['passed'] and read('SCORE_REGRESSION.json')['max_abs']==0
    after=read('FROZEN_AFTER.json')
    assert after['verified'] and after['training_steps']==0 and all(z['after']==z['before'] for z in after['shards'])
    assert all(sha(R/k)==h for k,h in after['jobs'].items())
    force=read('FORCE_CHECK.json')
    assert force['steps_sha']==sha(R/'FORCE_STEPS.csv.gz') and force['tasks_sha']==sha(R/'TASKS.jsonl')
    with gzip.open(R/'FORCE_STEPS.csv.gz','rt') as f:
        steps=list(csv.DictReader(f))
        assert len(steps)==force['totals']['steps']==9*force['totals']['triggered']
        assert all(float(t['dT_bound_A'])<=.2 and float(t['dR_bound_rad'])<=.12 and float(t['prot_dummy_force'])==0 for t in steps)
    tasks=lines(R/'TASKS.jsonl');assert len(tasks)==3000
    scores=lines(R/'VINA_DETAILS.jsonl.gz')
    m=read('SCORING.json');ctrl=m['audit']
    for k,n in [('world','GENERATED_WORLD.sdf.gz'),('optimized','VINA_MIN_WORLD.sdf.gz'),('details','VINA_DETAILS.jsonl.gz'),('molecules','MOLECULES.jsonl')]:
        assert sha(R/n)==ctrl[k]
    p=read('SCORE_PLAN.json')
    for i,k in p['dock']:
        d=BIG/'eval/scoring'/f'P{i:03}'
        raw=read(d/(k+'.dock.json'))
        if raw['status']=='OK':
            assert sha(d/(k+'.poses.pdbqt'))==raw['pose_sha'] and sha(d/(k+'.pdbqt'))==raw['input_sha']
    assert len(set(map(tuple,p['dock'])))==p['unique_global']
    for i,x in read('VINA_INPUTS.json')['boxes'].items():
        d=EXT/'scoring'/f'P{int(i):03}'
        assert sha(d/'result.json')==x['local_archive_sha']
        if i!='24':assert sha(d/'receptor.pdbqt')==x['receptor_sha']
    assert sum(x['method']=='native' and x['dock'] is not None for x in scores)==99
    assert all(q[k] is None for q in scores for k in ('score','min','dock') if q['id']==24)
    assert len({(x['method'],x['id'],x['seed']) for x in tasks})==3000
    assert all(t['output']['status'] in ('success','fail_assembly','fail_decoration','fail_final') for t in tasks)
    assert all(not t['output']['raw']['success'] or t['output']['success'] for t in tasks)
    for pn,g in m['groups'].items():
        ids=g['ids'];n=len(ids)
        for a,summary in g['arms'].items():
            sub=[x for x in tasks if x['method']==a and x['id'] in ids]
            c=summary['counts']
            assert len(sub)==10*n
            for k in ['success','strict','connected','physical','trigger','adopt']:
                assert sum(x['output'][k] for x in sub)==c[k]
            for k,pre in [('success','pass'),('strict','strict_pass')]:
                for b in (3,10):
                    assert len({x['id'] for x in sub if x['seed'] in SEEDS[:b] and x['output'][k]})==c[pre+str(b)]
            eligible=[x for x in scores if x['method']==a and x['id'] in ids and x['kind']=='full']
            assert len(eligible)==c['success']
            for metric in ('score','min','dock'):
                vs=[x[metric] for x in eligible if x[metric] is not None]
                assert np.isfinite(vs).all()
                out=summary['metrics'][metric]
                assert len(vs)==out['n'] and abs(np.mean(vs)-out['mean'])<1e-10
    with (R/'PAIRED_CI.csv').open() as f:cis=list(csv.DictReader(f))
    assert m['ci_sha256']==sha(R/'PAIRED_CI.csv')
    for x in cis:
        if x['delta']:
            assert math.isclose(float(x['right'])-float(x['left']),float(x['delta']),abs_tol=1e-10)
            assert 0<int(x['draws'])<=2000 and float(x['low'])<=float(x['high'])
    assert len({(x['panel'],x['contrast'],x['scope']) for x in cis})==18
    # Independently resample the common fixed-seed Score differences by
    # explicit ID indexing, without the v6-5 frequency-matrix implementation.
    by_slot={(x['method'],x['slot']):x['score'] for x in scores if x['kind']=='full' and x['score'] is not None}
    for panel,v in m['groups'].items():
        ids=v['ids'];n=len(ids)
        indices=np.random.default_rng(642011).integers(0,n,size=(2000,n))
        for a,b in [('Base',D0),('Base',D2),(D0,D2)]:
            diff=np.full((n,10),np.nan)
            for ix,i in enumerate(ids):
                for j in range(i*10,i*10+10):
                    if (a,j) in by_slot and (b,j) in by_slot:diff[ix,j%10]=by_slot[b,j]-by_slot[a,j]
            est=np.nanmean(diff[indices],axis=(1,2))
            row,=[u for u in cis if u['panel']==panel and u['contrast']==b+' - '+a and u['scope']=='matched' and u['metric']=='score' and u['estimate']=='mean']
            assert np.allclose([np.nanmean(diff),*np.quantile(est,[.025,.975])],[float(row[k]) for k in ['delta','low','high']],atol=1e-10,rtol=0.)
    incident=R/'incident_stats_json_keys/INCIDENT.json'
    if incident.exists():
        assert all(sha(R/name)==h for name,h in read(incident)['inputs'].items())
    index=read('CASE_INDEX.json')
    assert len(list((R/'cases').rglob('*.sdf')))==index['files']==20 and index['max_error_A']<1.e-4
    for row in index['groups']:
        d=R/row['folder']
        for key,v in read(d/'metrics.json')['files'].items():
            assert sha(d/(key+'.sdf'))==v['sha256'] and v['max_error_A']<1.e-4
    worlds={}
    for name in ['GENERATED_WORLD.sdf.gz','VINA_MIN_WORLD.sdf.gz']:
        with gzip.open(R/name,'rt') as f:worlds[name]=sum(l.strip()=='$$$$' for l in f)
    assert worlds['GENERATED_WORLD.sdf.gz']==sum(q['method'] in (D0,D2) for q in scores)
    assert worlds['VINA_MIN_WORLD.sdf.gz']==sum(q['method'] in (D0,D2) and q['min'] is not None for q in scores)
    report=R/'REPORT_V6_6B_OFFICIAL100_ZH.md'
    ET.parse(R/'PAIRED_EFFECTS.svg')
    assert report.is_file() and all((R/k).is_file() for k in ['INPUT_LOCK.json','CONFIG.json','SCORING.json','STAGE0_BASE_DIAGNOSIS.json','DEVICE.json'])
    hist=history();write('HISTORY_AFTER.json',hist)
    assert hist==read('HISTORY_BEFORE.json')
    print('All checks passed',len(cis),'intervals',flush=True)
    state('归档','已核验全部槽位、配对统计、评分、案例、历史目录及冻结权重','COMPLETED')
    write('FINAL_AUDIT.json',dict(status='COMPLETED',training_updates=0,history_same=True,
        history_method='file path, inode, mode, size and nanosecond mtime under V5, sigmadesign6 and all previous runs excluding .git. Input manifests, weights and main archives also checked bytewise.',
        pinned=len(lock['pinned']),rechecked_archives=len(lock['archive_sha']),main=1000,paired_slots=1000,records=len(tasks),
        score_records=len(scores),unique_new_global=p['unique_global'],world_sdf_records=worlds,ci_rows=len(cis),test_dev_used=False,
        case_sdf=20,case_max_error_A=index['max_error_A'],report_sha=sha(report),frozen_unchanged=True,base_tables_reproduced=m['valid_base_panels_match'],
        independent_paired_score_CI=9))
    keep=[]
    for top in R.iterdir():
        if top.name in ('tmp','ARTIFACTS.sha256') or top.name in after['jobs']:continue
        keep.extend([top] if top.is_file() else [z for z in top.rglob('*') if z.is_file()])
    assert all(f.suffix not in ('.pt','.rdmol','.pyc','.sqlite') for f in keep)
    write('ARTIFACTS.sha256',''.join(f'{sha(p)}  ./{p.relative_to(R)}\n' for p in sorted(keep)))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=R,check=True)
if __name__=='__main__':stop('终验',audit)
