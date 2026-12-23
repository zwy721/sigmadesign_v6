"""Before export, recompute locked selection, plan counts, main paired intervals, and artifact perimeter."""
from stats5 import *
from fit5 import rate
import ast,subprocess
from xml.etree import ElementTree

def verify():
    check(LOCK.exists() and (W/'complete.json').exists(),'replay not complete')
    safe.PHASE='blind'
    fixed(U1,SHA)
    audit=read('SPLIT_AUDIT.json')
    cfg=read('CONFIG.json')
    dec=read(LOCK)
    fixed(R/'CONFIG.json',dec['config'])
    fixed(MONITOR,dec['curves'])
    fixed(R/'SPLIT_AUDIT.json',cfg['split_sha'])
    check(audit['passed'] and not any(any(v.values()) for v in audit['intersections'].values()),'split')
    check(not any(R.glob('STOP*.json')) and read('GATE0_P5.json')['passed'],'stop/gate')
    fixed(W/'stream.json',audit['sampling']['digest'])
    batches=read(W/'stream.json')
    train=set(read(W/'sets.json')['train'])
    meta=read(W/'graphs.json')
    check(len(batches)==16000 and all(len(b)==8 and set(b)<=train for b in batches),'training roster')
    for i in range(0,len(batches),5):
        lengths=Counter((meta[k]['aa']-4)//3 for b in batches[i:i+5] for k in b)
        check([lengths[j] for j in range(3)]==[10,14,16],'length quotas')
    devices={}
    for arm in ARMS:
        directory=work(arm)
        record=dec['arms'][arm]
        fixed(W/record['file'],record['sha256'])
        vals=read(directory/'curves.json')
        check([r['step'] for r in vals]==STEPS and all(r['FP32'] for r in vals),'schedule')
        check(min(vals[1:],key=lambda r:(r['median'],r['step']))==record['selected'],'selection')
        for r in vals:
            scores=read(directory/f"val_{r['step']}.json")
            check([v['id'] for v in scores]==audit['validation'] and
                   statistics.median(v['rmsd'] for v in scores)==r['median'],'selector median')
        check(record['frozen_head_states']==248,'heads changed')
        progress=torch.load(directory/'progress.pt',map_location='cpu',weights_only=False)
        h=np.asarray(progress['history'])
        check(h.shape==(16000,13) and np.isfinite(h).all() and np.array_equal(h[:,0],np.arange(1,16001)),'training rows')
        check(np.allclose(h[:,1],[rate(i) for i in range(1,16001)]) and set(h[:,10])<={1,2,4,8},'schedule')
        del progress
        for phase in ('gate','train','replay'):
            info=read(directory/f'device_{phase}.json')
            check(info['physical'] in GPUS and info['selftest'] and info['uuid'].endswith(info['runtime_uuid']),'runtime')
            lock=LOCKS/f"gpu_{info['physical']}.lock"
            if lock.exists() and lock.stat().st_size:check(read(lock).get('task')!=R.name,'GPU lock')
        devices[arm]=read(directory/'device_train.json')['physical']
    doc=read('EVAL_P5.json');fixed(LOCK,doc['decision'])
    check(len(doc['rows'])==doc['slots']==expected_size(audit),'trajectory count')
    values={}
    for item in doc['rows']:
        v=dict(zip(doc['columns'],item,strict=True))
        values[v['arm'],v['id'],v['seed']]=v
    check(len(values)==len(doc['rows']),'duplicated slots')
    checked=0
    ci=list(csv.DictReader((R/'PAIRED_CI.csv').open()))
    for panel,stats in doc['summary'].items():
        ids=audit['panels'][panel.removesuffix('_steps')]
        seeds=PEP_SEEDS[:1] if panel.endswith('_steps') else PEP_SEEDS
        pick=np.random.default_rng(642011).integers(len(ids),size=(2000,len(ids)))
        test={}
        for arm,row in stats.items():
            points=[[values[arm,k,j]['rmsd'] for j in seeds] for k in ids]
            check(abs(np.median(points)-row['median'])<1e-9,'median world RMSD')
            test[arm]=np.median(np.asarray(points)[pick],axis=(1,2))
        for r in ci:
            if r['panel']!=panel or r['metric']!='median':continue
            lo,hi=np.percentile(test[r['model']]-test[r['reference']],[2.5,97.5])
            check(abs(float(r['low'])-lo)+abs(float(r['high'])-hi)<1e-9,'bootstrap')
            checked+=1
    check(checked==52,'paired median coverage')
    check(ElementTree.parse(R/'CURVES_P5.svg').getroot().tag.endswith('svg'),'SVG')
    check('LNR' in (R/'REPORT_P5_PEPTIDE_3GPU_ZH.md').read_text(),'report')
    write('VALIDATION.json',dict(passed=True,selection=True,slots=doc['slots'],paired_rows=len(ci),
          checked_median_intervals=checked,world_geometry_recomputed=True,training_gpus=devices,
          official_access=False,steps_per_arm=16000,train_count=len(train),training_examples_per_arm=128000,
          matched_stream_sha256=sha(W/'stream.json'),decision=sha(LOCK),gpu_locks_released=True))
    names=['.gitignore','CONFIG.json','SPLIT_AUDIT.json','GATE0_P5.json','VAL_CURVES.jsonl','TIMING.json','DECISION_LOCK.json',
           'EVAL_P5.json','PAIRED_CI.csv','CURVES_P5.svg','RECOVERY.json','REPORT_P5_PEPTIDE_3GPU_ZH.md','VALIDATION.json']
    names.extend(q['path'] for q in doc['cases'])
    names.extend(str(p.relative_to(R)) for p in (R/'code').iterdir() if p.suffix in ('.py','.sh'))
    for name in names:
        p=R/name
        check(not p.is_symlink() and p.is_file() and 0<p.stat().st_size<1000000 and p.resolve().is_relative_to(R),'file '+name)
        txt=p.read_text()
        check(txt.endswith('\n') and not txt.endswith('\n\n') and all(s==s.rstrip() for s in txt.splitlines()),'whitespace '+name)
        if p.suffix=='.py':ast.parse(txt)
        if p.suffix=='.sh':subprocess.run(['bash','-n',str(p)],check=True)
        if p.suffix=='.json':json.dumps(read(p),allow_nan=False)
    write('ARTIFACTS.sha256',''.join(sha(R/n)+'  '+n+'\n' for n in sorted(names)))
    status('VERIFIED',artifacts=len(names),slots=doc['slots'])

def expected_size(audit):
    return audit['unique_blind']*18+48
if __name__=='__main__':verify()
