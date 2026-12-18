from audit import *
def verify_job(r):
    assert int((job/'EXIT_CODE').read_text())==int((job/'PHASE1_EXIT_CODE').read_text())==0
    for prefix in ('','PHASE1_'):
        d=read(prefix+'DEVICE.json')
        assert d['physical_index']==4 and d['CUDA_VISIBLE_DEVICES']=='4' and d['visible_count']==1
        assert d['uuid']==os.environ['EXPECTED_GPU_UUID']=='GPU-'+d['pytorch_uuid']
        assert d['dtype']=='float32' and not d['cudnn_tf32'] and not d['matmul_tf32'] and d['tensor_probe']
        assert str(d['pid']) not in (job/(prefix+'PROCESSES_AFTER.csv')).read_text()
    t=read('UNIT_TESTS.json')
    assert t['passed'] and t['frozen_gradients']==0 and min(t['module_gradient_norms'].values())>0
    assert not any(t['dropout_changed_protein']) and np.max(t['mixed_single_bond_template'])<5e-4
    for key in ('SE3_g','SE3_c'):
        assert len(t[key])==3
        for trial in t[key]:
            assert max(trial['fp64_bond_template'])<1e-10 and max(trial['fp32_e2e_bond_template'])<5e-5
    assert len(t['frame_parity'])==3
    for z in t['frame_parity']:
        assert z['graph_exact'] and z['pose_exact'] and max(v for k,v in z.items() if k.startswith('pocket_'))<5e-5
    cfg=read('CONFIG.json')
    assert cfg['tau']==read(old/'CONFIG.json')['tau']
    assert t['inputs']==cfg['inputs']==read('PHASE1_CALIBRATION_32.json')['inputs']
    for name,digest in cfg['inputs'].items():
        assert sha(Path(name))==digest,name
    assert sha(old/'ARTIFACTS.sha256')=='8c90e4d636bfb23bb0a1f369d4acc6644c74888f11c029c5bcb003bbd0b2abb8'
    for line in (old/'ARTIFACTS.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        assert sha(old/name)==digest
    stage=r['stage2']
    assert stage==read('STAGE2.json')
    assert sha(big/'best_linker_c1b.pt')==stage['sha256']==sha(job/'best_linker_c1b.pt')
    hist=r['validation']
    assert hist==read('VALIDATION.json')
    assert [v['step'] for v in hist]==list(range(2000,stage['steps']+1,2000))
    best=-1
    stale=0
    for v in hist:
        assert v['stage']==2 and v['improved']==(v['score']>best)
        if v['improved']:best=v['score'];stale=0
        else:stale+=1
        assert stale<5 or v==hist[-1]
        for ds in ('g','c'):
            for time in ('0.05','0.30'):
                p=v['metrics'][ds][time]
                assert (p['all']['count'],p['unseen']['count'])==((5197,2383) if ds=='c' else (1000,379))
                assert p['all']['count']==p['seen']['count']+p['unseen']['count']==sum(p[s]['count'] for s in ('2-3','4-6','7+'))
        score=v['metrics']['c']['0.05']['unseen']
        assert abs(v['score']-(score['tree']+score['pr_auc']+score['top1'])/3)<1e-12
    assert stage['steps']==20000 or (stage['early_stop'] and stale==5)
    win=max(hist,key=lambda x:x['score'])
    assert win['step']==stage['best_step'] and win['score']==stage['best_score']
    for time in ('0.05','0.30'):
        group=r['comparison'][time]
        assert group['C1b']==r['ablation'][time]['normal']
        for scope,m in win['metrics']['c'][time].items():
            obs=group['C1b'][scope]
            assert obs.keys()==m.keys()
            for k,x in m.items():
                tol=0. if isinstance(x,int) or k in ('tree','f1','top1','top3') else 1.e-6
                if k in ('rms_A','mean_tip_A') and abs(obs[k]-x)>tol:
                    # Preserve and flag discrepancies in dimensional diagnostics.
                    assert any(r0['scope']==scope and r0['t']==time and r0['field']==k
                               and r0['selection']==x and r0['replay']==obs[k] for r0 in r['replay_audit']['differences'])
                else:
                    assert abs(obs[k]-x)<=tol,(time,scope,k,x,obs[k])
        assert r['replay_audit']==read('REPLAY_AUDIT.json')
        assert r['replay_audit']['sha256']==stage['sha256']
        assert str(read('diagnostic_incident/DEVICE.json')['pid']) not in (job/'diagnostic_incident/PROCESSES_AFTER.csv').read_text()
        assert group['C1']==r['reference_ablation'][time]['normal']
        for collection in (group,r['ablation'][time],r['reference_ablation'][time]):
            for g in collection.values():
                assert g['all']['count']==5197 and g['unseen']['count']==2383
        scan=r['thresholds'][time]
        assert len(scan['points'])==13 and scan['peak']==max(scan['points'],key=lambda q:(q['balance'],-abs(q['threshold'])))
        assert next(q['tree'] for q in scan['points'] if q['threshold']==0)==group['C1b']['all']['tree']
    assert r['calibrated_bias']==-r['thresholds']['0.05']['peak']['threshold']
    assert len(r['sampling'])==7+int(r['calibrated_bias']!=0)
    draws=Counter();drops=0
    start_fast=cfg.get('training_acceleration',{}).get('from_step',20001)
    if start_fast<=20000:
        assert read('acceleration/STATUS.json')['full_validation_identical']
        assert read('acceleration/STATUS.json')['benchmark']['passed']
        assert sha(big/'handoff.pt')==cfg['training_acceleration']['checkpoint_sha256']
        assert int((job/'acceleration/JOINED').read_text())==start_fast-1
        assert str(read('acceleration/before_DEVICE.json')['pid']) not in (job/'acceleration/before_PROCESSES_AFTER.csv').read_text()
    paces=[[],[]]
    rng=np.random.default_rng(cfg['seed']+2)
    replay_drop=0
    last=0
    with (big/'training.jsonl').open() as f:
        for step,line in enumerate(f,1):
            a=json.loads(line)
            assert a['stage']==2 and a['step']==step and (1 if step>=start_fast else 2)<=a['microbatches']<=8
            if (step-1)%2000!=0:paces[int(step>=start_fast)].append(a['elapsed']-last)
            last=a['elapsed']
            draws[a['microbatches']]+=1
            assert all(math.isfinite(u) for u in a['loss']+[a['pre_clip']])
            total,edge,direction=a['loss']
            assert abs(total-edge-2*direction)<1.e-5
            assert a['lr']==1.e-6+(1.5e-4-1.e-6)*.5*(1+math.cos(math.pi*(step-1)/19999))
            assert 0<=a['cd_drops']-drops<=7
            drops=a['cd_drops']
            # Data.draw consumes seven CD indices, seven Bernoulli draws,
            # one GEOM uniform and sixteen time-mixture uniforms per step.
            rng.integers(77279,size=7)
            replay_drop+=int(np.count_nonzero(rng.random(7)<.05))
            rng.random(17)
            assert replay_drop==drops
    assert step==stage['steps'] and drops==stage['cd_drops']
    assert stage['observed_pocket_fraction']==(7*step-drops)/(8*step)
    phase1_check()
    for name,v in read('PHASE1_CALIBRATION_32.json')['arms'].items():
        assert r['sampling'][name]==v
    checks=check_panel(r['sampling'])
    for name,p in r['paired'].items():
        a,b=name.split(' minus ')
        if a=='C1b calibrated':
            a,b=next(k for k in checks if k.startswith('C1b_bias_')),'C1b_raw'
        assert p==paired(r['sampling'][a],r['sampling'][b])
    return dict(passed=True,selection_replay_max_delta=r['replay_audit']['max_abs'],
        exact_counts_tree_f1_topk=True,dimensionless_metric_atol=1.e-6,drop_count_replay=True,
        replay_warning=[x for x in r['replay_audit']['differences'] if x['absolute']>1.e-6],
        replay_within_1e_6=r['replay_audit']['max_abs']<=1.e-6,median_step_s=[float(np.median(g)) if g else None for g in paces],steps=step,validation_rounds=len(hist),best_step=win['step'],microbatches=dict(draws),
        pocket_count=step*7-drops,cd_drops=drops,training_log_sha256=sha(big/'training.jsonl'),
        phase1_sha256=cfg['phase1_sha256'],checkpoint_sha256=stage['sha256'],
        original_C1_intact=True,verified_trajectory_counts=checks,job_gpu_pids_released=True)
