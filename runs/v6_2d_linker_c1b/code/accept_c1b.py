"""Only acceptance on verified validation samples. No optimizer, updates, or dataset changes."""
import finetune as ft
from finetune import *
B_CHECKSUM='a76ee789530e4f3cfa327572efb805fba3bbf8cbbad9972be0332d51a20c5d9a'
def main():
    initial=read(JOB/'diagnostic_incident/STATE.json')
    assert initial['stage']==3 and initial['step']==20000 and initial['best_step']==16000
    assert initial['phase']=='stopped' and initial['detail']['failed_phase']=='thresholds'
    assert str(initial['pid']) not in (JOB/'diagnostic_incident/PROCESSES_AFTER.csv').read_text()
    assert read(JOB/'UNIT_TESTS.json')['passed'] and read(JOB/'acceleration/STATUS.json')['full_validation_identical']
    history.extend(read(JOB/'VALIDATION.json'))
    stage=read(JOB/'STAGE2.json')
    win=max(history,key=lambda v:v['score'])
    best=JOB/'best_linker_c1b.pt'
    assert len(history)==10 and stage['best_score']==win['score'] and stage['best_step']==win['step']==16000
    assert sha(best)==sha(BIG/best.name)==stage['sha256']==B_CHECKSUM
    state.update(initial)
    state.update(pid=os.getpid(),restart=now(),training_pid=initial['pid'])
    ft.start-=initial['elapsed_seconds']
    progress('acceptance_input_check')
    files,data,cfg=prepare()
    prior=read(JOB/'PHASE1_CALIBRATION_32.json')
    assert files==prior['inputs']==read(JOB/'CONFIG.json')['inputs']
    assert sha(JOB/'PHASE1_CALIBRATION_32.json')==read(JOB/'CONFIG.json')['phase1_sha256']
    sampler=setup_sampler(data)
    assert sampler.O==BIG/'acceptance' and not torch.cuda.is_initialized()
    dev=setup_gpu()
    enc=encoder(dev)
    progress('acceptance_verified',checkpoint=B_CHECKSUM)
    nets={'C0':baseline(enc.width,dev),'C1':decoder(enc.width,dev,PRETRAIN,2,16000),
          'C1b':decoder(enc.width,dev,best,2,stage['best_step'])}
    for m in nets.values():m.eval().requires_grad_(False)
    evaluator=Validator(data,enc,progress)
    res=dict(stage2=stage,validation=history,**evaluator.diagnose(nets))
    save(JOB/'DIAGNOSTICS.json',res)
    old=read(PREVIOUS/'RESULTS_C1.json')
    res['archived_comparison']={t:{k:rows[k] for k in ['C0','C1']} for t,rows in old['comparison'].items()}
    res['archived_C1_ablation']=old['ablation']
    bias=-float(res['thresholds']['0.05']['peak']['threshold'])
    res['calibrated_bias']=bias
    diffs=[]
    for t in ('0.05','0.30'):
        for scope,a in win['metrics']['c'][t].items():
            b=res['comparison'][t]['C1b'][scope]
            assert a.keys()==b.keys()
            for k,v in a.items():
                if v!=b[k]:diffs.append(dict(t=t,scope=scope,field=k,selection=v,replay=b[k],absolute=abs(v-b[k])))
    res['replay_audit']=dict(differences=diffs,max_abs=max((x['absolute'] for x in diffs),default=0.),
                  selection_step=win['step'],sha256=B_CHECKSUM,training_pid=initial['pid'],eval_pid=os.getpid())
    save(JOB/'DIAGNOSTICS.json',res)
    save(JOB/'REPLAY_AUDIT.json',res['replay_audit'])
    # Selection remains locked to the original evaluation. Validate all
    # integer counts, numerical tolerances and margins offline independently.
    candidates={'C1b_raw':(nets['C1b'],0.,None)}
    if bias!=0.:candidates[f'C1b_bias_{bias:+.2f}']=(nets['C1b'],bias,None)
    arms=prior['arms']
    arms.update(simulate(data,sampler,enc,candidates,progress))
    res.update(sampling=arms,paired=compare_arms(arms),sampler=prior['sampler'])
    if len(candidates)>1:res['paired']['C1b calibrated minus raw']=delta(arms[list(candidates)[1]],arms['C1b_raw'])
    torch.cuda.synchronize()
    res.update(acceptance_peak_GiB=torch.cuda.max_memory_allocated()/2**30,
        wall_seconds=time.monotonic()-ft.start,acceptance_seconds=time.monotonic()-start)
    save(JOB/'RESULTS_C1B.json',res)
    progress('gpu_complete',stage2=stage,bias=bias)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        progress('stopped',failed_phase=state.get('phase'),error=repr(exc))
        traceback.print_exc()
        sys.exit(1)
