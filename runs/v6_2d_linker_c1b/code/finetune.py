"""Protected Stage 2 fine-tune and held-out validation of C1b."""
from metrics_c1b import *
from parity import parity
import torch.nn.utils

specs=[dict(stage=2,steps=20000,lr=1.5e-4,end=1e-6,interval=2000,patience=5,geom=1,cd=7,drop=.05,
            best='best_linker_c1b.pt',selection='c')]
start=time.monotonic()
state=dict(started=now(),pid=os.getpid(),stage=0,step=0,device='cuda:0',uuid=lock_gpu.TARGET,cache=str(BIG))
history=[]
tests={'passed':False}

def progress(phase,**extra):
    state.update(updated=now(),elapsed_seconds=round(time.monotonic()-start,1),phase=phase,detail=extra)
    save(JOB/'STATE.json',state)
    status=[f"# C1b 运行进度",f"\n{state['updated']}　{phase}　阶段 {state['stage']}　步数 {state['step']} / {state.get('total_steps',0)}",
            f"\n物理 GPU 4，PID {state['pid']}，累计 {state['elapsed_seconds']/3600:.2f} 小时。",'',
            json.dumps(extra,ensure_ascii=False,allow_nan=False),'',
            '|阶段|步数|验证集|t|分组|PR-AUC|F1|整树|Top-1|Top-3|端头均值 Å|综合分|',
            '|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in history:
        for key,times in v['metrics'].items():
            for ts,groups in times.items():
                for sub in ('all','seen','unseen'):
                    m=groups[sub]
                    status.append(f"|{v['stage']}|{v['step']}|{'GEOM' if key=='g' else 'CD'}|{ts}|{sub}|{m['pr_auc']:.4f}|{m['f1']:.4f}|{m['tree']:.2%}|{m['top1']:.2%}|{m['top3']:.2%}|{m['mean_tip_A']:.4f}|{m['score']:.5f}|")
    save(JOB/'LIVE_PROGRESS.md','\n'.join(status)+'\n')
    print(json.dumps(state,ensure_ascii=False,allow_nan=False),flush=True)

def weights(p,record):
    tmp=p.with_suffix('.partial')
    torch.save(record,tmp)
    tmp.replace(p)
def train(data,enc,net,evaluator,spec,temps):
    stage=spec['stage'];steps=spec['steps']
    assert tests['passed'] and read(JOB/'UNIT_TESTS.json')['passed']
    assert stage==2 and spec['geom']==1 and spec['drop']==.05
    state.update(stage=stage,step=0,total_steps=steps,best_step=None,best_score=None,patience_used=0)
    progress('training',initial=sha(STAGE1))
    rng=np.random.default_rng(SEED+stage)
    torch.manual_seed(SEED+stage)
    opt=torch.optim.AdamW(net.parameters(),lr=spec['lr'],weight_decay=1e-4,fused=True)
    start_step=time.monotonic()
    best=-1.;stale=0;net.train()
    rolling=[];drops=0
    for step in range(1,steps+1):
        lr=spec['end']+(spec['lr']-spec['end'])*.5*(1+math.cos(math.pi*(step-1)/(steps-1)))
        for pg in opt.param_groups:pg['lr']=lr
        draws=data.draw(stage,rng)
        assert len(draws)==8 and sum(k=='c' for k,_,_ in draws)==spec['cd']
        drops+=sum(k=='c' and drop for k,_,drop in draws)
        xs=[data.example(k,'train',i) for k,i,_ in draws]
        u=rng.random(8)
        ts=torch.tensor(rng.uniform(np.where(u<.5,.01,np.where(u<.85,.25,.70)),
                                     np.where(u<.5,.25,np.where(u<.85,.70,1.))),dtype=torch.float32)
        obs=build(data,xs,noise(enc,xs,ts),[drop for _,_,drop in draws])
        opt.zero_grad(set_to_none=True)
        vals=[]
        for s in packs(xs):
            pred=outputs(net,obs[s],encode(enc,obs[s]),xs[s])
            losses=objective(pred,xs[s],temps)
            (losses[:,0].sum()/8.).backward()
            vals.append(losses.detach())
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            check=[p for p in net.parameters()]+[v for s in opt.state.values() for v in s.values() if torch.is_tensor(v)]
            assert all(v.dtype==torch.float32 for v in check)
            finite(torch.stack(torch._foreach_norm(check)), 'AdamW state/parameters')
            avg=torch.cat(vals).mean(0).cpu().tolist()
        state['step']=step
        rolling.append(avg)
        log=dict(stage=stage,step=step,lr=lr,loss=avg,pre_clip=float(norm),microbatches=len(vals),cd_drops=drops,
                 elapsed=round(time.monotonic()-start_step,3))
        with (BIG/'training.jsonl').open('a') as f:print(json.dumps(log,allow_nan=False),file=f)
        if step<=3 or step%50==0:
            progress('training',lr=lr,loss=np.mean(rolling,axis=0).tolist(),pre_clip=float(norm),cd_drops=drops,
                     wall_s_per_step=round(log['elapsed']/step,4),peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3))
            rolling.clear()
        if step%spec['interval']==0:
            metrics={k:evaluator.metrics(net,k) for k in ('c','g')}
            score=metrics[spec['selection']]['0.05']['unseen']['score']
            assert math.isfinite(score)
            improved=score>best
            if improved:
                best=score;stale=0
                weights(BIG/spec['best'],dict(stage=stage,step=step,score=score,decoder=net.state_dict()))
                state.update(best_step=step,best_score=best)
            else:stale+=1
            state.update(patience_used=stale)
            history.append(dict(stage=stage,step=step,score=score,improved=improved,metrics=metrics))
            save(JOB/'VALIDATION.json',history)
            progress('validated',score=score,improved=improved)
            net.train()
        if step%1000==0:
            weights(BIG/f'stage{stage}_latest.pt',dict(stage=stage,step=step,best=best,stale=stale,
                    decoder=net.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,
                    cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
        if spec['patience'] and stale>=spec['patience']:break
    return dict(observed_pocket_fraction=(7*step-drops)/(8*step),steps=step,best_step=state['best_step'],best_score=best,early_stop=step<steps,cd_drops=drops,
                seconds=time.monotonic()-start_step,weights=str(BIG/spec['best']),sha256=sha(BIG/spec['best']))

def main():
    state0=read(JOB/'STATE.json')
    if state0['phase']!='phase1_complete':
        assert state0==read(JOB/'frame_incident/STATE.json') and state0['step']==0
        assert state0['detail']['failed_phase']=='hard_gates' and not (BIG/'training.jsonl').exists()
    prior=read(JOB/'PHASE1_CALIBRATION_32.json')
    assert len(prior['arms'])==6 and int((JOB/'PHASE1_EXIT_CODE').read_text())==0
    state.update(stage=2)
    progress('verify_inputs')
    save(JOB/'UNIT_TESTS.json',tests)
    files,data,cfg=prepare()
    assert prior['inputs']==files and prior['sampler']==cfg['sampler']
    tests['inputs']=files
    cfg.update(inputs=files,stages=specs,initialization=str(STAGE1),initial_step=21000,
        objective='mean molecules: (CE_pos + CE_neg)/2 over nonempty classes + 2.0 * mean SoftTarget CE; no hard negatives',
        loss_log=['total','edge','direction'],pocket_fraction_expected=7*.95/8,temperature_source='v6_2c train-only calibration',
        geometry='native forward_marginal(T0/SCALE,R0,t_frag); unmodified v5 pocket axes when present, noisy ligand frame otherwise',
        calibration='CD val all t=0.05, maximize harmonic mean of OPEN connectivity and precision of selected edges on [-2,1] step .25, tie nearest zero; constant bias=-threshold',
        frame_rng='v5 per-graph init_edge_rot_mat, seed from fixed seed, source, row id, time. Shared across modes. Packed message passing.',
        comparisons='C0, C1 and C1b on identical validation poses and frozen states in native pocket coordinates',
        phase1_sha256=sha(JOB/'PHASE1_CALIBRATION_32.json'))
    save(JOB/'CONFIG.json',cfg)
    sampler=setup_sampler(data)
    assert sampler.O in (BIG/'decision',BIG/'decision_recheck') and not torch.cuda.is_initialized()
    progress('gpu_preflight')
    dev=setup_gpu()
    enc=encoder(dev)
    net=decoder(enc.width,dev,STAGE1,1,21000)
    assert sum(p.numel() for p in net.parameters())==cfg['parameters']
    progress('frame_parity')
    parity(data,sampler,enc,net,tests)
    progress('hard_gates')
    torch.manual_seed(SEED)
    gate(data,enc,net,cfg['tau'],tests)
    assert all(torch.equal(net.state_dict()[k].cpu(),v) for k,v in torch.load(STAGE1,map_location='cpu',weights_only=True)['decoder'].items())
    evaluator=Validator(data,enc,progress)
    stage=train(data,enc,net,evaluator,specs[0],cfg['tau'])
    save(JOB/'STAGE2.json',stage)
    state.update(stage=3)
    progress('diagnose')
    best=BIG/specs[0]['best']
    if best.stat().st_size<25000000:
        shutil.copyfile(best,JOB/best.name)
        assert sha(JOB/best.name)==stage['sha256']
    nets={'C0':baseline(enc.width,dev),'C1':decoder(enc.width,dev,PRETRAIN,2,16000),
          'C1b':decoder(enc.width,dev,best,2,stage['best_step'])}
    for m in nets.values(): m.eval().requires_grad_(False)
    res=dict(stage2=stage,validation=history,**evaluator.diagnose(nets))
    win=max(history,key=lambda v:v['score'])
    for t in ('0.05','0.30'):
        assert win['metrics']['c'][t]==res['comparison'][t]['C1b']
    old=read(PREVIOUS/'RESULTS_C1.json')
    res['archived_comparison']={t:{k:rows[k] for k in ['C0','C1']} for t,rows in old['comparison'].items()}
    res['archived_C1_ablation']=old['ablation']
    bias=-float(res['thresholds']['0.05']['peak']['threshold'])
    res['calibrated_bias']=bias
    save(JOB/'DIAGNOSTICS.json',res)
    candidates={'C1b_raw':(nets['C1b'],0.,None)}
    if bias!=0.:candidates[f'C1b_bias_{bias:+.2f}']=(nets['C1b'],bias,None)
    arms=prior['arms']
    arms.update(simulate(data,sampler,enc,candidates,progress))
    res.update(sampling=arms,paired=compare_arms(arms),sampler=prior['sampler'])
    if len(candidates)>1:
        res['paired']['C1b calibrated minus raw']=delta(arms[list(candidates)[1]],arms['C1b_raw'])
    torch.cuda.synchronize()
    res.update(peak_GiB=torch.cuda.max_memory_allocated()/2**30,wall_seconds=time.monotonic()-start)
    save(JOB/'RESULTS_C1B.json',res)
    progress('gpu_complete',stage2=stage,bias=bias)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if not tests['passed']:
            tests.update(error=repr(exc),traceback=traceback.format_exc())
            save(JOB/'UNIT_TESTS.json',tests)
        progress('stopped',failed_phase=state.get('phase'),error=repr(exc))
        traceback.print_exc()
        sys.exit(1)
