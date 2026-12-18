"""Same Stage 2 optimizer, larger guarded microbatches and ordered CPU prefetch.
A/B test while original job runs. Only switch at a subsequently published checkpoint.
"""
import os,signal,time,sys,shutil,traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import finetune as ft
from finetune import *
import runtime_c1b
OWNER=int(os.environ['C1B_HANDOFF_PID'])
ACC=JOB/'acceleration'
LATEST=BIG/'stage2_latest.pt'
LOG=BIG/'training.jsonl'
FIXED=BIG/'handoff.pt'
def owner():
    proc=Path('/proc')/str(OWNER)
    args=(proc/'cmdline').read_bytes().split(b'\0')
    assert args[-2]==str(JOB/'code/finetune.py').encode()
    assert proc.stat().st_uid==os.getuid()
    assert read(JOB/'DEVICE.json')['pid']==OWNER
    assert b'CUDA_VISIBLE_DEVICES=4' in (proc/'environ').read_bytes().split(b'\0')
    s=read(JOB/'STATE.json')
    assert s['pid']==OWNER and s['stage']==2 and s['phase']!='stopped'
    return s

def wide(xs):
    start=n=options=0
    for j,x in enumerate(xs):
        if j>start and (j-start>=8 or n+x.r['n']>64 or options+x.l.total>480000):
            yield slice(start,j)
            start=j;n=options=0
        n+=x.r['n'];options+=x.l.total
    yield slice(start,len(xs))

def joint(net,obs,h,xs):
    # Keep the per-molecule self/cross attention mask. Score the disjoint
    # union of actual candidates in fewer MLP calls. No cross-sample edges.
    cc=net(obs,h)
    z=torch.cat([c.z for c in cc])
    c=NS(z=z,pos=torch.cat([c.pos for c in cc]),unit=torch.cat([c.unit for c in cc]),
         tips=torch.cat([c.tips for c in cc]),candidate_h=torch.cat([c.candidate_h for c in cc]))
    bonds=[];opts=[];rbf=[];sizes=[];ns=nt=0
    for ci,x in zip(cc,xs,strict=True):
        p=x.l.pairs
        bonds.append(p+ns)
        a,b=p.to(z.device).T
        rbf.append(ci.geometry[a,b])
        lengths=[len(x.l.options[i]) for i in x.refs]
        sels=torch.cat([x.l.options[i] for i in x.refs])
        a=p[torch.from_numpy(np.repeat(x.refs,lengths))]
        opts.append(torch.cat((a,sels),1)+torch.tensor([ns,ns,nt,nt,0]))
        sizes.append(lengths)
        ns+=len(ci.z);nt+=len(ci.tips)
    a,b=torch.cat(bonds).to(z.device).T
    dist=torch.cat(rbf)
    # Geometry here consists of symmetric distance, same-fragment and
    # directed residual channels. Keep both orientations exactly.
    reverse=torch.cat([ci.geometry[uv[:,1],uv[:,0]] for ci,uv in
                       zip(cc,[x.l.pairs.to(z.device) for x in xs],strict=True)])
    p1=net.bond_head(torch.cat((z[a],z[b],dist),1))
    p2=net.bond_head(torch.cat((z[b],z[a],reverse),1))
    scores=((p1+p2)*.5)[:,:2]
    dirs=[]
    for block in torch.cat(opts).to(z.device).split(2048):
        a,b,i,j,k=block.T
        dirs.append(.5*(net._template_score(c,a,b,i,j,k)+net._template_score(c,b,a,j,i,k)))
    d=torch.cat(dirs)
    finite(torch.cat((scores.flatten(),d)),'packed logits')
    return [(v,u.split(s)) for v,u,s in zip(scores.split(list(map(len,bonds))),
             d.split([sum(s) for s in sizes]),sizes,strict=True)]

def batch_spec(data,rng):
    draws=data.draw(2,rng)
    u=rng.random(8)
    ts=torch.tensor(rng.uniform(np.where(u<.5,.01,np.where(u<.85,.25,.70)),
                          np.where(u<.5,.25,np.where(u<.85,.70,1.))),dtype=torch.float32)
    assert len(draws)==8 and sum(k=='c' for k,_,_ in draws)==7
    return draws,ts,rng.bit_generator.state

def fetch(data,entry):
    draws,t,after=entry
    xs=[data.example(k,'train',i) for k,i,_ in draws]
    pg=[None if drop else data.pocket(x.r['pocket_sha256'])['graph'] for x,(_,_,drop) in zip(xs,draws)]
    return xs,pg,draws,t,after
def prefetch(worker,data,rng,n):
    # Producer owns separate read-only sqlite connections. The lookahead
    # generator never advances the checkpoint RNG past the consumed draw.
    with ThreadPoolExecutor(max_workers=1) as q:
        wd=q.submit(Data).result() if worker is None else worker
        advance=copy.deepcopy(rng)
        future=q.submit(fetch,wd,batch_spec(data,advance))
        for j in range(n):
            item=future.result()
            if j+1<n:future=q.submit(fetch,wd,batch_spec(data,advance))
            rng.bit_generator.state=item[-1]
            yield item

def compute(net,enc,item,temps,fast,compare=False):
    xs,pg,draws,times,_=item
    poses=noise(enc,xs,times)
    obs=[frame(observe(x,*pose,p,drop)) for x,pose,p,(_,_,drop) in zip(xs,poses,pg,draws,strict=True)]
    vals=[];scores=[]
    for s in (wide(xs) if fast else packs(xs)):
        pred=(joint if fast else outputs)(net,obs[s],encode(enc,obs[s]),xs[s])
        losses=objective(pred,xs[s],temps)
        (losses[:,0].sum()/8.).backward()
        vals.append(losses.detach())
        if compare:
            scores.extend([torch.cat([b.detach().flatten(),*(v.detach() for v in seq)]) for b,seq in pred])
    return vals,scores

def probe(data,enc,net,temps,ck):
    # Probe uses train data only. Validation remains on the original code.
    net.train()
    def init():
        rng=np.random.default_rng()
        rng.bit_generator.state=ck['rng']
        torch.set_rng_state(ck['cpu']);torch.cuda.set_rng_state(ck['gpu'])
        return rng
    def check(fast):
        rng=init()
        snaps=[]
        for _ in range(4):
            net.zero_grad(set_to_none=True)
            item=fetch(data,batch_spec(data,rng))
            vals,scores=compute(net,enc,item,temps,fast,True)
            grad=finite(torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]),'probe gradient')
            snaps.append((torch.cat(scores),torch.cat(vals),grad))
        return snaps
    a,b=check(False),check(True)
    integrity=[]
    for (u,v,w),(i,j,k) in zip(a,b,strict=True):
        integrity.append(dict(logit=float((u-i).abs().max()),loss=float((v-j).abs().max()),
            relative_gradient=float((w-k).norm()/w.norm())))
    def bench(fast):
        rng=init()
        seq=(prefetch(None,data,rng,14) if fast else (fetch(data,batch_spec(data,rng)) for _ in range(14)))
        ts=[]
        for index,item in enumerate(seq):
            net.zero_grad(set_to_none=True)
            vals,_=compute(net,enc,item,temps,fast)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            torch.cuda.synchronize()
            ts.append(time.monotonic())
        return (ts[-1]-ts[1])/12
    before=bench(False)
    after=bench(True)
    net.zero_grad(set_to_none=True)
    return dict(controls=integrity,old_s=before,new_s=after,relative_saving=1.-after/before,
        passed=all(row['logit']<.0005 and row['loss']<.0005 and row['relative_gradient']<.001 for row in integrity),
        peak_GiB=torch.cuda.max_memory_allocated()/2**30)
def load(path):
    ck=torch.load(path,weights_only=False,map_location='cpu')
    assert ck['stage']==2 and ck['step']%1000==0 and ck['step']>0
    assert all(torch.isfinite(v).all() for v in ck['decoder'].values())
    return ck

def resume_train(data,enc,net,evaluator,spec,temps,ck,opt,original):
    stage=2;steps=spec['steps']
    assert read(JOB/'UNIT_TESTS.json')['passed']
    rng=np.random.default_rng()
    rng.bit_generator.state=ck['rng']
    torch.set_rng_state(ck['cpu']);torch.cuda.set_rng_state(ck['gpu'])
    best=ck['best'];stale=ck['stale'];net.train()
    rolling=[];drops=original['cd_drops']
    start_step=time.monotonic()-original['elapsed']
    next_batch=prefetch(None,data,rng,steps-ck['step'])
    progress('training',resumed=ck['step'],prefetch=1)
    for step in range(ck['step']+1,steps+1):
        lr=spec['end']+(spec['lr']-spec['end'])*.5*(1+math.cos(math.pi*(step-1)/(steps-1)))
        for pg in opt.param_groups:pg['lr']=lr
        item=next(next_batch)
        drops+=sum(k=='c' and drop for k,_,drop in item[2])
        opt.zero_grad(set_to_none=True)
        vals,_=compute(net,enc,item,temps,True)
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


def status(record,phase,**extra):
    record.update(updated=now(),phase=phase,**extra)
    save(ACC/'STATUS.json',record)
    print(json.dumps(record,allow_nan=False),flush=True)

def main():
    assert __debug__ and not torch.cuda.is_initialized()
    record=dict(pid=os.getpid(),original_pid=OWNER,started=now())
    status(record,'preflight')
    if (JOB/'EXIT_CODE').exists():return status(record,'original_exited')
    fd=os.pidfd_open(OWNER) if hasattr(os,"pidfd_open") else None
    s=owner()
    if s['step']>=15000 or s['patience_used']>=3:return status(record,'too_late')
    files,data,cfg=prepare()
    original_cfg=read(JOB/'CONFIG.json')
    assert files==original_cfg['inputs'] and read(JOB/'UNIT_TESTS.json')['passed']
    assert read(JOB/'PHASE1_CALIBRATION_32.json')['inputs']==files
    lock_gpu.ROOT=ACC
    lock_gpu.check()
    runtime_c1b.JOB=ACC
    try:dev=setup_gpu()
    finally:runtime_c1b.JOB=JOB
    assert torch.cuda.mem_get_info()[0]>(12<<30)
    enc=encoder(dev)
    ck=load(LATEST)
    net=C1(enc.width).to(dev)
    net.load_state_dict(ck['decoder'],strict=True)
    status(record,'benchmark',test_step=ck['step'])
    perf=probe(data,enc,net,cfg['tau'],ck)
    s=owner()
    saving=(20000-1000*(1+s['step']//1000))*.53*perf['relative_saving']
    status(record,'benchmarked',benchmark=perf,projected_saved_s=saving)
    if not perf['passed'] or perf['relative_saving']<.1 or saving<670 or s['patience_used']>=3:
        return status(record,'keep_original')
    # Reconstruct frozen validation cache while the original process
    # continues. Prove exact, paired validation before any handover.
    sampler=setup_sampler(data)
    assert sampler.O==BIG/'decision_fast'
    def check_progress(phase,**extra):
        print(now(),phase,extra,flush=True)
    evaluator=Validator(data,enc,check_progress)
    ref=BIG/specs[0]['best']
    best=torch.load(ref,weights_only=True,map_location='cpu')
    net.load_state_dict(best['decoder'])
    status(record,'cache_and_compare',reference_step=best['step'])
    actual={k:evaluator.metrics(net,k) for k in ('c','g')}
    prev=read(JOB/'VALIDATION.json')
    assert next(v['metrics'] for v in prev if v['step']==best['step'])==actual
    status(record,'waiting_for_atomic_checkpoint',full_validation_identical=True)
    stamp=LATEST.stat().st_ino
    # Only switch at a NEW atomically renamed checkpoint. If the
    # original finishes early or the preconditions change, leave it alone.
    for _ in range(60000):
        if LATEST.stat().st_ino!=stamp:
            stamp=LATEST.stat().st_ino
            s=owner()
            if s['step']>=17000 or s['patience_used']>=4:return status(record,'too_late')
            current=load(LATEST)
            if current['step']!=s['step']:continue
            original=json.loads(LOG.read_text().splitlines()[-1])
            if original['step']!=current['step']:continue
            records=read(JOB/'VALIDATION.json')
            assert len(records)==s['step']//2000
            assert current['best']==s['best_score']==max(v['score'] for v in records)
            assert current['stale']==s['patience_used']
            net.load_state_dict(current['decoder'],strict=True)
            opt=torch.optim.AdamW(net.parameters(),lr=specs[0]['lr'],weight_decay=1.e-4,fused=True)
            opt.load_state_dict(current['optimizer'])
            assert all(torch.isfinite(x).all() for v in opt.state.values() for x in v.values() if torch.is_tensor(x))
            assert not FIXED.exists()
            os.link(LATEST,FIXED)
            assert FIXED.stat().st_ino==stamp
            assert owner()['step']==s['step'] and LOG.read_text().splitlines()[-1]==json.dumps(original)
            status(record,'handover',checkpoint=current['step'],checkpoint_sha256=sha(FIXED))
            # Interrupt only this exact original Python process. It has a
            # KeyboardInterrupt handler and an EXIT hook which releases CUDA.
            assert owner()["step"]==current["step"]
            if fd is not None:signal.pidfd_send_signal(fd,signal.SIGINT)
            else:os.kill(OWNER,signal.SIGINT)
            break
        time.sleep(.05)
    else:return status(record,'keep_original')
    for _ in range(300):
        if (JOB/'PROCESSES_AFTER.csv').exists() and (JOB/'PROCESSES_AFTER.csv').stat().st_size:break
        time.sleep(.2)
    assert str(OWNER) not in (JOB/'PROCESSES_AFTER.csv').read_text()
    assert int((JOB/'EXIT_CODE').read_text())!=0
    assert read(JOB/'STATE.json')['detail']['error']=='KeyboardInterrupt()'
    assert len(LOG.read_text().splitlines())==current['step']
    for f in ('GPU_AFTER.csv','PROCESSES_AFTER.csv','DEVICE.json','STATE.json','LIVE_PROGRESS.md','CONFIG.json','EXIT_CODE'):
        shutil.copyfile(JOB/f,ACC/('before_'+f))
    # Let the original offline watcher observe this planned shutdown.
    time.sleep(32)
    for f in ('GPU_AFTER.csv','PROCESSES_AFTER.csv','EXIT_CODE'):
        (JOB/f).replace(ACC/('before_'+f))
    shutil.copyfile(ACC/'DEVICE.json',JOB/'DEVICE.json')
    original_cfg.update(training_acceleration=dict(from_step=current['step']+1,train_microbatch_max=8,
        max_fragments=64,max_options=480000,ordered_cpu_prefetch=1,disjoint_head_blocks=True,
        validation_microbatch_unchanged=True,checkpoint_sha256=record['checkpoint_sha256']))
    save(JOB/'CONFIG.json',original_cfg)
    history.extend(records)
    state.update(s)
    state.update(pid=os.getpid(),resumed_from=current['step'])
    ft.start=time.monotonic()-s['elapsed_seconds']
    evaluator.progress=progress
    prior=read(JOB/'PHASE1_CALIBRATION_32.json')
    status(record,'resumed',joined=True)
    (ACC/'JOINED').write_text(str(current['step']))
    stage=resume_train(data,enc,net,evaluator,specs[0],cfg['tau'],current,opt,original)
    start=ft.start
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

    status(record,'gpu_complete')

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if (ACC/'JOINED').exists():
            progress('stopped',failed_phase=state.get('phase'),error=repr(exc))
        save(ACC/'ERROR.json',dict(when=now(),error=repr(exc),traceback=traceback.format_exc()))
        raise
