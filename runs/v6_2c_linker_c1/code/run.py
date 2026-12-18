"""Single protected v6-2c run. No command-line configuration or automatic retries."""
from metrics_c1 import *
from report_c1 import report
import lock_gpu,traceback,time,sys
import torch.nn.utils

specs=[dict(stage=1,steps=24000,lr=3e-4,end=3e-5,interval=3000,patience=None,geom=8,cd=0,drop=0.,
            best='stage1_geom_best.pt',selection='g'),
       dict(stage=2,steps=20000,lr=1.5e-4,end=1e-6,interval=2000,patience=4,geom=2,cd=6,drop=.15,
            best='best_linker_c1.pt',selection='c')]
start=time.monotonic()
state=dict(started=now(),pid=os.getpid(),stage=0,step=0,device='cuda:0',uuid=lock_gpu.TARGET,cache=str(BIG))
history=[]
tests={'passed':False}

def progress(phase,**extra):
    state.update(updated=now(),elapsed_seconds=round(time.monotonic()-start,1),phase=phase,detail=extra)
    save(JOB/'STATE.json',state)
    status=[f"# C1 运行进度",f"\n{state['updated']}　{phase}　阶段 {state['stage']}　步数 {state['step']} / {state.get('total_steps',0)}",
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
def load_best(net,spec):
    ck=torch.load(BIG/spec['best'],map_location='cpu',weights_only=True)
    assert ck['stage']==spec['stage']
    net.load_state_dict(ck['decoder'],strict=True)
    return net.eval()
def setup_gpu():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='4' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
    assert lock_gpu.query()==lock_gpu.TARGET
    assert torch.cuda.device_count()==1
    gpu=torch.cuda.get_device_properties(0)
    assert str(gpu.uuid).lower().removeprefix('gpu-')==lock_gpu.TARGET[4:]
    assert gpu.name==read(JOB/'DEVICE.json')['model']
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    assert not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    dev=torch.device('cuda:0')
    assert float(torch.arange(5,dtype=torch.float32,device=dev).square().sum())==30.
    torch.cuda.synchronize()
    rec=read(JOB/'DEVICE.json')
    rec.update(pytorch_uuid=str(gpu.uuid),visible_count=1,device=str(dev),torch=str(torch.__version__),
        cuda=str(torch.version.cuda),matmul_tf32=False,cudnn_tf32=False,dtype='float32',tensor_probe=True,pid=os.getpid())
    save(JOB/'DEVICE.json',rec)
    return dev

def train(data,enc,net,evaluator,spec,temps):
    stage=spec['stage'];steps=spec['steps']
    assert tests['passed'] and read(JOB/'UNIT_TESTS.json')['passed']
    if stage==2:load_best(net,specs[0])
    state.update(stage=stage,step=0,total_steps=steps,best_step=None,best_score=None,patience_used=0)
    progress('training')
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
            metrics={k:evaluator.metrics(net,k) for k in (['g'] if stage==1 else ['c','g'])}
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
    return dict(steps=step,best_step=state['best_step'],best_score=best,early_stop=step<steps,cd_drops=drops,
                seconds=time.monotonic()-start_step,weights=str(BIG/spec['best']),sha256=sha(BIG/spec['best']))

def main():
    assert __debug__ and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    progress('verify_inputs')
    save(JOB/'UNIT_TESTS.json',tests)
    files=verify();tests['inputs']=files
    data=Data()
    cfg=dict(inputs=files,seed=SEED,precision='FP32, TF32 disabled, FP64 decoder invariance test',device='4',
        stages=specs,optimizer='AdamW',wd=.0001,clip=1.,scheduler='cosine, endpoints inclusive',
        batch=8,microbatch_max=4,max_fragments=30,max_options=240000,template_chunk=2048,
        cd_sampling='uniform pairs with replacement',geom_sampling='v6-2b K=5 with replacement',
        times=[[.5,.01,.25],[.35,.25,.70],[.15,.70,1.]],validation_times=TIMES,
        geometry='native forward_marginal(T0/SCALE,R0,t_frag), aligned noisy ligand frame',
        null_pocket='zero protein nodes and cross edges, single learned token with zero bias',
        objective='balanced per-molecule binary CE + 0.25 top (N-1) negative CE + mean SoftTarget CE on reference edges',
        equivalence='compatible projected pairs over both-sweep legal states; canonical fitted edges for reference tree and direction',
        selection='strict unseen t=0.05 mean(PR trapezoidal AUC, reference tree min>0, top1 within 0.05 A)',
        validation_ids={k:[v[0] for v in rows] for k,rows in data.val.items()},
        sampler=dict(ids=panel(data),seed=SIM_SEED,policy='OLD18_TREE_OPEN + T15_ORIGNOISE W1 TRIG'),
        repo_readme_present=(V6/'README.md').is_file())
    save(JOB/'CONFIG.json',cfg)
    progress('calibration',train_only=True)
    cfg['tau']=calibration(data)
    save(JOB/'CONFIG.json',cfg)
    progress('prepare_sampler',tau=cfg['tau'])
    sampler=setup_sampler(data)
    assert not torch.cuda.is_initialized()
    progress('gpu_preflight')
    dev=setup_gpu()
    progress('hard_gates')
    enc=FrozenEncoder(CKPT,Path(os.environ['SIGMADOCK_CACHE']),dev).eval().requires_grad_(False)
    net=C1(enc.width).to(dev)
    assert all(p.dtype==torch.float32 for p in list(net.parameters())+list(enc.parameters()))
    cfg['parameters']=sum(p.numel() for p in net.parameters())
    save(JOB/'CONFIG.json',cfg)
    gate(data,enc,net,cfg['tau'],tests)
    evaluator=Validator(data,enc,progress)
    stages=[train(data,enc,net,evaluator,s,cfg['tau']) for s in specs]
    progress('diagnose')
    nets={'C0':baseline(enc.width,dev),'Stage1':load_best(C1(enc.width).to(dev),specs[0]),'C1':load_best(net,specs[1])}
    if (BIG/specs[1]['best']).stat().st_size<25000000:
        shutil.copyfile(BIG/specs[1]['best'],JOB/'best_linker_c1.pt')
        assert sha(JOB/'best_linker_c1.pt')==stages[1]['sha256']
    res=dict(stages=stages,validation=history,**evaluator.diagnose(nets))
    save(JOB/'DIAGNOSTICS.json',res)
    res['sampling']=simulate(data,sampler,enc,{k:nets[k] for k in ('C0','C1')},progress)
    torch.cuda.synchronize()
    res.update(peak_GiB=torch.cuda.max_memory_allocated()/2**30,wall_seconds=time.monotonic()-start)
    save(JOB/'RESULTS_C1.json',res)
    report(res)
    progress('complete',stages=stages)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if not tests['passed']:
            tests.update(error=repr(exc),traceback=traceback.format_exc())
            save(JOB/'UNIT_TESTS.json',tests)
        progress('stopped',failed_phase=state.get('phase'),error=repr(exc))
        traceback.print_exc()
        sys.exit(1)
