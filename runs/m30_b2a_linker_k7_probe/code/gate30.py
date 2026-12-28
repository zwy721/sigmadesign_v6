from card import *
def run():
    dev=device('gate30')
    import link30 as L,torch,numpy as np
    verify()
    L.seed_everything(642011)
    L.precision(False)
    src=L.Data()
    m=L.load(dev);ts=L.grid()
    orig=L.fingerprint(m.state_dict())
    pin('FROZEN_SHA256.json',orig)
    # Compare with exactly the production() input and forked inference RNG used by B1.
    rows=src.rows['val_select'][:2]
    obs=[]
    with torch.no_grad():
        for r in rows:
            x=src.record(r);obs.append(src.linker(x,*L.noisy(m,x,ts[6]))[0])
        _,_,a=m.production(obs)
        params=L.train_mode(m)
        _,_,b=m.production(obs)
        diff=max(float((v-w).abs().max()) for v,w in zip(a,b,strict=True))
        check(diff==0 and all(torch.equal(v,w) for v,w in zip(a,b)),'production parity')
    v=L.vl1(m,src)
    print('STEP0',v,diff,flush=True)
    check(abs(v-8.659137)<=1e-4,'V1 parity')
    L.precision(True)
    params=L.train_mode(m)
    opt=torch.optim.AdamW(params,lr=.00015,weight_decay=.01)
    L.update(m,src,30000,ts,params,opt,inspect=True)
    check(orig==L.fingerprint(m.state_dict()),'fake step modified frozen tensors')
    print('GRADIENTS_PASS',len(params),flush=True)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    t0=time.monotonic()
    vals=L.update(m,src,31000,ts,params,opt,stress=True)
    torch.cuda.synchronize()
    stress=time.monotonic()-t0
    peak=torch.cuda.max_memory_allocated()/2**30
    reserved=torch.cuda.max_memory_reserved()/2**30
    check(set(vals[-1])=={10} and peak<35 and reserved<35,'k=10 memory')
    from prefetch30 import Ahead
    queue=Ahead(src,31998,32015)
    for j in range(31998,32000):L.update(m,queue,j,ts,params,opt)
    torch.cuda.synchronize()
    t0=time.monotonic()
    for j in range(32000,32016):L.update(m,queue,j,ts,params,opt)
    torch.cuda.synchronize()
    sec=(time.monotonic()-t0)/16
    queue.close()
    print('PROFILE',peak,reserved,stress,sec,flush=True)
    check(orig==L.fingerprint(m.state_dict()),'frozen tensors after profile')
    write('PREFETCH_CHECK.json',dict(seconds_per_step=sec,estimated_minutes=sec*4000/60,limit_minutes=100))
    check(sec*4000<=6000,'4000 step throughput')
    owner()
    cfg=dict(physical=4,CUDA_VISIBLE_DEVICES='4',gpu_uuid=CARD,starting_sha256=W_SHA,split_sha=sha(R/'SPLIT_AUDIT.json'),
        budget=4000,batch=16,per_batch=dict(CD=12,GEOM=4),capacity_GiB=35,training_minutes_max=100,original_training_minutes=45,authorized_change=True,cpu_prefetch_workers=3,
        mix=[.75,.25],fragment_weights=[1.,1.5,4.],validation_interval=500,ema=.995,
        optimizer='AdamW',lr=.00015,warmup=200,lr_final=.000015,weight_decay=.01,clip=1.,training='TF32',validation='FP32 deterministic',
        times=dict(refresh=.5,log_low=.3,uniform_high=.2,grid=ts[:17:2],jitter=.15),negative_topk_weight=.5,
        selection=dict(VL1_max_ratio=1.02,VL2_primary='linker_loss',tie_lt=.001,tie_by=['edge_f1_desc','step_asc']),
        decisions=dict(D1_min=69,conditional_min=.88,Go_D2=32,lower_gt=0,partial_range=[27,31],bad_direction_max=21,early_delta=3))
    pin('CONFIG.json',cfg)
    write('GATE0.json',dict(passed=True,step=0,starting_sha256=W_SHA,config=sha(R/'CONFIG.json'),code=sha(R/'code/gate.sha256'),
        canaries=boundary_tests(),split=cfg['split_sha'],VL1=v,h_max_diff=diff,gradients=read(TMP/'gradients.json'),
        trainable='linker_head.* only',others_grad_None=True,frozen_changed=0,frozen_sha=sha(R/'FROZEN_SHA256.json'),
        k10_stress=dict(batch=16,seconds=stress,allocated_GiB=peak,reserved_GiB=reserved),mixed_step_s=sec,
        estimated_training_minutes=sec*4000/60,timing_scope='16 mixed steps after 2 warmups including ordered input prefetch, excluding validation and checkpoint I/O'))
    print('GATE0_PASS',flush=True)
if __name__=='__main__':
    try:run()
    except Exception as e:
        write('GATE0.json',dict(passed=False,reason=str(e),training_steps=0))
        raise
