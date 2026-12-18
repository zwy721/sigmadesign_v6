"""Single GPU 3 run. No optimizer or training log until every gate passes."""
import os
import signal
import shutil
import traceback
import random
import time
import json
import subprocess
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from sigmadesign5.connection_input import FrozenEncoder
from sigmadesign6.common import now,write,read,sha,path
from model_v15 import DecorationDecoder,finite,encode,observe
from protocol import (R,BIG,STATE,START,SEED,STEPS,INTERVAL,KEYS,C,G,CKPT,LABELS,
                      Data,inputs,labels,probs,score,update)
from gates import gates,frozen
from accept import accept
from morning import report

DEVICE='cuda:0'
BEST='best_decoration_v15.pt'


def identity():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='3' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
    cmd=['nvidia-smi','-i','3','--query-gpu=index,name,uuid,pci.bus_id,memory.used,memory.total,utilization.gpu','--format=csv,noheader']
    idx,name,uuid,bus,used,total,util=subprocess.check_output(cmd,text=True).strip().split(', ')
    assert (idx,name,uuid)==('3','NVIDIA A100-SXM4-80GB',os.environ['EXPECTED_GPU_UUID'])
    d=read(R/'DEVICE.json')
    assert d['uuid']==uuid and d['name']==name and d['index']==3
    d.update(before=now(),pid=os.getpid(),visible='3',bus=bus,used=used,total=total,util=util,runtime_checked=False)
    write(R/'DEVICE.json',d)
    return d


def gpu():
    d=identity()
    assert torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    prop=torch.cuda.get_device_properties(0)
    assert prop.name==d['name'] and str(prop.uuid).removeprefix('GPU-')==d['uuid'].removeprefix('GPU-')
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    assert not (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32)
    x=torch.eye(4,device=DEVICE)
    assert x.dtype==torch.float32 and torch.equal(x@x,x)
    d.update(torch_uuid=str(prop.uuid),torch_name=prop.name,device=DEVICE,device_count=1,
             torch_version=str(torch.__version__),matmul_tf32=False,cudnn_tf32=False,dtype='float32',
             runtime_checked=True,checked_at=now())
    write(R/'DEVICE.json',d)
    print(d,flush=True)


def store(obj,dest):
    tmp=dest.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(dest)


def train(ds,enc,dec,w):
    assert read(R/'UNIT_TESTS.json')['passed'] and STATE['step']==0
    rng,drop_rng,jitter=[np.random.default_rng(SEED+i) for i in range(3)]
    opt=torch.optim.AdamW(dec.parameters(),lr=.0003,weight_decay=.0001)
    cosine=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS-1,eta_min=1e-6)
    stale=beststep=drops=0
    best=allbest=-1.
    config_sha=sha(R/'CONFIG.json')
    update('开训门控通过')
    with (R/'train.jsonl').open('x',buffering=1) as log:
        for step in range(1,STEPS+1):
            rs=ds.draw(rng)
            flags=drop_rng.random(6)<.15
            drops+=int(flags.sum())
            ids=[r['id'] for r in rs]
            STATE.update(attempt=step,last_ids=ids)
            obs=[observe(r,ds.pockets,rng=jitter,drop=bool(i>=6 and flags[i-6])) for i,r in enumerate(rs)]
            assert [not len(o.pocket_pos) for o in obs]==[True]*6+flags.tolist()
            dec.train()
            opt.zero_grad(set_to_none=True)
            y=torch.from_numpy(labels(rs)).to(DEVICE)
            z=dec(encode(enc,obs))
            assert z.dtype==torch.float32
            loss=finite(cross_entropy(z,y,weight=w,ignore_index=-100),'loss')
            nll=finite(cross_entropy(z.detach(),y,ignore_index=-100),'nll')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(dec.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                tensors=list(dec.parameters())+[v for st in opt.state.values() for v in (st['exp_avg'],st['exp_avg_sq'])]
                finite(torch.stack(torch._foreach_norm(tensors)),'parameters or AdamW state')
            record=dict(step=step,lr=cosine.get_last_lr()[0],ids=ids,drop=flags.tolist(),
                        t=[o.time.item() for o in obs],loss=loss.item(),nll=nll.item(),grad=norm.item(),elapsed=time.monotonic()-START)
            if step<STEPS:
                cosine.step()
            print(json.dumps(record,allow_nan=False,separators=(',',':')),file=log)
            STATE['step']=step
            if step in (1,10) or step%100==0:
                update('训练中',loss=loss.item(),nll=nll.item(),lr=record['lr'],drop_rate=drops/(6*step),
                       peak_gpu_MiB=int(torch.cuda.max_memory_allocated()/2**20))
            if step%INTERVAL:
                continue
            frozen(enc)
            update('双验证 · CD')
            cd=ds.panels[C].scores(probs(ds.predict(enc,dec,C)),('all','seen','unseen'))
            update('双验证 · GEOM')
            geom=ds.panels[G].scores(probs(ds.predict(enc,dec,G)),('all','unseen'))
            main,overall=score(cd['unseen']),score(cd['all'])
            stale=0 if main>best or overall>allbest else stale+1
            allbest=max(allbest,overall)
            val=dict(step=step,cd=cd,geom=geom,score=main,overall=overall,stale=stale)
            write(R/f'val_{step:05d}.json',val)
            if main>best:
                best,beststep=main,step
                store(dict(decoder=dec.state_dict(),labels=LABELS,step=step,score=main,config_sha256=config_sha,
                           encoder=sha(CKPT),metrics=val),BIG/BEST)
                if (BIG/BEST).stat().st_size<25_000_000:
                    tmp=R/(BEST+'.tmp')
                    shutil.copyfile(BIG/BEST,tmp)
                    tmp.replace(R/BEST)
                    assert sha(BIG/BEST)==sha(R/BEST)
            points=dict(cd=cd['all'],seen=cd['seen'],unseen=cd['unseen'],geom=geom['all'],geom_unseen=geom['unseen'])
            STATE['history'].append(dict(step=step,score=main,overall=overall,stale=stale,
                 **{k:{m:v[m] for m in KEYS} for k,v in points.items()}))
            store(dict(step=step,decoder=dec.state_dict(),optimizer=opt.state_dict(),scheduler=cosine.state_dict(),
                       best=best,beststep=beststep,allbest=allbest,stale=stale,drops=drops,history=STATE['history'],
                       generators=[x.bit_generator.state for x in (rng,drop_rng,jitter)],torch_cpu=torch.get_rng_state(),
                       torch_cuda=torch.cuda.get_rng_state(0),config_sha256=config_sha),BIG/'latest.pt')
            update('验证完成',best_step=beststep,best_score=best,peak_all_score=allbest,stale=stale)
            if stale>=5:
                break
    frozen(enc)
    return step,beststep


def run():
    identity()
    update('CPU 只读校验与混合频次统计',pid=os.getpid())
    pins=inputs()
    np.seterr(invalid='raise',over='raise',divide='raise')
    ds=Data()
    update('GPU 3 自检与加载 EMA')
    gpu()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    enc=FrozenEncoder(CKPT,path('SIGMADOCK_CACHE'),DEVICE)
    dec=DecorationDecoder(enc.width).to(DEVICE)
    for mod in (enc,dec):
        assert all(t.dtype==torch.float32 for t in mod.parameters())
        finite(torch.stack(torch._foreach_norm(list(mod.parameters()))),'initial parameters')
    w=torch.tensor(ds.weights,device=DEVICE,dtype=torch.float32)
    config=dict(seed=SEED,drop_seed=SEED+1,jitter_seed=SEED+2,encoder_axis_seed_per_forward=SEED,
        steps=STEPS,interval=INTERVAL,batch=12,geom=6,cd=6,K=15,p_drop=.15,device=DEVICE,physical=3,
        sampling='GEOM weighted with replacement, CD uniform without replacement within batch',
        jitter='p=.5, U[.005,.05], std rotvec=t rad, std translation=3t A, else t=.01 unchanged',
        counts=ds.stats,expected_per_batch=ds.mix.tolist(),weight_formula='min(6,sqrt(expected_H/expected_c))',
        labels=LABELS,weights_fp64=ds.weights.tolist(),weights=w.tolist(),optimizer='AdamW',lr=3e-4,wd=1e-4,
        schedule='cosine, endpoints on step 1 and 40000',eta_min=1e-6,clip=1.,patience=5,
        selection='maximize mean(AP,macro-F1) on CD unseen, earliest tie, reset patience on improvement of this or CD all mean',
        hidden=256,heads=8,layers=3,encoder_width=enc.width,parameters=sum(p.numel() for p in dec.parameters()),
        tf32_matmul=False,tf32_cudnn=False,dtype='float32',ema=True,deterministic=True,
        inputs=pins,code={p.name:sha(p) for p in sorted((R/'code').iterdir()) if p.is_file()})
    write(R/'CONFIG.json',config)
    update('开训前硬门控')
    gates(ds,enc,dec,w)
    steps,best=train(ds,enc,dec,w)
    result=accept(ds,enc,dec,steps,best,BIG/BEST)
    report(result)
    assert all(sha(R/'code'/k)==v for k,v in config['code'].items())
    update('验收通过，退出 GPU 进程')


def stop(sig,frame):
    raise InterruptedError(sig)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    try:
        run()
    except BaseException as exc:
        traceback.print_exc()
        detail=f"{STATE['stage']} · {type(exc).__name__} {exc}"
        update('已熔断',detail=detail)
        if STATE['step']==0 and not (R/'UNIT_TESTS.json').exists():
            write(R/'UNIT_TESTS.json',dict(passed=False,training_steps=0,error=detail))
        raise SystemExit(1)

