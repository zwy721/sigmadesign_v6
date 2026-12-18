"""CD-only controlled comparison on physical GPU 3."""
import random
import shutil
import signal
import traceback
from contextlib import nullcontext
from torch.nn.functional import cross_entropy
from sigmadesign5.connection_input import FrozenEncoder
from train_v15 import identity,gpu,store
from model_v15 import DecorationDecoder
from gates import frozen
from experiment import (np,torch,os,json,read,write,sha,now,path,CKPT,LABELS,R,BIG,INIT,INIT_HASH,V15,
    ARMS,C,G,STATE,SEED,CD,Stream,encode,finite,check_inputs,update)
from acceptance_ft import acceptance


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def sanity(ds,enc,models,w,ck):
    audit=dict(passed=False,training_steps=0,cd_train=len(ds.ids),cd_counts=ds.counts.tolist(),
        occupied=ds.occupied,cd_val=len(ds.val[C]),geom_val=len(ds.val[G]),arms={})
    try:
        frozen(enc)
        for a,d in models.items():
            assert sum(t.numel() for t in d.parameters())==3407254
            assert all(t.requires_grad and t.dtype==torch.float32 for t in d.parameters())
            finite(torch.stack(torch._foreach_norm(list(d.parameters()))),'initial decoder')
            obs,y,record=Stream(ds).draw()
            for o in obs:
                assert (o.graph.x[len(o.pocket_pos):,9]==0).all()
            d.train()
            loss=finite(cross_entropy(d(encode(enc,obs)),y,weight=w),'preflight loss')
            loss.backward()
            frozen(enc)
            norms=[t.grad for t in d.parameters() if t.grad is not None]
            grad=finite(torch.stack(torch._foreach_norm(norms)).norm(),'preflight grad')
            assert grad.item()>0
            audit['arms'][a]=dict(initial_loss=loss.item(),gradient_norm=grad.item(),frozen_gradients=0,
                 frozen_eval=True,chiral_nonzero=0,**record)
            d.zero_grad(set_to_none=True)
        assert audit['arms']['A']['pose_sha256']==audit['arms']['B']['pose_sha256']
        assert all(torch.equal(t.cpu(),ck['decoder'][k]) for k,t in models['B'].state_dict().items())
        assert not torch.equal(models['A'].null_pocket,models['B'].null_pocket)
        update('Arm B 第 0 步 · 复核 v1.5 完整 CD 验证')
        v=ds.summary('B',models['B'],enc,0)
        diff=v['score']-ck['score']
        audit.update(init_hash=sha(INIT),source_step=ck['step'],expected=ck['score'],actual=v['score'],
                     step0_score_diff=diff,all_cd_metrics_equal=(v['cd']==ck['metrics']['cd']))
        assert abs(diff)<1e-6,(diff,v['score'],ck['score'])
        assert all(abs(m[k]-ck['metrics']['cd'][key][k])<1e-6 for key,m in v['cd'].items()
                   for k in ('pr_auc','macro_f1','nonH_f1'))
        audit['passed']=True
    except BaseException:
        audit['error']=traceback.format_exc()
        raise
    finally:
        write(R/'UNIT_TESTS.json',audit)


def train(arm,ds,enc,dec,w):
    assert read(R/'UNIT_TESTS.json')['passed']
    seed()
    spec=ARMS[arm]
    budget=spec['steps']
    stream=Stream(ds)
    s=STATE['arms'][arm]
    opt=torch.optim.AdamW(dec.parameters(),lr=spec['lr'],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=budget-1,eta_min=1e-6)
    best=-1.
    stale=0
    config_hash=sha(R/'CONFIG.json')
    comparison=(R/'train_A.jsonl').open() if arm=='B' else nullcontext()
    update(f'Arm {arm} 训练开始',active=arm)
    with (R/f'train_{arm}.jsonl').open('x',buffering=1) as log, comparison as first:
        for step in range(1,budget+1):
            obs,y,row=stream.draw()
            if first is not None:
                old=json.loads(next(first))
                assert old['step']==step and all(old[k]==v for k,v in row.items()),('unpaired data',step)
            dec.train()
            opt.zero_grad(set_to_none=True)
            logits=dec(encode(enc,obs))
            assert logits.dtype==torch.float32
            loss=finite(cross_entropy(logits,y,weight=w,ignore_index=-100),'loss')
            nll=finite(cross_entropy(logits.detach(),y,ignore_index=-100),'nll')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(dec.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                tensors=list(dec.parameters())+[v for t in opt.state.values() for v in (t['exp_avg'],t['exp_avg_sq'])]
                finite(torch.stack(torch._foreach_norm(tensors)),'AdamW or parameters')
            row.update(step=step,lr=scheduler.get_last_lr()[0],loss=loss.item(),nll=nll.item(),grad=norm.item())
            print(json.dumps(row,separators=(',',':'),allow_nan=False),file=log)
            if step<budget:
                scheduler.step()
            s.update(step=step,loss=row['loss'],lr=row['lr'],drop_rate=stream.dropped/(12*step),
                     stream_sha256=stream.digest.hexdigest(),dropped=stream.dropped)
            if step in (1,10) or step%100==0:
                update(f'Arm {arm} 训练中',peak_gpu_MiB=int(torch.cuda.max_memory_allocated()/2**20))
            if step%spec['every']:
                continue
            frozen(enc)
            update(f'Arm {arm} · CD 完整验证')
            val=ds.summary(arm,dec,enc,step)
            m=val['cd']
            stale=0 if val['score']>best else stale+1
            if val['score']>best:
                best=val['score']
                dest=BIG/spec['file']
                store(dict(decoder=dec.state_dict(),labels=LABELS,arm=arm,step=step,score=best,
                           config_sha256=config_hash,encoder=sha(CKPT),metrics=val),dest)
                assert dest.stat().st_size<25_000_000
                tmp=R/(spec['file']+'.tmp')
                shutil.copyfile(dest,tmp)
                tmp.replace(R/spec['file'])
                assert sha(dest)==sha(R/spec['file'])
                s.update(best_step=step,best_score=best,best_sha256=sha(dest))
            s['history'].append(dict(step=step,score=val['score'],stale=stale,all=m['all']['pr_auc'],
                 seen=m['seen']['pr_auc'],unseen=m['unseen']['pr_auc'],macro_f1=m['unseen']['macro_f1']))
            s['stale']=stale
            store(dict(arm=arm,step=step,decoder=dec.state_dict(),optimizer=opt.state_dict(),
                       scheduler=scheduler.state_dict(),state=s,config_sha256=config_hash,
                       rng=[x.bit_generator.state for x in stream.rngs],cpu_rng=torch.get_rng_state(),
                       gpu_rng=torch.cuda.get_rng_state(0)),BIG/f'latest_{arm}.pt')
            update(f'Arm {arm} 验证完成')
            if spec['patience'] and stale>=spec['patience']:
                break
    s.update(completed=True,reason='patience' if step<budget else 'budget')
    dec.zero_grad(set_to_none=True)
    frozen(enc)
    update(f'Arm {arm} 训练结束')


def run():
    identity()
    assert R==path('V6')/'runs/v6_2d_deco_ft' and BIG.name==R.name
    update('CPU · 校验只读输入和 CD 训练方向频次')
    refs=check_inputs()
    np.seterr(invalid='raise',over='raise',divide='raise')
    ds=CD()
    ck=torch.load(INIT,map_location='cpu',weights_only=True)
    assert ck['config_sha256']==sha(V15/'CONFIG.json') and ck['encoder']==sha(CKPT)
    assert ck['step']==34000 and ck['metrics']==read(V15/'val_34000.json') and tuple(ck['labels'])==LABELS
    assert ds.old['checkpoint_sha256']==INIT_HASH
    update('物理 GPU 3 自检和加载 EMA')
    gpu()
    seed()
    enc=FrozenEncoder(CKPT,path('SIGMADOCK_CACHE'),'cuda:0')
    frozen(enc)
    assert all(t.dtype==torch.float32 for t in enc.parameters())
    finite(torch.stack(torch._foreach_norm(list(enc.parameters()))),'frozen EMA')
    models={a:DecorationDecoder(enc.width).to('cuda:0') for a in ARMS}
    models['B'].load_state_dict(ck['decoder'],strict=True)
    w=torch.tensor(ds.weights,dtype=torch.float32,device='cuda:0')
    config=dict(arms=ARMS,seed=SEED,drop_seed=SEED+1,jitter_seed=SEED+2,
        sampling='CD only, uniform pairs without replacement within each batch. Same prefix across arms.',
        initialization=dict(A='fresh decoder after seeded FrozenEncoder construction',B='GEOM+CD mixed v1.5 step 34000'),
        B_sha256=INIT_HASH,device='cuda:0',physical_gpu=3,precision='FP32',tf32=False,deterministic=True,
        batch=12,p_drop=.05,optimizer='fresh AdamW per arm',wd=.0001,clip=1.,eta_min=1e-6,cosine='first and final step endpoints',
        selection='CD strict unseen mean(AP, macro-F1), earliest tie. B patience on this score. Step 0 for verification only.',
        jitter='v6-1: p=.5, t U[.005,.05], rotvec std=t rad, translation std=3t A, else t=.01 unchanged',
        labels=LABELS,cd_counts=ds.counts.tolist(),weight_formula='min(6, sqrt(count_H/count_c))',
        weights=w.tolist(),weights_float64=ds.weights.tolist(),width=enc.width,parameters=3407254,hidden=256,layers=3,heads=8,
        inputs=refs,code={p.name:sha(p) for p in sorted((R/'code').iterdir()) if p.is_file()})
    write(R/'CONFIG.json',config)
    update('双臂初始化、数据与冻结梯度检查')
    sanity(ds,enc,models,w,ck)
    train('A',ds,enc,models['A'],w)
    assert all(torch.equal(t.cpu(),ck['decoder'][k]) for k,t in models['B'].state_dict().items())
    train('B',ds,enc,models['B'],w)
    acceptance(ds,enc,models)
    frozen(enc)
    assert all(sha(R/'code'/k)==v for k,v in config['code'].items())
    update('双臂验收完成，退出 GPU 进程',active=None)


def stop(sig,frame):
    raise InterruptedError(sig)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    try:
        run()
    except BaseException as exc:
        traceback.print_exc()
        update('已停止',detail=f"{STATE['stage']} · {type(exc).__name__} {exc}")
        raise SystemExit(1)
