"""Single-use v6 run. Any failed gate or nonfinite value ends the job."""
import sys, time, traceback, signal, math, random
from .common import *
from .report import report
from .diagnosis import diagnose,ARCHIVE
from .network import Dataset, FrozenEncoder, DecorationDecoder, encode, finite, Rotation, torch, np, LABELS
from .metrics import metrics, atom_prior
from .physical import physical
from .prepare import SEED
from torch.nn.functional import cross_entropy

BATCH=12
STEPS=20000
EVERY=2000
DEVICE='cuda:0'
STATE=dict(stage='GPU 0 启动核对',step=0,started=now())
START=time.monotonic()

def update(stage=None,**kw):
    STATE.update(kw)
    if stage:STATE['stage']=stage
    STATE.update(time=now(),elapsed_s=round(time.monotonic()-START,2))
    write(T/'STATE.json',STATE)
    text=f"""# v6-1 · {STATE['stage']}

{STATE['time']}，已运行 {STATE['elapsed_s']:.1f} 秒。步数 {STATE['step']:,} / {STEPS:,}。物理 GPU 0。

"""
    for k in ('loss','nll','best_step','stale','detail'):
        if k in STATE:text+=f"- {k} = {STATE[k]}\n"
    text+='\n|步数|非 H PR-AUC|macro-F1|NLL|\n|---|---|---|---|\n'
    for r in STATE.get('history',[]):text+=f"|{r['step']}|{r['pr_auc']:.5f}|{r['macro_f1']:.5f}|{r['nll']:.5f}|\n"
    write(T/'LIVE_PROGRESS.md',text)
    print(now(),STATE['stage'],STATE['step'],kw.get('detail',''),flush=True)

def labels(ds,ids):
    return np.concatenate([ds.samples[i]['target_dec'] for i in ids]).astype(np.int64)

def units(ds,enc,dec,weight):
    update('开训前硬门控')
    ids=ds.split['train'][:4]
    audit=dict(ids=ids,threshold=5e-4,decoder_fp64_threshold=1e-10,batch_threshold=2e-4,passed=False,training_steps=0)
    try:
        assert not any(m.training for m in enc.modules()) and not any(p.requires_grad for p in enc.parameters())
        dec.eval()
        obs=[ds.obs(i) for i in ids]
        diagnostic=diagnose(ds,enc,dec,obs)
        audit.update(batch=diagnostic['batch'],se3=diagnostic['max_abs']['end_to_end_fp32'],
            se3_trials=[r['end_to_end_fp32'] for r in diagnostic['trials']],
            fixed_h_fp64=diagnostic['max_abs']['fixed_h_decoder_fp64'],diagnosis_sha256=sha(T/'SE3_DIAGNOSIS.json'))
        assert diagnostic['passed'],str(diagnostic['checks'])
        dec.train()
        y=torch.from_numpy(labels(ds,ids)).to(DEVICE)
        loss=finite(cross_entropy(dec(encode(enc,obs)),y,weight=weight),'unit loss')
        loss.backward()
        audit['frozen_gradients']=sum(p.grad is not None for p in enc.parameters())
        audit['frozen_trainable']=sum(p.requires_grad for p in enc.parameters())
        audit['frozen_eval']=not any(m.training for m in enc.modules())
        assert audit['frozen_gradients']==audit['frozen_trainable']==0 and audit['frozen_eval']
        norms={}
        for name,module in dec.named_modules():
            params=list(module.parameters(recurse=False))
            if params:
                assert all(p.grad is not None for p in params),name
                val=finite(torch.stack([p.grad.norm() for p in params]).norm(),name+' gradient')
                norms[name]=val.item()
        audit['decoder_module_grad_norms']=norms
        assert norms and all(x>0 for x in norms.values()),'decoder module with zero gradient'
        dec.zero_grad(set_to_none=True)
        audit['passed']=True
    finally:write(T/'UNIT_TESTS.json',audit)
    print('UNIT_TESTS',audit,flush=True)

def batches(ids):
    for start in range(0,len(ids),BATCH):yield ids[start:start+BATCH]

@torch.no_grad()
def validation(ds,enc,dec,cache,mode='normal',donors=None,save=False):
    dec.eval()
    ids=ds.split['val_unseen_parents']
    ps=[]; by_id={}
    for j,chunk in enumerate(batches(ids)):
        if mode=='normal' and j<len(cache):
            feats=cache[j]
        else:
            obs=[ds.obs(i,donor=donors[i] if donors else None,zero=mode=='zero') for i in chunk]
            feats=encode(enc,obs,zero=mode=='zero')
            if mode=='normal':cache.append([{k:v.cpu() for k,v in r.items()} for r in feats])
        pred=dec(feats)
        pred=finite(pred.softmax(-1),'validation probabilities').cpu().numpy()
        ps.append(pred)
        if save:
            start=0
            for i in chunk:
                n=len(ds.samples[i]['target_dec'])
                by_id[i]=pred[start:start+n]
                start+=n
            assert start==len(pred)
        if j%100==99: print(now(),mode,'validation',j+1,flush=True)
    arr=np.concatenate(ps)
    y=labels(ds,ids)
    return metrics(y[y>=0],arr[y>=0]),by_id

def train(ds,enc,dec,w):
    ids=np.array(ds.split['train'])
    order_rng=np.random.default_rng(SEED)
    jitter_rng=np.random.default_rng(SEED+1)
    opt=torch.optim.AdamW(dec.parameters(),lr=3e-4,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS)
    order=[]
    stale=0
    best=-1.;peak_pr=peak_f=-1.
    beststep=0;hist=[];cache=[]
    tick=time.monotonic()
    update('训练中')
    with (T/'train.jsonl').open('x',buffering=1) as log:
        for step in range(1,STEPS+1):
            if len(order)<BATCH:order.extend(order_rng.permutation(ids).tolist())
            idx=order[-BATCH:];del order[-BATCH:]
            STATE.update(attempt=step,last_ids=idx)
            obs=[ds.obs(i,rng=jitter_rng) for i in idx]
            dec.train()
            opt.zero_grad(set_to_none=True)
            y=torch.from_numpy(labels(ds,idx)).to(DEVICE)
            pred=dec(encode(enc,obs))
            loss=finite(cross_entropy(pred,y,weight=w),'weighted loss')
            nll=finite(cross_entropy(pred.detach(),y),'unweighted NLL')
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(dec.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                finite(torch.stack(torch._foreach_norm(list(dec.parameters()))),'updated parameters')
            record=dict(step=step,lr=schedule.get_last_lr()[0],ids=idx,t=[o.time.item() for o in obs],loss=loss.item(),nll=nll.item(),
                grad=gn.item(),elapsed=time.monotonic()-START)
            schedule.step()
            print(json.dumps(record,allow_nan=False),file=log)
            STATE['step']=step
            if step in (1,10) or step%100==0:
                update(loss=round(record['loss'],6),nll=round(record['nll'],6),max_gpu_mib=int(torch.cuda.max_memory_allocated()/2**20),
                    seconds_per_step=round((time.monotonic()-tick)/step,4))
            if step%EVERY:continue
            update('未见父体验证')
            m,_=validation(ds,enc,dec,cache)
            write(T/f'val_{step:05}.json',m)
            pr,f=m['pr_auc'],m['macro_f1']
            stale=0 if pr>peak_pr or f>peak_f else stale+1
            peak_pr=max(pr,peak_pr);peak_f=max(f,peak_f)
            score=(pr+f)/2
            if score>best:
                best,beststep=score,step
                temp=T/'best_decoration.tmp'
                torch.save(dict(step=step,decoder=dec.state_dict(),score=score,metrics=m,labels=LABELS,encoder=sha(CKPT),
                    lock=ds.audit['lock_sha256'],split=sha(T/'SPLIT_AUDIT.json')),temp)
                temp.replace(T/'best_decoration.pt')
            hist.append(dict(step=step,pr_auc=pr,macro_f1=f,nll=m['nll']))
            update('训练中',history=hist,best_step=beststep,stale=stale)
            if stale>=4:break
    return step,beststep,cache

def shuffle(ds):
    ids=ds.split['val_unseen_parents']
    rng=np.random.default_rng(SEED+5)
    # Assign a bijective donor permutation and repair every same-parent or identical-pocket pair.
    dst=ids.copy();rng.shuffle(dst)
    def distinct(i,j):
        a,b=ds.samples[i],ds.samples[j]
        return a['g']!=b['g'] and a['psha']!=b['psha']
    for a,i in enumerate(ids):
        if distinct(i,dst[a]):continue
        for b in rng.permutation(len(ids)):
            if distinct(i,dst[b]) and distinct(ids[b],dst[a]):
                dst[a],dst[b]=dst[b],dst[a];break
    assert set(dst)==set(ids) and all(distinct(i,j) for i,j in zip(ids,dst))
    table(T/'shuffle.csv',[dict(id=i,donor=j) for i,j in zip(ids,dst)])
    return dict(zip(ids,dst))

def final_tests(ds,enc,dec,steps,beststep,cache):
    update('测试 A · 分类、排序与原子类型先验')
    chk=torch.load(T/'best_decoration.pt',map_location=DEVICE,weights_only=True)
    assert chk['step']==beststep and chk['lock']==ds.audit['lock_sha256'] and chk['split']==sha(T/'SPLIT_AUDIT.json')
    dec.load_state_dict(chk['decoder'],strict=True)
    normal,probs=validation(ds,enc,dec,cache,save=True)
    y=labels(ds,ds.split['val_unseen_parents'])
    prior=metrics(y[y>=0],atom_prior(ds))
    result=dict(steps=steps,best_step=beststep,normal=normal,prior=prior,checkpoint_sha256=sha(T/'best_decoration.pt'))
    write(T/'TEST_A.json',result)
    table(T/'classes.csv',[dict(method=k,label=lab,**m) for k,r in [('model',normal),('atom_prior',prior)] for lab,m in r['classes'].items()])
    for mode,label in [('zero','遮蔽口袋'),('shuffle','跨复合物打乱口袋')]:
        update('测试 B · '+label)
        other=shuffle(ds) if mode=='shuffle' else None
        m,_=validation(ds,enc,dec,[],mode,other)
        result[mode]=m
        result[mode+'_drop']={k:normal[k]-m[k] for k in ('pr_auc','macro_f1')}
        write(T/'TEST_B.json',result)
    update('测试 C · 三维挂接与碰撞检查')
    result['physical']=physical(ds,probs)
    write(T/'TEST_C.json',result['physical'])
    write(T/'RESULTS.json',result)
    return result

def run():
    update()
    gpu=read(T/'gpu0_before.json')
    assert gpu['index']==0 and gpu['name']=='NVIDIA A100-SXM4-80GB' and gpu['uuid']==os.environ['EXPECTED_GPU_UUID']
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and torch.cuda.device_count()==1,'CUDA device count or mask'
    torch.cuda.set_device(0)
    d=torch.cuda.get_device_properties(0)
    gpu.update(torch_uuid=str(d.uuid),torch_name=d.name,torch_version=str(torch.__version__),visible=os.environ['CUDA_VISIBLE_DEVICES'])
    write(T/'DEVICE.json',gpu)
    assert gpu['uuid'].removeprefix('GPU-')==str(d.uuid).removeprefix('GPU-') and d.name==gpu['name']
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    assert read(A/'GATE0.json')['pass_gate'] and sha(A/'VOCAB_LOCK.json')==read(A/'GATE0.json')['lock_sha256']
    assert sha(CKPT)==read(D/'logs/assets.json')[str(CKPT)]
    assert not (T/'train.jsonl').exists() and not (T/'SE3_DIAGNOSIS.json').exists()
    assert sha(T/'UNIT_TESTS.json')==sha(ARCHIVE/'UNIT_TESTS.json') and read(T/'STATE.json')['step']==0
    pinned={}
    for line in (D/'runs/stopped_005743/ARTIFACTS.sha256').read_text().splitlines():
        digest,relative=line.split('  ',1)
        p=D/relative
        if p.parent==A or (p.parent==T and p.name in {'SPLIT_AUDIT.json','cache.pkl','additional_pockets.sqlite','pairs.csv','parents.csv','rejected.csv'}):
            assert sha(p)==digest,relative
            pinned[relative]=digest
    write(T/'REUSED_INPUTS.json',pinned)
    update('加载冻结 SigmaDock EMA 与裸骨架缓存')
    ds=Dataset()
    enc=FrozenEncoder(CKPT,Path(os.environ['SIGMADOCK_CACHE']),DEVICE)
    dec=DecorationDecoder(enc.width).to(DEVICE)
    counts=torch.tensor(ds.audit['train']['labels'],dtype=torch.float32,device=DEVICE)
    w=(counts[0]/counts).sqrt().clamp(max=6.)
    config=dict(seed=SEED,device=DEVICE,batch=BATCH,steps=STEPS,interval=EVERY,early_stop=4,
        lr=.0003,wd=.0001,optimizer='AdamW cosine',clip=1.,weights=w.tolist(),width=enc.width,
        hidden=256,layers=3,heads=8,parameters=sum(p.numel() for p in dec.parameters()),
        selection='max mean(non-H AP, macro F1), earliest tie; patience reset by any individual record',
        jitter='p=.5; t uniform [.005,.05]; rigid rotvec std=t rad, translation std=3t A, otherwise t=.01 unperturbed',
        source={p.name:sha(p) for p in (D/'sigmadesign6').glob('*.py')})
    original=read(ARCHIVE/'CONFIG.json')
    assert all(config[k]==v for k,v in original.items() if k!='source')
    config.update(tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,
                  original_config_sha256=sha(ARCHIVE/'CONFIG.json'))
    write(T/'CONFIG.json',config)
    units(ds,enc,dec,w)
    report('运行中','开训前硬门控通过，训练与验证由独立作业执行。')
    steps,best,cache=train(ds,enc,dec,w)
    result=final_tests(ds,enc,dec,steps,best,cache)
    report('已完成',result=result)
    update('已完成')

def stop(sig,frame):
    raise InterruptedError(f'signal {sig}')
if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    try:run()
    except BaseException as err:
        detail=f"{STATE['stage']}，已完成 {STATE['step']} 步。{type(err).__name__} {err}"
        traceback.print_exc()
        update('已停止',detail=detail)
        report('已停止',detail)
        sys.exit(1)
