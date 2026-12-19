"""Fixed two 8k probes and two 20k / (20k+15k) training recipes."""
from base4 import *
from data4 import DataSet,Store,seed_all,backprop
from model4 import get_model,finite
from metrics4 import measure
from gpu4 import gpu
import numpy as np,torch,math,time,gzip,csv

def ckpt(tag):return R/f'best_{tag}.pt'
def param_digest(m):
    h=hashlib.sha256()
    for k,p in m.named_parameters():
        h.update(k.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def restore(tag,dev,expect):
    path=ckpt(tag)
    assert sha(path)==expect
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert saved['tag']==tag and saved['config']==sha(R/'CONFIG.json')
    model=get_model(saved['mode'])
    model.load_state_dict(saved['weights'],strict=True)
    assert saved['digest']==param_digest(model)
    return model.to(dev).eval()

def fit(tag,mode,train,val,store,dev,streams,cfg,source=None):
    assert not ckpt(tag).exists()
    steps,interval,lr,end=cfg['stages'][tag]
    seeds=cfg['random_streams']
    geo=tag=='GEOM'
    probe=tag in ('EqV2','GeomOnly')
    rng_init=seeds['probe_init' if probe else 'geom_init' if geo else 'formal_init']
    rng_train=seeds['probe_model' if probe else 'GEOM_model' if geo else tag[-1]+'_model']
    seed_all(rng_init)
    net=get_model(mode).to(dev) if source is None else restore('GEOM',dev,source['sha256'])
    initial=param_digest(net)
    if source:assert source['digest']==initial
    seed_all(rng_train)
    micro=cfg['microbatch']
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1.e-4,foreach=True)
    ids=streams['geom' if geo else 'cd'];drops=streams['drop'] if not geo else np.ones_like(ids,dtype=bool)
    record=dict(tag=tag,mode=mode,initial=initial,init_seed=rng_init if source is None else None,model_seed=rng_train,
       init_from=source['sha256'] if source else None,config=sha(R/'CONFIG.json'),updates=0,best=None,evaluations=[])
    file=R/f'curve_{tag}.json'
    write(file,record)
    start=time.monotonic()
    stage='Probe' if probe else '2'
    state(stage,f'{tag} 开始独立优化，预算 {steps} 步')
    net.train()
    with (R/'logs'/f'{tag}.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow(['step','lr','loss','nll','aux','grad_before_clip','elapsed_s'])
        for step in range(1,steps+1):
            rate=end+.5*(lr-end)*(1+math.cos(math.pi*(step-1)/(steps-1)))
            for g in opt.param_groups:g['lr']=rate
            opt.zero_grad(set_to_none=True)
            val4=backprop(net,train,ids[step-1],drops[step-1],store,dev,micro)
            opt.step()
            # One finite check on the new weights, without inspecting masked logits.
            vmax=torch.stack(torch._foreach_norm([p.detach() for p in net.parameters()],float('inf'))).amax()
            finite(val4,vmax)
            vals=val4.tolist()
            w.writerow([step,rate,*vals,time.monotonic()-start])
            record['updates']=step
            if step==1 or step%500==0:
                f.flush()
                state(stage,f'{tag} 已完成 {step} / {steps} 步',loss=vals[0],nll=vals[1],elapsed=time.monotonic()-start)
            if step%interval:continue
            m,_=measure(net,val,store,dev,micro,'Null' if geo else 'Real')
            score=m['geom_unseen' if geo else 'all']['macro']
            better=not record['best'] or score<record['best']['score']
            record['evaluations'].append(dict(step=step,lr=rate,seconds=time.monotonic()-start,score=score,improved=better,metrics=m))
            if better:
                meta=dict(step=step,score=score,digest=param_digest(net))
                tmp=ckpt(tag).with_suffix('.tmp')
                torch.save(dict(**meta,tag=tag,mode=mode,weights=net.state_dict(),config=record['config']),tmp)
                tmp.replace(ckpt(tag))
                record['best']=dict(**meta,sha256=sha(ckpt(tag)),file=ckpt(tag).name)
            write(file,record)
            state(stage,f'{tag} 第 {step} 步验证 NLL {score:.6f}，当前最佳第 {record["best"]["step"]} 步')
            net.train()
    assert record['updates']==steps
    return record

def evaluate_best(record,dev,val,store,cfg):
    tag=record['tag']
    model=restore(tag,dev,record['best']['sha256'])
    ms={};per={}
    for cond in ('Real','Null','Donor'):
        ms[cond],per[cond]=measure(model,val,store,dev,cfg['microbatch'],cond)
    assert ms['Real']['all']['macro']==record['best']['score']
    gap={k:ms[k]['all']['macro']-ms['Real']['all']['macro'] for k in ['Null','Donor']}
    path=R/f'paired_{tag}.json.gz'
    with gzip.GzipFile(str(path),mode='xb',mtime=0) as f:
        f.write(json.dumps(per,sort_keys=True,allow_nan=False).encode())
    return dict(metrics=ms,delta=gap,score=record['best']['score'],best=record['best'],
        paired=path.name,paired_sha=sha(path),initial=record['initial'],updates=record['updates'])

def run():
    assert (R/'logs/gates4.exit').read_text().strip()=='0' and read('UNIT_TESTS.json')['passed']
    assert read('BACKEND_SMOKE_TEST.json')['passed'] and assets()==read('INPUT_LOCK.json')
    cfg=read('CONFIG.json')
    assert sha(R/'STREAMS.json')==cfg['data_hash'] and sha(R/'batch_streams.npz')==read('STREAMS.json')['sha']
    assert cfg['effective_batch']==cfg['accumulation']*cfg['microbatch']==16
    dev=gpu('training')
    store=Store(also_train=True)
    cd,val,ge,gv=map(DataSet,['train','val_select','geom_train','geom_val'])
    with np.load(R/'batch_streams.npz') as f:streams=dict(f)
    def train(tag,mode,source=None):
        data=(ge,gv) if tag=='GEOM' else (cd,val)
        return fit(tag,mode,*data,store,dev,streams,cfg,source)
    probe={}
    for tag in ('EqV2','GeomOnly'):
        record=train(tag,tag)
        probe[tag]=evaluate_best(record,dev,val,store,cfg)
        write('FEATURE_PROBE_RESULTS.json',probe)
    a,b=probe.values()
    assert a['initial']==b['initial'] and a['updates']==b['updates']==8000
    diff=a['score']-b['score']
    choice=('EqV2' if (diff< -1.e-6 or (abs(diff)<=1.e-6 and a['delta']['Donor']>b['delta']['Donor'])) else 'GeomOnly')
    write('FEATURE_SELECTION.json',dict(input=choice,eq_minus_geom=diff,rule=cfg['choice'],
        source=sha(R/'FEATURE_PROBE_RESULTS.json'),weights_reused=False,all_nonpositive=all(x['delta']['Donor']<=0 for x in (a,b))))
    state('Probe',f'两组 8,000 步对照完成，选用 {choice}，正式训练重新初始化')
    arms={}
    for tag in ('Proposer_A','GEOM','Proposer_B'):
        rec=train(tag,choice,arms['GEOM']['best'] if tag=='Proposer_B' else None)
        arms[tag]=evaluate_best(rec,dev,val,store,cfg) if tag!='GEOM' else rec
        write('TRAINING_RESULTS.json',arms)
    assert sum(x['updates'] for x in [*arms.values(),*probe.values()])==71000
    assert assets()==read('INPUT_LOCK.json')
    state('2','71,000 步更新完成，各阶段仅保留最佳权重')
if __name__=='__main__':execute('train',run)
