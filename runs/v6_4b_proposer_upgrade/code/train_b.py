"""Three 10k training runs. The shared test panel has no code path here."""
from common_b import (R, A, RECIPES, GEOM, bind, locks, oldread, read, sha, state, write,
                      execute, assets)
from gpu4 import gpu
from recipe_b import model,backprop
from model4 import finite
from data4 import seed_all,Store,DataSet
from train4 import param_digest
from gates_b import gates
from metrics4 import measure
import torch,numpy as np,time,csv,math

def fit(tag,cd,geo,val,store,dev,streams,cfg):
    n,interval,lr,end=cfg['stages'][tag]
    nc,ng=cfg['ratio'][tag]
    rng=cfg['random_streams']
    seed_all(rng['init'])
    pretrained=tag!=RECIPES[0]
    net=model(dev,'GEOM' if pretrained else None)
    initial=param_digest(net)
    if pretrained:assert initial==oldread('TRAINING_RESULTS.json')['GEOM']['best']['digest']
    seed_all(rng['model'])
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=cfg['wd'],foreach=True)
    path=R/f'best_{tag}.pt'
    curve=R/f'curve_{tag}.json'
    assert not path.exists() and not curve.exists()
    rec=dict(tag=tag,mode='EqV2',initial=initial,init_from=GEOM if pretrained else None,
             updates=0,best=None,config=sha(R/'CONFIG.json'),evaluations=[])
    write(curve,rec)
    t0=time.monotonic()
    state('2',f'{tag} 从独立优化器开始 10,000 步，CD / GEOM 为 {nc} / {ng}')
    net.train()
    with (R/'logs'/f'{tag}.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['step','lr','loss','smoothed','aux','gradient_norm','elapsed_s'])
        for step in range(1,n+1):
            rate=end+.5*(lr-end)*(1+math.cos(math.pi*(step-1)/(n-1)))
            for g in opt.param_groups:g['lr']=rate
            opt.zero_grad(set_to_none=True)
            values=backprop(net,cd,geo,store,streams['cd'][step-1,:nc],streams['drop'][step-1,:nc],
                            streams['geom'][step-1,:ng],step,dev)
            opt.step()
            vmax=torch.stack(torch._foreach_norm([p.detach() for p in net.parameters()],float('inf'))).amax()
            finite(values,vmax)
            vals=values.tolist()
            rec['updates']=step
            w.writerow([step,rate,*vals,time.monotonic()-t0])
            if step==1 or step%250==0:
                f.flush()
                state('2',f'{tag} 第 {step} / {n} 步',loss=vals[0],elapsed=time.monotonic()-t0)
            if step%interval:continue
            results,_=measure(net,val,store,dev,16,'Real')
            assert results['double_unseen']['units']==2361 and results['all']['units']==5103
            score=results['double_unseen']['macro']
            all_score=results['all']['macro']
            assert math.isfinite(score) and math.isfinite(all_score)
            improve=rec['best'] is None or score<rec['best']['score']
            rec['evaluations'].append(dict(step=step,lr=rate,score=score,all=all_score,improved=improve,
                                          seconds=time.monotonic()-t0,metrics=results))
            if improve:
                meta=dict(step=step,score=score,all=all_score,digest=param_digest(net))
                tmp=path.with_suffix('.tmp')
                torch.save(dict(**meta,tag=tag,mode='EqV2',config=rec['config'],weights=net.state_dict()),tmp)
                tmp.replace(path)
                rec['best']=dict(**meta,sha256=sha(path),file=path.name)
            write(curve,rec)
            state('2',f"{tag} 第 {step} 步双未见 NLL {score:.6f}，全体 {all_score:.6f}，当前最佳第 {rec['best']['step']} 步")
            net.train()
    assert rec['updates']==10000 and sha(path)==rec['best']['sha256']
    return rec

def run():
    locks()
    cfg=read('CONFIG.json')
    assert sha(R/'TRAIN_CODE.sha256')==cfg['training_lock'] and sha(R/'STREAMS.json')==cfg['data_hash']
    assert sha(R/'batch_streams.npz')==read('STREAMS.json')['sha']
    assert read('WITNESS_UPGRADE_TESTS.json')['development_passed']
    assert read('CACHE_AUDIT.json')['pockets']==79541 and read('INPUT_LOCK.json')['assets']==assets()
    assert not (R/'ERROR.json').exists() and not (R/'TRAINING_RESULTS.json').exists()
    assert not any(R.glob('*.pt')) and (A/'best_GEOM.pt').is_file()
    dev=gpu('gates+train')
    state('2-gates','物理卡与逻辑卡核验通过，装载既有只读缓存并执行开训门控')
    bind()
    store=Store(also_train=True)
    cd,geo,val=map(DataSet,['train','geom_train','val_select'])
    gates(cd,geo,store,dev)
    assert read('UNIT_TESTS.json')['passed']
    with np.load(R/'batch_streams.npz') as f:streams=dict(f)
    arms={}
    for tag in RECIPES:
        arms[tag]=fit(tag,cd,geo,val,store,dev,streams,cfg)
        write('TRAINING_RESULTS.json',arms)
    assert sum(x['updates'] for x in arms.values())==30000
    assert arms[RECIPES[1]]['initial']==arms[RECIPES[2]]['initial']
    assert read('INPUT_LOCK.json')['assets']==assets()
    state('2','三臂共完成 30,000 步，每臂保留一个双未见最佳权重')
if __name__=='__main__':execute('2',run)
