"""Two-stage training. Load this module only after the audited hard gates."""
import json, math, time
import numpy as np
import torch
from torch_geometric.data import Batch
from safety import R,TMP,check,write,read,status,sha
from gates import SEED
from runtime import verify_ownership
from objectives import (pose,finite,seed_everything,linker_task,editor_task,deco_task,bag_task)
from unified_model import SCALE

@torch.no_grad()
def trajectory(net,examples,grid=None):
    """Full 17-step unguided reverse diffusion. Outputs and validation references are in the same protein frame."""
    d=net.denoiser
    batch=Batch.from_data_list([x.graph.clone() for x in examples]).to(next(net.parameters()).device)
    pos0,T0,R0,n=d._get_initial_states(batch)
    dev=pos0.device
    T,rot=d.diffuser.sample_ref(len(T0),dev)
    times=(torch.linspace(1.,.01,18,device=dev) if grid is None else
           torch.tensor(grid['time'],dtype=torch.float32,device=dev))
    for k,(now,after) in enumerate(zip(times[:-1],times[1:])):
        pos=d._apply_transformations(pos0,batch,T0,R0,rot,T)
        batch=d._update_batch(batch,pos0,pos)
        f,idx=d._compute_forces(batch,now.expand(len(n)))
        args=d._compute_fragment_dynamics(batch=batch,R_t=rot,R0=R0,T_t=T,lig_forces=f,forces_idxs=idx)
        updates=d._predict_fragment_updates(*args)
        scores=d._compute_scores({'T_t':T,'R_t':rot},updates,now.expand(len(T)))
        finite(*scores.values())
        extra={} if grid is None else dict(noise_scale=now.new_tensor(grid['noise'][k]))
        T,rot=d.diffuser.reverse(T,rot,scores['pred_T_score'],scores['pred_R_score'],now,now-after,**extra)
        finite(T,rot)
    xyz=d._apply_transformations(pos0,batch,T0,R0,rot,T)*SCALE
    return [a[x.P:x.P+x.N].cpu()+x.graph.pocket_com for x,a in
            zip(examples,xyz.split([len(x.graph.x) for x in examples]),strict=True)]

def calibrate(pred):
    p,y=np.array(pred).T
    best=(-1.,1.)
    for t in np.linspace(.01,.99,99):
        call=p>=t
        f1=2.*(call*y).sum()/max(1.,call.sum()+y.sum())
        best=max(best,(float(f1),float(t)))
    return best[1]

@torch.no_grad()
def validate(net,src,step):
    net.eval()
    seed_everything(SEED+80000)
    rng=np.random.default_rng(SEED+80000)
    rows=src.rows['val_select'][:128]
    metrics={k:[] for k in ('pose','trajectory','linker','editor','deco','bag')}
    pred=[]
    for i in range(0,len(rows),2):
        sub=rows[i:i+2]
        ex=[src.pose(r,False) for r in sub]
        native,clash=pose(net,ex)
        metrics['pose'].append(native.item())
        if i<32:
            xyz=trajectory(net,ex)
            for a,x in zip(xyz,ex):
                ref=x.graph.ref_pos[x.P:x.P+x.N]
                metrics['trajectory'].append((a-ref).square().sum(-1).mean().sqrt().item())
        metrics['linker'].append(linker_task(net,src,[src.record(r) for r in sub],rng).item())
        loss,scores=editor_task(net,src,sub,[j%3 for j in (i,i+1)],rng,'val_select',True)
        metrics['editor'].append(loss.item())
        pred.extend(scores)
        metrics['deco'].append(deco_task(net,src,sub,None).item())
        metrics['bag'].append(bag_task(net,src,sub,rng).item())
    check(all(np.isfinite(v).all() for v in metrics.values()),'NaN validation')
    return dict(step=step,ema=step>4000,threshold=calibrate(pred),val_count=128,trajectory_count=32,
                **{k:float(np.mean(v)) for k,v in metrics.items()})

def schedule(step):
    j=step-4000
    if j<=0:
        return 0.,3e-4
    def cos(peak,fraction):
        return 1e-6+(peak-1e-6)*.5*(1+math.cos(math.pi*fraction))
    lr=2e-5*j/500 if j<=500 else cos(2e-5,(j-500)/11500)
    return lr,cos(1.5e-4,(j-1)/11999)

def save(path,obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)

def task_plan(step):
    # Integer samples: 32 pose anchors in every 80 examples. No anchor-free
    # step after thaw. Link and editor counters span microbatch boundaries.
    j=step-4001
    if j<0:
        return [0,4,4,4,4],(step-1)*4,(step-1)*4
    extra=int(j%5 in (2,4))
    return [6+extra,4-extra,2,2,2],(j//5)*18+(j%5)*4-int(j%5>2),j*2

def run_step(net,src,step,cfg):
    seed_everything(SEED+step)
    rng=np.random.default_rng(SEED+step)
    sizes,il,ie=task_plan(step)
    out={}
    for task,(name,count,weight) in enumerate(zip(('pose','linker','editor','deco','bag'),sizes,cfg['stage2_weights'])):
        if count==0:
            continue
        if step<=4000:weight=1.
        total=0.
        for offset in range(0,count,cfg['micro']):
            size=min(cfg['micro'],count-offset)
            rows=[src.rows['train'][i] for i in rng.integers(len(src.rows['train']),size=size)]
            if task==0:
                anchor,bondi=pose(net,[src.pose(r) for r in rows])
                loss=anchor+cfg['bondi_weight']*bondi
            elif task==1:
                records=[src.geom_record(rng) if (il+offset+k)%8==7 else src.record(r) for k,r in enumerate(rows)]
                loss=linker_task(net,src,records,rng)
            elif task==2:
                kinds=[(0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0,1)[(ie+offset+k)%20] for k in range(size)]
                loss=editor_task(net,src,rows,kinds,rng,'train')
            elif task==3:
                loss=deco_task(net,src,rows,rng)
            else:
                loss=bag_task(net,src,rows,rng)
            finite(loss)
            (loss*weight*size/count).backward()
            total+=loss.item()*size/count
        out[name]=total
    return out

def train(net,src,cfg):
    check(read('UNIT_TESTS.json')['passed'] and not (R/'STOP.json').exists(),'incomplete preflight')
    last=TMP/'progress.pt'
    healthy=TMP/'healthy.pt'
    device=next(net.parameters()).device
    restore=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
    step=restore['step'] if restore else 0
    curves=restore['curves'] if restore else []
    best=restore['best'] if restore else {}
    bad=restore['bad'] if restore else 0
    cuts=restore['cuts'] if restore else 0
    policy=cfg['recovery']
    if restore:
        net.load_state_dict(restore['model'])
    heads=[p for k,p in net.named_parameters() if not k.startswith('denoiser.')]
    ema=None
    opt=None
    def snapshot():
        return dict(step=step,model=net.state_dict(),opt=opt.state_dict() if opt else None,ema=ema)
    def checkpoint():
        save(last,dict(**snapshot(),curves=curves,best=best,bad=bad,cuts=cuts))
    def restore_joint(state):
        nonlocal step,ema
        step=state['step']
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        ema={k:v.to(device) for k,v in state['ema'].items()}
    def rank(v):
        return (0,v['selection_score']) if v['eligible'] else (1,max(v['ratios'].values()),v['selection_score'])
    def evaluate():
        nonlocal bad,cuts
        live=None
        if ema is not None:
            live={k:v.detach().cpu() for k,v in net.state_dict().items()}
            net.load_state_dict(ema)
        status('VALIDATE',step=step,ema=ema is not None)
        v=validate(net,src,step)
        root=curves[0] if curves else v
        ratios={k:v[k]/root[k] for k in ('pose','trajectory')}
        score=sum(v[k]/root[k] for k in ('linker','editor','deco'))/3
        v.update(ratios=ratios,selection_score=score,eligible=step>0 and max(ratios.values())<=1.05,
                 lr_reductions=cuts,index=len(curves))
        phase='frozen' if step<=4000 else 'joint'
        if step and (phase not in best or rank(v)<rank(best[phase])):
            best[phase]=v
            file='stage1_frozen_best.pt' if phase=='frozen' else 'best_unified.pt'
            save(R/file,dict(model=net.state_dict(),hp=net.hp,metrics=v))
        curves.append(v)
        if live is not None:
            net.load_state_dict(live)
            bad=bad+1 if max(ratios.values())>1.15 else 0
            if not bad:
                save(healthy,snapshot())
            elif bad>=2 and cuts<2:
                before=step
                restore_joint(torch.load(healthy,map_location='cpu',weights_only=False))
                cuts+=1
                bad=0
                v['rollback_to']=step
                status('ROLLBACK',previous_step=before,step=step,backbone_scale=.5**cuts)
        write('VAL_CURVES.jsonl',''.join(json.dumps(x,allow_nan=False)+'\n' for x in curves))
        verify_ownership()
        checkpoint()
    if not curves:
        evaluate()
    for lo,hi in ((1,4000),(4001,16000)):
        if step>=hi:continue
        frozen=lo==1
        net.backbone.requires_grad_(not frozen)
        opt=torch.optim.AdamW([dict(params=net.backbone.parameters(),lr=0.),dict(params=heads,lr=3e-4)],
                              weight_decay=1e-4)
        if not frozen:
            if restore and restore['ema'] is not None:
                restore_joint(restore)
            else:
                ema={k:v.detach().clone() for k,v in net.state_dict().items()}
                save(healthy,snapshot())
        elif restore and restore['opt'] is not None:
            opt.load_state_dict(restore['opt'])
        restore=None
        since=time.monotonic()
        completed=0
        status('STAGE1' if frozen else 'STAGE2',step=step,backbone_frozen=frozen,micro=cfg['micro'],bag='detach')
        while step<hi:
            step+=1
            net.train()
            if frozen:net.backbone.eval()
            opt.zero_grad(set_to_none=True)
            lrb,lrh=schedule(step)
            lrs=(lrb*.5**cuts*policy['lr_scale'],lrh*policy['lr_scale'])
            for group,lr in zip(opt.param_groups,lrs):
                group['lr']=lr
            losses=run_step(net,src,step,cfg)
            g=torch.nn.utils.clip_grad_norm_(net.parameters(),policy['clip'],error_if_nonfinite=True)
            finite(g)
            opt.step()
            if not frozen:
                with torch.no_grad():
                    targets=[];updates=[]
                    for k,v in net.named_parameters():
                        targets.append(ema[k]);updates.append(v)
                    torch._foreach_lerp_(targets,updates,.001)
            completed+=1
            if completed==1 or step%50==0:
                verify_ownership()
                status('STAGE1' if frozen else 'STAGE2',step=step,losses=losses,lr=lrs,
                    gradient_norm=g.item(),bag='detach',seconds_per_step=(time.monotonic()-since)/completed)
            if step%2000==0:evaluate()
            elif step%100==0:checkpoint()
    check('joint' in best and 'frozen' in best,'missing selection candidates')
    write('DECISION_LOCK.json',dict(best=best,fallback=not best['joint']['eligible'],lr_reductions=cuts,
                                   weights={n:sha(R/n) for n in ('stage1_frozen_best.pt','best_unified.pt')}))
    status('TRAINED',best_step=best['joint']['step'])
