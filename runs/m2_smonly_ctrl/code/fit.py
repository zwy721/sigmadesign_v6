from safety import *
import time,sys,os,datetime
import torch
rank=int(os.environ.get('LOCAL_RANK','0'))
world=int(os.environ.get('WORLD_SIZE','1'))
ids=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
assert len(ids)==world and set(ids)<={'5','6','7'}
torch.cuda.set_device(rank)
device=torch.device('cuda',rank)
props=torch.cuda.get_device_properties(device)
card=next(i for i in read('DEVICES.json')['cards'] if i['index']==int(ids[rank]))
check('GPU-'+str(props.uuid).removeprefix('GPU-')==card['uuid'],'card UUID')
def refresh():
    free,_=torch.cuda.mem_get_info(device)
    limit=(free+torch.cuda.memory_reserved(device)-11*2**30)/props.total_memory
    if limit<=0:raise torch.cuda.OutOfMemoryError('shared memory reserve')
    torch.cuda.set_per_process_memory_fraction(min(limit,.87),device)
refresh()
for k in ('flash','mem_efficient','cudnn'):getattr(torch.backends.cuda,'enable_'+k+'_sdp')(False)
check(torch.arange(5.,device=device).square().sum().item()==30,'selftest')
print('CUDA_OK',ids[rank],props.uuid,flush=True)
from stream import *
from unified_model import UnifiedModel
import train as u1
from torch.nn.parallel import DistributedDataParallel as DDP
if world>1:dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=15),device_id=device)
def barrier():
    if world>1:dist.barrier(device_ids=[rank])
def lr(j,cuts):
    def cos(f):return .1+.45*(1+math.cos(math.pi*f))
    return [3.5e-5*(j/500 if j<=500 else cos((j-500)/13500))*.5**cuts,1.6e-4*cos((j-1)/13999)]

@torch.no_grad()
def validate(net,src,j,curves,cuts):
    precision(False)
    net.eval()
    seed_everything(BASE_SEED)
    original=u1.trajectory
    rmsds=[]
    def measure(model,ex):
        xyz=original(model,ex)
        for a,x in zip(xyz,ex):
            rmsds.append((a-x.graph.ref_pos[x.P:x.P+x.N]).square().sum(-1).mean().sqrt().item())
        return xyz
    status('VALIDATE',step=j)
    with patch.object(fragmentation,'_frag_torsion_cache',{}),patch.object(u1,'trajectory',measure):
        sm=u1.validate(net,src,j)
    check(len(rmsds)==32 and abs(np.mean(rmsds)-sm['trajectory'])<1e-6,'trajectory')
    sm.update(ema=j>0,hits=sum(v<2. for v in rmsds),rmsds=rmsds)
    base=curves[0]['sm'] if curves else sm
    ratios={k:sm[k]/base[k] for k in ['pose','trajectory','linker','editor','deco']}
    ratios['heads']=sum(ratios[k] for k in TASKS[:3])/3
    hard=[ratios[k] for k in ['pose','trajectory','heads']]
    lost=base['hits']-sm['hits']
    path=TMP/f'sm_only_{j}.pt'
    u1.save(path,dict(hp=net.hp,model=net.state_dict(),step=j))
    return dict(step=j,sm=sm,ratios=ratios,lost_hits=lost,sm_ok=max(hard)<=1.05 and lost<=1,
        bad=max(hard)>1.15,excess=sum(max(0,x-1.05) for x in hard)+max(0,lost-1)/32,
        score=sum(hard[:2])/2,path=path.name,sha256=sha(path),cuts=cuts)

def gate(net,model,src):
    precision(False)
    net.eval()
    b=Stream(src)[2]
    params=list(net.parameters())
    net.zero_grad(set_to_none=True)
    if rank==0 and world==3:
        single=step(Objective(net),src,b,0,1,8,reference=True)
        grad=[p.grad.detach().clone() if p.grad is not None else None for p in params]
        net.zero_grad(set_to_none=True)
    barrier()
    loss=step(model,src,b,rank,world,8)
    norm=torch.nn.utils.clip_grad_norm_(params,float('inf'),error_if_nonfinite=True)
    if rank==0:
        g=dict(mode='DDP' if world==3 else 'single',step=2,task='pose+editor',pose=6,aux=8,fp32=True,
            start=sha(CKPT),backbone_tensors=948,loss=loss.item(),norm=norm.item(),
            reference='One GPU, global denominators, replay identical 2+2+2 and 3+3+2 random graph kernels to eliminate stochastic frame differences')
        if world>1:
            diffs=[(p.grad-x).abs().max() if x is not None and p.grad is not None else
                   (p.grad if x is None else x).abs().max() for p,x in zip(params,grad) if x is not None or p.grad is not None]
            g.update(single=single.item(),grad_max_abs=torch.stack(diffs).max().item(),loss_abs=abs(loss.item()-single.item()))
        g['passed']=g.get('grad_max_abs',0)<1e-4 and g.get('loss_abs',0)<1e-4 and norm.item()>0
        write('GATE0_CTRL.json',g)
        print('GATE',g,flush=True)
    barrier()
    check(read('GATE0_CTRL.json')['passed'],'DDP discrepancy')
    net.zero_grad(set_to_none=True)

def train():
    cfg=read('CONFIG.json')
    fixed(CKPT,cfg['sha256'])
    fixed(R/'SPLIT_AUDIT.json',cfg['split'])
    precision(False)
    seed_everything(BASE_SEED)
    net=UnifiedModel.load(CKPT,device).requires_grad_(True)
    net.denoiser.diffuser._so3_diffuser.set_device(device)
    bb=list(net.backbone.parameters())
    check(len(bb)==948 and not net.hp['equiformer_config'].get('ligand_ligand_interactions',False),'backbone')
    params=list(net.parameters())
    base=[p.detach().clone() for p in bb]
    nparam=sum(p.numel() for p in base)
    src=Source()
    model=Objective(net)
    if world==3:model=DDP(model,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=True)
    micro=int(os.environ.get('MICRO',8))
    gate(net,model,src)
    last=TMP/'progress.pt'
    good=TMP/'healthy.pt'
    set_bb=set(bb)
    opt=torch.optim.AdamW([dict(params=bb),dict(params=[p for p in params if p not in set_bb])],
                           lr=1e-4,weight_decay=.01,foreach=True)
    ema=[p.detach().clone() for p in params]
    def store(path):
        if rank==0:u1.save(path,dict(model=net.state_dict(),opt=opt.state_dict(),ema=ema,j=j,cuts=cuts,bad=bad,
                                    curves=curves,config=digest(cfg),micro=micro))
    def restore(path):
        obj=torch.load(path,map_location='cpu',weights_only=False)
        check(obj['config']==digest(cfg),'config drift')
        net.load_state_dict(obj['model'],strict=True)
        opt.load_state_dict(obj['opt'])
        for x,y in zip(ema,obj['ema'],strict=True):x.copy_(y)
        return obj['j'],obj['cuts'],obj['bad'],obj['curves']
    def evaluate():
        if rank==0:
            save=[p.detach().clone() for p in params]
            with torch.no_grad():torch._foreach_copy_(params,ema)
            v=validate(net,src,j,curves,cuts)
            with torch.no_grad():torch._foreach_copy_(params,save)
            write(TMP/'eval.json',v)
            write('VAL_CURVES.jsonl',''.join(json.dumps(x)+'\n' for x in curves+[v]))
            status('VALIDATED',step=j,score=v['score'],ok=v['sm_ok'],hits=v['sm']['hits'],threshold=v['sm']['threshold'])
        barrier()
        curves.append(read(TMP/'eval.json'))
        precision(True)
        net.train()
    if last.exists():j,cuts,bad,curves=restore(last)
    else:
        j=cuts=bad=0
        curves=[]
        evaluate()
        store(last)
        store(good)
    while j<14000:
        net.train()
        precision(True)
        timer=time.monotonic()
        start=j
        for b in loader(src,j+1):
            check(b.i==j+1,'step')
            refresh()
            opt.zero_grad(set_to_none=True)
            for pg,v in zip(opt.param_groups,lr(b.i,cuts)):pg['lr']=v
            loss=step(model,src,b,rank,world,micro)
            with torch.no_grad():
                for p in bb:
                    if p.grad is None:p.grad=torch.zeros_like(p)
                torch._foreach_add_([p.grad for p in bb],torch._foreach_sub(bb,base),alpha=1e-4/nparam)
            gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():torch._foreach_lerp_(ema,params,.002)
            j+=1
            if not rank and (j%50==0 or j-start<5):
                status('TRAIN',step=j,world=world,micro=micro,loss=loss.item(),grad=gn.item(),lr=lr(j,cuts),
                    avg_s=(time.monotonic()-timer)/(j-start),peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            if j%2000==0:
                evaluate()
                bad=bad+1 if curves[-1]['bad'] else 0
                if not bad:store(good)
                if bad>=2 and cuts<2:
                    old=j,cuts,curves
                    j,_,bad,curves=restore(good)
                    cuts=old[1]+1
                    if not rank:
                        write(TMP/f'withdrawn_{cuts}.json',old[2])
                        write('RECOVERY.json',read('RECOVERY.json')+[dict(rollback=old[0],restored=j,cuts=cuts)])
                    store(last)
                    barrier()
                    break
            if j%100==0:store(last)
    barrier()
    if not rank:
        options=[v for v in curves[1:] if v['sm_ok']]
        best=min(options or curves[1:],key=lambda v:(v['excess'],v['score'],-v['sm']['hits'],v['ratios']['heads'],-v['step']))
        check([v['step'] for v in curves]==list(range(0,14001,2000)),'budget')
        dest=TMP/'best_smonly_ctrl.pt'
        shutil.copyfile(TMP/best['path'],TMP/'winner.part')
        (TMP/'winner.part').replace(dest)
        fixed(dest,best['sha256'])
        lock=dict(winner=best,sha256=sha(dest),threshold=best['sm']['threshold'],fallback=not options,
                  eligible=[v['step'] for v in options],curves=sha(R/'VAL_CURVES.jsonl'),world=world,micro=micro)
        write('CONFIG.json',dict(cfg,threshold=lock['threshold'],locked_step=best['step'],world=world,micro=micro))
        write('DECISION_LOCK.json',lock)
        status('LOCKED',step=j,winner=best['step'],threshold=lock['threshold'])
    barrier()
    if world>1:dist.destroy_process_group()
if __name__=='__main__':train()
