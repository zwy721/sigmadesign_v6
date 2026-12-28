from validation import *
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,get_worker_info
import math,time

class Stream:
    def __init__(self,src,rank,n):self.src,self.rank,self.n=src,rank,n
    def __getitem__(self,j):return j,*self.src.draw(j,self.rank,self.n)

def worker(i):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    torch.set_num_threads(1)
    import multiprocessing as mp
    mp.current_process()._config['tempdir']='.work'
    src=get_worker_info().dataset.src
    src.link=db(GEOM/'cd_linker_bare.sqlite')
    src.pdb=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
    fragmentation._frag_torsion_cache.clear()
def stream(src,rank,n,start):
    return DataLoader(Stream(src,rank,n),batch_size=None,sampler=range(start,6001),num_workers=5,
        prefetch_factor=3,multiprocessing_context='fork',worker_init_fn=worker,collate_fn=lambda v:v,
        generator=torch.Generator().manual_seed(642061),timeout=300)

class Objective(nn.Module):
    def __init__(self,net,src,cfg):
        super().__init__()
        self.net,self.src,self.coeff=net,src,cfg['calibration']
    def forward(self,name,items,seed):
        if name=='pose':return combined(pose_loss(self.net,items),self.coeff)
        return AUX[name]*auxiliary(self.net,self.src,name,items,seed)

def reduce_once(params,loss):
    # Explicit packed sum: handle locally unused heads without reducing a second mask.
    grads=[p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    mask=loss.new_tensor([p.grad is not None for p in params])
    flat=torch._utils._flatten_dense_tensors([loss,mask,*grads])
    dist.all_reduce(flat)
    total,active,*means=torch._utils._unflatten_dense_tensors(flat.div_(3),[loss,mask,*grads])
    for p,g,used in zip(params,means,active.tolist()):
        p.grad=g if used else None
    return total

def chunks(items,costs,limit):
    start=used=0
    for i,c in enumerate(costs):
        check(c<=limit,'single graph over stress limit')
        if used+c>limit:
            yield items[start:i]
            start=i;used=0
        used+=c
    yield items[start:]

def train():
    rank=int(os.environ['LOCAL_RANK'])
    device=init(rank)
    seed_everything(642061)
    src=B1Source()
    last=TMP/'progress.pt'
    if not (R/'GATE0.json').exists():gate(src,device,rank)
    gate0=read('GATE0.json')
    check(gate0['passed'] is True,'Gate-0')
    fixed(R/'CONFIG.json',gate0['config'])
    cfg=read('CONFIG.json')
    check(cfg['devices']==list(UUID.values()),'wrong physical assignment')
    fixed(R/'CODE_LOCK.json',cfg['code'])
    fixed(R/'SPLIT_AUDIT.json',cfg['split_sha'])
    torch.cuda.empty_cache()
    net=trainable(load(device))
    allow_bf16(net)
    net.amp=cfg['bf16']
    model=DDP(Objective(net,src,cfg),device_ids=[rank],broadcast_buffers=False)
    ps=[p for p in net.parameters() if p.requires_grad]
    bb=[p for k,p in net.backbone.named_parameters() if p.requires_grad and not k.startswith('b1_anchor.')]
    bset=set(bb)
    opt=torch.optim.AdamW([dict(params=bb),dict(params=[p for p in ps if p not in bset])],weight_decay=.01,foreach=True)
    ema=[p.detach().clone() for p in ps]
    def save():
        if not rank:u1.save(last,dict(model=net.state_dict(),ema=ema,opt=opt.state_dict(),step=j,history=history,cfg=digest(cfg)))
    def evaluate():
        original=[p.detach().clone() for p in ps]
        with torch.no_grad():torch._foreach_copy_(ps,ema)
        history.append(validate(net,src,j,rank,history[0] if history else None))
        with torch.no_grad():torch._foreach_copy_(ps,original)
        if not rank:write('VALIDATION.json',history)
        precision(True);net.train()
    j=0;history=[]
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        check(state['cfg']==digest(cfg),'resume drift')
        net.load_state_dict(state['model'],strict=True)
        opt.load_state_dict(state['opt'])
        for p,g in zip(ema,state['ema'],strict=True):p.copy_(g)
        j=state['step'];history=state['history']
        del state
    else:
        evaluate()
        save()
    precision(True);net.train()
    n=cfg['n']
    cap=sum(gate0['stress'][-1]['P'])
    timer=time.monotonic()
    start=j
    torch.cuda.reset_peak_memory_stats()
    for step,examples,rows in stream(src,rank,n,j+1):
        check(step==j+1 and len(examples)==len(rows)==n,'stream')
        factor=step/300 if step<=300 else .1+.45*(1+math.cos(math.pi*(step-300)/5700))
        for group,lr in zip(opt.param_groups,[cfg['bb'],cfg['heads_anchor']]):group['lr']=lr*factor
        opt.zero_grad(set_to_none=True)
        seed=642061+step*3+rank
        seed_everything(seed)
        task=list(AUX)[(step-1)%4]
        loss=torch.zeros((),device=device)
        with model.no_sync():
            for name,items,costs in [('pose',examples,[x.P+x.N for x in examples]),
                     (task,rows,[len(src.pocket(r['pocket'])['graph']['x'])+48 for r in rows])]:
                for part in chunks(items,costs,cap):
                    value=model(name,part,seed)*(len(part)/n)
                    value.backward()
                    loss+=value.detach()
        total=reduce_once(ps,loss)
        gn=nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        finite(total)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(ema,ps,.004)
        j=step
        if j%50==0 or j==start+1:
            stats=memory(rank)
            write(TMP/f'memory{rank}.json',dict(step=j,**stats))
            if not rank:status('TRAIN',step=j,n=n,loss=total.item(),norm=gn.item(),memory=stats,seconds=(time.monotonic()-timer)/(j-start))
        if j%1000==0:evaluate()
        if j%100==0 or j in [1,10,50]:save()
    check([v['step'] for v in history]==list(range(0,6001,1000)),'validation coverage')
    if not rank:
        eligible=[v for v in history[1:] if v['eligible']]
        check(bool(eligible),'V1 no eligible EMA')
        best=min(eligible,key=lambda v:(v['score'],v['step']))
        fixed(TMP/best['file'],best['sha256'])
        pin('DECISION_LOCK.json',dict(**best,curve_sha=sha(R/'VALIDATION.json'),config_sha=gate0['config']))
        status('LOCKED',step=best['step'])
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':train()
