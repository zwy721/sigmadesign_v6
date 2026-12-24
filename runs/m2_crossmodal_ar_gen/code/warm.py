"""Gate-0 and synchronous three-rank warm start. No gradient collective during retryable work."""
from device_m2 import *
from gate_m2 import *
from fit_m2 import config,validate,assess,optimizer,lr
from dataset import Source
from train import save
from torch.nn.parallel import DistributedDataParallel as DDP
from torch import distributed as dist

class Heads(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.seq=net.pep_bag_head
        self.edit=net.pep_editor_head
    def forward(self,ready):
        # All head gradients have accumulated locally. Touch every DDP bucket once,
        # including null token parameters not used on every rank.
        return ready.sum()+sum(p.flatten()[0]*0. for p in self.parameters())

def update(net,ddp,opt,batch,micro,step):
    dev=next(net.parameters()).device
    flag=torch.zeros(1,device=dev)
    while True:
        opt.zero_grad(set_to_none=True)
        flag.zero_()
        try:
            refresh()
            with ddp.no_sync():
                losses=backward(net,None,batch,0,micro)
        except RuntimeError as exc:
            if not oom_error(exc):raise
            flag.fill_(1)
        dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        if not flag.item():break
        clear(net)
        if not RANK:recovery('same warm batch',step=step,micro=micro)
        if micro==1:time.sleep(25)
        micro=max(1,micro//2)
    ddp(flag).backward()
    gn=torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=True)
    finite(gn)
    opt.step()
    return micro,losses,gn.item()

def sync_trial(net,data,micro,dev):
    opt=optimizer(net,1)
    ddp=DDP(Heads(net),device_ids=[RANK],broadcast_buffers=False)
    probes=[]
    for j in [1,2]:
        micro,_,gn=update(net,ddp,opt,data[j],micro,j)
        values=torch.cat([p.detach().flatten() for p in ddp.parameters()])
        finite(values)
        root=values.clone()
        dist.broadcast(root,0)
        delta=(root-values).abs().max()
        dist.all_reduce(delta,op=dist.ReduceOp.MAX)
        check(gn>0 and delta.item()==0.,'DDP mismatch')
        probes.append(dict(step=j,max_diff=delta.item(),grad=gn))
    return probes,micro

def gate(net,data,grid,dev,record):
    target=R/'GATE0_M2.json'
    if target.exists() and read(target)['passed']:
        q=read(target)
        fixed(R/'SPLIT_AUDIT.json',q['split'])
        return q
    out=dict(passed=False,split=sha(R/'SPLIT_AUDIT.json'),init=SHA,tf32=False,AMP=False)
    if not RANK:
        out['full_mask']=masked(data.lib,net)
        out['transforms']=parity(dev,net,data)
        rows=[t for r in out['transforms'] for t in r['se3']]
        out['max_force']=max(t['force'] for t in rows)
        out['max_head']=max(max(t['heads'].values()) for t in rows)
        write(target,out)
        check(len(rows)==18 and out['max_force']<1e-4 and out['max_head']<1e-5,'SE(3) gate')
        status('SYMMETRY_PASS',max_force=out['max_force'],max_head=out['max_head'])
    dist.barrier()
    micro=4
    while True:
        try:
            seed_everything(BASE_SEED)
            refresh()
            stats,alpha=stress(net,data,micro)
            break
        except RuntimeError as exc:
            if not oom_error(exc):raise
            recovery('gate pressure',device=RANK+5,previous=micro)
        clear(net)
        if micro==1:time.sleep(20)
        micro=max(1,micro//2)
    record.update(stress=stats,free_after_GiB=torch.cuda.mem_get_info(dev)[0]/2**30)
    write(W/f'gate_{RANK}.json',record)
    sz=torch.tensor(micro,device=dev)
    dist.all_reduce(sz,op=dist.ReduceOp.MIN)
    micro=int(sz)
    if not RANK:
        out.update(devices=[read(W/f'gate_{j}.json') for j in range(3)],calibration=alpha,stress=dict(stats,micro=micro))
        write(target,out)
        net.stage(0)
        out['smoke']=smoke(net,data.lib,grid)
        write(target,out)
    dist.barrier()
    probes,micro=sync_trial(net,data,micro,dev)
    if not RANK:
        out.update(passed=True,ddp=probes)
        out['stress']['micro']=micro
        write(target,out)
        status('GATE_PASS',micro=micro,steps=probes)
    dist.barrier()
    return read(target)

def launch():
    preflight()
    check(int(os.environ['WORLD_SIZE'])==3 and not LOCK.exists(),'warm scope')
    dev,record=setup(RANK+5,True)
    dist.init_process_group('nccl',device_id=dev,timeout=datetime.timedelta(minutes=60))
    seed_everything(BASE_SEED)
    grid=read(P2/'CONFIG.json')['grid']
    data=Mixed(Library(),Source())
    net=load_model(dev)
    g=gate(net,data,grid,dev,record)
    check(g['passed'] and len(g['ddp'])==2,'incomplete Gate-0')
    clear(net)
    del net
    seed_everything(BASE_SEED)
    net=load_model(dev)
    cfg=config(g,grid)
    if not RANK:pin('CONFIG.json',json.loads(json.dumps(cfg)))
    dist.barrier()
    hp=sha(R/'CONFIG.json')
    micro=g['stress']['micro']
    path=W/'warm.pt'
    log=R/'VAL_CURVES.jsonl'
    curves=[]
    start=0
    opt=optimizer(net,1)
    if path.exists():
        obj=torch.load(path,map_location='cpu',weights_only=False)
        check(obj['config']==hp,'restart linkage')
        net.load_state_dict(obj['model']);opt.load_state_dict(obj['opt'])
        start=obj['i'];micro=min(micro,obj['micro']);curves=obj['curves']
        del obj
    def snapshot(i):
        save(path,dict(model=net.state_dict(),opt=opt.state_dict(),config=hp,i=i,micro=micro,curves=curves))
    if not RANK and not curves:
        v=validate(net,data,0,grid)
        assess(v,curves);curves.append(v)
        write(log,json.dumps(v)+'\n')
        snapshot(0)
        status('BASELINE',hits=v['sm']['hits'],pep=v['pep'])
    dist.barrier()
    net.stage(1);precision(True)
    ddp=DDP(Heads(net),device_ids=[RANK],broadcast_buffers=False)
    t0=time.monotonic()
    if start<N1:
        stream=loader(data,start+1)
        it=iter(stream)
        for i in range(start+1,N1+1):
            batch=next(it)
            check(batch.i==i and batch.tasks['pep_edit'][0][0].graph.x.is_pinned(),'prefetch order')
            safe.STEP=i
            opt.param_groups[0]['lr']=lr(i,0)[0]
            micro,loss,gn=update(net,ddp,opt,batch,micro,i)
            if not RANK and (i==start+1 or i%50==0):
                status('DDP_UPDATE',i=i,loss=loss,grad=gn,sec=(time.monotonic()-t0)/(i-start),micro=micro)
            if not RANK and i%100==0:snapshot(i)
        del it,stream
    dist.barrier()
    if not RANK:
        v=validate(net,data,N1,grid);assess(v,curves);curves.append(v)
        write(log,''.join(json.dumps(r)+'\n' for r in curves))
        save(W/'stage1_shared.pt',dict(model=net.state_dict(),curves=curves,config=hp))
        write(W/'warm_done.json',dict(sha256=sha(W/'stage1_shared.pt'),config=hp))
        status('WARM_DONE',pep=v['pep'])
    dist.barrier()
    dist.destroy_process_group()
    torch.cuda.empty_cache()

if __name__=='__main__':guard(launch)
