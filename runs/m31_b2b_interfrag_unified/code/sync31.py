from card import *
import torch
import torch.distributed as dist
def join():
    if WORLD==1:return
    dist.init_process_group('gloo',init_method='file://'+os.environ['M31_TOKEN'],rank=RANK,world_size=WORLD,
        timeout=datetime.timedelta(minutes=45))
def sync():
    if WORLD>1:dist.barrier()
def gather(obj):
    if WORLD==1:return [obj]
    data=[None]*WORLD
    dist.all_gather_object(data,obj)
    return data
def verify_same(params):
    if WORLD==1:return
    h=hashlib.sha256()
    for p in params.values():h.update(p.detach().cpu().contiguous().numpy().tobytes())
    check(len(set(gather(h.hexdigest())))==1,'inconsistent replicas')
def finish():
    if WORLD>1:dist.destroy_process_group()
def average(params):
    if WORLD==1:return
    # One synchronous data-parallel reduction after all pose and linker gradients.
    grads=[p.grad if p.grad is not None else torch.zeros_like(p) for p in params.values()]
    flat=torch.cat([v.flatten() for v in grads]).cpu()
    dist.all_reduce(flat)
    flat=flat.to(grads[0].device).div_(WORLD)
    for p,t in zip(params.values(),flat.split([v.numel() for v in grads]),strict=True):
        p.grad=t.view_as(p)
