"""Same two shards, loss scaling, seed streams, summed gradients and single AdamW update."""
from objective31 import *
def micro(m,src,j,ts,params,opt,coef,batch,shard):
    ex,links=batch
    ex,links=ex[shard::2],links[shard::2]
    opt.zero_grad(set_to_none=True)
    train_mode(m)
    seed_everything(642120+j+shard*100000)
    vals=[]
    for i in range(0,len(ex),4):
        a,b,c=pose_loss(m,ex[i:i+4])
        loss=(a+b*coef['seam']+c*coef['bondi'])*.5
        vals.append(loss.detach())
        if loss.requires_grad:loss.backward()
    m.eval()
    t=times(j,ts)[0][:8][shard::2]
    obs,edges=zip(*(src.linker(x,*noisy(m,x,tt)) for x,tt in zip(links,t,strict=True)))
    obs,_,h=m.production(obs)
    extra=link_loss(m.linker_head(obs,h,edges),obs,edges)
    if extra.requires_grad:(extra*.25).backward()
    check(all(p.grad is None for k,p in m.named_parameters() if not target(k)),'frozen grad')
    finite(*vals,extra)
    grads=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params.values()]).cpu()
    return grads,float(sum(vals)),float(extra.detach())
def serial_step(m,src,j,ts,params,opt,coef,batch):
    check(WORLD==1 and len(batch[0])==16 and len(batch[1])==8,'serial split')
    v,w=[micro(m,src,j,ts,params,opt,coef,batch,i) for i in (0,1)]
    flat=(v[0]+w[0]).to(next(m.parameters()).device).div_(2)
    for p,t in zip(params.values(),flat.split([v.numel() for v in params.values()]),strict=True):
        p.grad=t.view_as(p)
    norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
    opt.step()
    return .5*(v[1]+w[1]),.5*(v[2]+w[2]),float(norm)
