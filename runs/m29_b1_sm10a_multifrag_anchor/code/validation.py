from gate import *
import train as u1

@torch.no_grad()
def reverse(net,examples):
    d=net.denoiser
    dev=next(net.parameters()).device
    batch=Batch.from_data_list([x.graph.clone() for x in examples]).to(dev)
    pos0,T0,R0,n=d._get_initial_states(batch)
    mask=torch.cat([x.anchor for x in examples]).to(dev)
    T,rot=d.diffuser.sample_ref(len(T0),dev)
    times=torch.linspace(1.,.01,18,device=dev)
    for now,after in zip(times[:-1],times[1:]):
        T=torch.where(mask[:,None],T0,T)
        rot=torch.where(mask[:,None,None],R0,rot)
        pos=d._apply_transformations(pos0,batch,T0,R0,rot,T)
        batch=d._update_batch(batch,pos0,pos)
        f,idx=d._compute_forces(batch,now.expand(len(n)))
        args=d._compute_fragment_dynamics(batch=batch,R_t=rot,R0=R0,T_t=T,lig_forces=f,forces_idxs=idx)
        updates=d._predict_fragment_updates(*args)
        scores=d._compute_scores({'T_t':T,'R_t':rot},updates,now.expand(len(T)))
        T,rot=d.diffuser.reverse(T,rot,scores['pred_T_score'],scores['pred_R_score'],now,now-after,noise_scale=now.new_tensor(0.))
    T=torch.where(mask[:,None],T0,T)
    rot=torch.where(mask[:,None,None],R0,rot)
    xyz=d._apply_transformations(pos0,batch,T0,R0,rot,T)*SCALE
    finite(xyz)
    return [a.cpu()+x.graph.pocket_com for x,a in zip(examples,xyz.split([len(x.graph.x) for x in examples]),strict=True)]

def score(ex,y):
    a,b,u,v=ex.cuts.T
    g=ex.graph
    ref=g.ref_pos
    ix=torch.arange(ex.P,ex.P+ex.N)
    anchored=g.is_anchor[ix].bool()
    if anchored.any():check((ref[ix[anchored]]-y[ix[anchored]]).abs().max()<1e-4,'anchor moved')
    free=ix[~anchored]
    rms=(y[free]-ref[free]).square().sum(1).mean().sqrt().item()
    seam=((y[a]-y[b]).norm(dim=-1)-(ref[a]-ref[b]).norm(dim=-1)).abs()
    cs=F.cosine_similarity(torch.cat([y[u]-y[a],y[v]-y[b]]),torch.cat([y[b]-y[a],y[a]-y[b]]))
    return dict(rmsd=rms,max_bond=float(seam.max()),cos=float(cs.mean()),
           max_tip=float(torch.cat([y[u]-y[b],y[v]-y[a]]).norm(dim=-1).max()))
def merge(rows):
    return dict(n=len(rows),median=float(np.median([r['rmsd'] for r in rows])),
        success_pct=100*sum(r['rmsd']<2 for r in rows)/len(rows),
        **{k:float(np.mean([r[k] for r in rows])) for k in ('rmsd','cos','max_bond','max_tip')})

@torch.no_grad()
def validate(net,src,j,rank,base):
    precision(False)
    net.eval()
    rows=src.rows['val_select'][:128]
    shard=[]
    for i in range(2*rank,128,6):
        sub=rows[i:i+2]
        seed=742020+i
        xs=[src.example(r,None) for r in sub]
        seed_everything(seed)
        v=dict(i=i,pose=pose_loss(net,xs)[0].item())
        if i<32:
            v['trajectory']=float(np.mean([(a-x.graph.ref_pos[x.P:x.P+x.N]).square().sum(-1).mean().sqrt().item()
                        for a,x in zip(u1.trajectory(net,xs),xs)]))
        for k,name in enumerate(AUX):
            seed_everything(seed+k+1)
            v[name]=auxiliary(net,src,name,sub,seed+k,'val_select').item()
        shard.append(v)
    a=sorted(sum(gather(shard),[]),key=lambda v:v['i'])
    check([r['i'] for r in a]==list(range(0,128,2)),'V1 shard')
    v1={k:float(np.mean([r[k] for r in a if k in r])) for k in ['pose','trajectory',*AUX]}
    doc=dict(step=j,V1=v1,world=3)
    for key in ['V2','V3']:
        part=[]
        for i in range(rank,32,3):
            r=src.val[i]
            rng=np.random.default_rng(1729+i)
            size=0 if key=='V2' else int(rng.integers(1,r['k']))
            ex=src.example(r,rng,size)
            seed_everything(34221+i)
            part.append(dict(i=i,k=ex.nfrag,anchor=size,**score(ex,reverse(net,[ex])[0])))
        merged=sorted(sum(gather(part),[]),key=lambda r:r['i'])
        check([r['i'] for r in merged]==list(range(32)),key+' shard')
        doc[key]=merge(merged)
        if rank==0:write(TMP/f'{key}_{j}.json',merged)
    ratios={k:v1[k]/(base or doc)['V1'][k] for k in ('pose','trajectory')}
    doc.update(ratios=ratios,eligible=max(ratios.values())<=1.05,score=.5*(doc['V2']['median']+doc['V3']['rmsd']))
    if not rank:
        if j:
            f=TMP/f'ema_{j}.pt'
            u1.save(f,dict(model=net.state_dict(),hp=net.hp,step=j))
            doc.update(file=f.name,sha256=sha(f))
        write(TMP/f'val_{j}.json',doc)
        status('VALIDATED',**doc)
    dist.barrier()
    return read(TMP/f'val_{j}.json')
