from objective31 import *
from unified_model import SCALE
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

def extract(m,src,batch,t):
    obs,edges=zip(*(src.linker(x,*noisy(m,x,tt)) for x,tt in zip(batch,t,strict=True)))
    loc,_,h=m.production(obs)
    return loc,h,edges

def sample(c,x,l):
    keys=tuple(x['keys'])
    mol=c.combined(keys)
    return NS(l=l,n=len(keys),keys=keys,f=l.atom_fragment,atoms=l.site_atom[l.pairs],
        cap=np.array([a.GetTotalNumHs() for a in mol.GetAtoms()]),mol=mol,
        opt=torch.cat(l.options),off=np.r_[0,np.cumsum(list(map(len,l.options)))].astype(int))

def decode(s,o,logits,ports):
    from tree_decode import forest_open
    p=torch.cat(ports)
    check(bool(torch.isfinite(p).all()),'VL2 ports')
    v=(logits[:,1]-logits[:,0]).cpu().numpy(),np.split(p.cpu().numpy(),s.off[1:-1])
    sel=forest_open(s,v,-4.59511985)
    cos=[]
    def unit(y):return y/y.norm().clamp_min(1e-8)
    for e,j in sel.items():
        a,b=s.atoms[e].tolist()
        i,k=s.l.options[e][j,:2].tolist()
        for u,r,w in [(i,a,b),(k,b,a)]:
            cos.append(float(unit(o.tips[u]-o.core_pos[r]) @ unit(o.core_pos[w]-o.core_pos[r])))
    return sel,cos

class GridEval:
    def __init__(self,src):
        z,_=sampler.runtime()
        z.c.refs=src.sol.bank.refs
        self.c=z.c
        self.src=src
        self.cache={}
        self.domains={}
        spec=read('VL2_IDS.json')
        index={(r['original'],int(r['id'])):r for r in src.rows['val_select']}
        self.x=[src.record(index[r['split'],r['id']]) for r in spec['rows']]
        self.ix=spec['indices']
        self.ts=grid()
    @torch.no_grad()
    def evaluate(self,m,j):
        precision(False);m.eval()
        start=time.monotonic()
        rows=[]
        for k in self.ix:
            t=self.ts[k]
            for i in range(0,128,8):
                xs=self.x[i:i+8]
                seed_everything(842031+1000*k+i)
                obs,h,es=extract(m,self.src,xs,[t]*8)
                out=m.linker_head(obs,h)
                for b,(o,x,(a,p),truth) in enumerate(zip(obs,xs,out,es,strict=True)):
                    if i+b not in self.domains:self.domains[i+b]=sample(self.c,x,o.layout)
                    s=self.domains[i+b]
                    sel,cos=decode(s,o,a,p)
                    chosen=[(a,[p[e] for e in truth])]
                    rows.append(dict(k=k,t=t,id=x['id'],linker_loss=float(link_loss(chosen,[o],[truth])),
                        edge_f1=2*len(set(sel)&set(truth))/(len(sel)+len(truth)),
                        connected_rate=int(len(sel)==s.n-1),ok=sum(x>=.35 for x in cos),ends=len(cos)))
            status('VL2',step=j,refresh=k,elapsed_s=time.monotonic()-start)
        def mean(rs):
            d={key:float(np.mean([r[key] for r in rs])) for key in ['linker_loss','edge_f1','connected_rate']}
            d['port_dir_acc']=sum(r['ok'] for r in rs)/sum(r['ends'] for r in rs)
            return d
        write(TMP/f'vl2_{j}.json',rows)
        return dict(step=j,**{'vl2_'+q:v for q,v in mean(rows).items()},
            vl2_low=mean([r for r in rows if r['t']<=.15]),
            by_refresh={str(k):mean([r for r in rows if r['k']==k]) for k in self.ix},elapsed_s=time.monotonic()-start)

@torch.no_grad()
def validate(net,src,ev,j):
    precision(False)
    net.eval()
    f=TMP/f'val_{j}'
    f.mkdir(exist_ok=True)
    def cached(key,fn):
        p=f/(key+'.json')
        if not p.exists():write(p,fn())
        return read(p)
    def first():
        rows=src.rows['val_select'][:128]
        a=[]
        for i in range(0,128,2):
            seed=742020+i
            xs=[src.example(r,None) for r in rows[i:i+2]]
            seed_everything(seed)
            v=dict(pose=float(pose_loss(net,xs)[0]))
            if i<32:
                v['trajectory']=float(np.mean([(p-x.graph.ref_pos[x.P:x.P+x.N]).square().sum(1).mean().sqrt().item()
                    for x,p in zip(xs,trajectory(net,xs),strict=True)]))
            seed_everything(seed+1)
            v['linker']=float(b1.auxiliary(net,src,'linker',rows[i:i+2],seed,'val_select'))
            a.append(v)
        return {k:float(np.mean([v[k] for v in a if k in v])) for k in ['pose','trajectory','linker']}
    out=dict(step=j,V1=cached('V1',first))
    status('V1',step=j,values=out['V1'])
    masks=read('V2_PARTIAL_MASK.json')
    for key in ['V2_full','V2_partial','V3']:
        part=[]
        for i,r in enumerate(src.val):
            def measure():
                rng=np.random.default_rng(1729+i)
                size=0 if key!='V3' else int(rng.integers(1,r['k']))
                ex=src.example(r,rng,size)
                if key=='V2_partial':hide(ex,masks[i]['hidden'])
                seed_everything(34221+i)
                with filtered(net.denoiser,[ex]):y=reverse(net,[ex])[0]
                v=score(ex,y)
                if key=='V2_partial':
                    a,b,u,w=ex.cuts[ex.hidden].T
                    v['hidden_seam_A']=float(torch.cat([y[u]-y[b],y[w]-y[a]]).norm(dim=-1).mean())
                    xyz=y[ex.P:ex.P+ex.N]
                    v['intra_clash_rate']=int(((torch.cdist(xyz,xyz)<.85*(ex.rl[:,None]+ex.rl))&ex.hop).any())
                return v
            part.append(cached(key+'_'+str(i),measure))
        out[key]=merge(part)
        if key=='V2_partial':
            for k in ('hidden_seam_A','intra_clash_rate'):out[key][k]=float(np.mean([v[k] for v in part]))
        if key=='V3':out[key]['free_rmsd']=out[key]['rmsd']
        status(key,step=j,values=out[key])
    out['VL2']=cached('VL2',lambda:ev.evaluate(net,j))
    out['score']=.5*(out['V2_partial']['median']+out['V2_partial']['hidden_seam_A'])
    return out
