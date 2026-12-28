"""Attribution on the original degenerate input, then two independent hard gates."""
from objective31 import *
from scipy.spatial.transform import Rotation
from frames import map_obs
import inter31

def transform(seed,device):
    rng=np.random.default_rng(seed)
    return (torch.tensor(Rotation.random(random_state=rng).as_matrix(),device=device),
            torch.tensor(rng.uniform(-.5,.5,3),device=device))
def rotate(g,q,u):
    z=g.clone()
    for k in ('ref_pos','pos_0','pos_t'):
        z[k]=(z[k].double()@q+u*(2.7 if k=='ref_pos' else 1.)).float()
    z.pocket_com=(z.pocket_com.double()@q+2.7*u).float()
    return z
def edges(g):
    ix=inter31.pairs(g)
    a,b=torch.cat([g.edge_index,ix],1)
    d=(g.pos_t[a]-g.pos_t[b]).norm(dim=1)
    finite(d)
    return dict(total=len(d),n=ix.shape[1],minimum=float(d.min()),le_1e4=int((d<=1.e-4).sum()),
                active_le_1e4=int(((d<=1.e-4)&g.mask[a]&g.mask[b]).sum()))
def raw(m,g):
    seed_everything(642031)
    f,h=m(g.clone(),g.pos_t.new_tensor([.12]))
    finite(f,h)
    return f,h
def errors(a,b,q):
    return dict(force=float((a[0]@q.to(a[0])-b[0]).abs().max()),h=float((a[1]-b[1]).abs().max()))
def delta(a,b):return tuple(p-q for p,q in zip(a,b,strict=True))

@torch.no_grad()
def attribute(off,zero,woke,g,seed=642701):
    q,u=transform(seed,g.pos_t.device)
    z=rotate(g,q,u)
    doc=dict(seed=seed,model_seed=642031,pose='full_cut pos_t == pos_0',edges=edges(g))
    vals=[]
    for name,m in [('off',off),('on_zero',zero),('on_woke',woke)]:
        a=raw(m,g);b=raw(m,z)
        doc[name]=errors(a,b,q)
        vals.append((a,b))
    for i,key in [(1,'zero_minus_off'),(2,'woke_minus_off')]:
        doc[key]=errors(*[delta(v,ref) for v,ref in zip(vals[i],vals[0])],q)
    return doc

@torch.no_grad()
def strict(m,x,dev,state,off):
    from torch_geometric.data import Data
    d=m.denoiser
    b=Batch.from_data_list([x.graph.clone()]).to(dev)
    p,T,R0,n=d._get_initial_states(b)
    seed_everything(642411)
    noise=d._sample_diffusion(T,R0,T.new_full((len(T),),.12))
    now=d._apply_transformations(p,b,T,R0,noise['R_t'],noise['T_t'])
    full=d._update_batch(b,p,now)
    results=state['equivariance']=[]
    for zero in [False,True]:
        if zero:hide(x,range(len(x.cuts)))
        g,_=view(full.clone(),[x],d)
        q,u=transform(642701+int(zero),dev)
        z=rotate(g,q,u)
        rec=dict(mode='zero_cut' if zero else 'full_cut',noise_seed=642411,t=.12,rotation_seed=642701+int(zero),
                 original=edges(g),rotated=edges(z))
        results.append(rec)
        print('EDGE_LENGTHS',rec,flush=True)
        check(all(rec[k]['minimum']>1e-4 for k in ['original','rotated']),'zero length directed edge')
        a=raw(m,g);n1=m.backbone.inter.n
        y=raw(m,z);n2=m.backbone.inter.n
        rec['raw']=dict(**errors(a,y,q),n=n1,n_rot=n2)
        original=raw(off,g)
        rotated=raw(off,z)
        rec['off']=errors(original,rotated,q)
        rec['increment']=errors(delta(a,original),delta(y,rotated),q)
        rec['raw_pass']=n1==n2==rec['original']['n']==rec['rotated']['n']>0 and all(
            rec['raw'][k]<=rec['off'][k]+.005 and rec['increment'][k]<.005 for k in ('force','h'))
        print('DIFFERENTIAL',rec['off'],rec['increment'],rec['raw_pass'],flush=True)
        print('RAW',rec['raw'],flush=True)
        # production constructs the local graph from the current observation.
        graph=Data()
        for key in x.graph.keys():
            if key in ('edge_index','edge_attr','edge_entity'):continue
            graph[key]=g[key]
        keep=g.edge_entity<9
        graph.edge_index=g.edge_index[:,keep]
        graph.edge_entity=g.edge_entity[keep]
        graph.edge_attr=g.edge_attr[keep]
        graph.ref_pos=g.pos_t.double()*2.7
        obs=NS(graph=graph.cpu(),time=torch.tensor(.12))
        def observed(o):
            seed_everything(642031)
            _,(f,),(h,)=m.production([o])
            finite(f,h)
            return (f,h),m.backbone.inter.n
        ref,k=observed(obs)
        rec['production']=[]
        for i in range(3):
            Q,U=transform(642801+zero*10+i,'cpu')
            res,k1=observed(map_obs(obs,lambda t:t.double()@Q+2.7*U))
            rec['production'].append(dict(**errors(ref,res,Q),n=k,n_rot=k1))
        rec['production_pass']=all(y['n']==y['n_rot']>0 and max(y['force'],y['h'])<1e-4 for y in rec['production'])
        print('PRODUCTION',rec['production'],flush=True)
    for rec in results:
        check(rec['production_pass'] and rec['raw_pass'],'equivariance '+rec['mode'])
