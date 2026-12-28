"""Isolated post-stop checks. The gate record is immutable and no training is allowed."""
from card import *

def stopped():
    verify()
    v=read('GATE0.json')
    check(not v['passed'] and v['training_steps']==0 and v['stage']=='NOISY_AND_PRODUCTION','requires stopped Gate-0')
    return v

if __name__=='__main__' and 'M31_PARENT' not in os.environ:
    stopped()
    with exclusive() as env:
        subprocess.run([sys.executable,'-Bu',__file__],env=env,check=True)
    sys.exit()

from gate31 import *
from equivalence31 import *
from torch_geometric.data import Data
from sigmadock.net import model as native

def details(g):
    a,b=g.edge_index
    j=torch.where((g.pos_t[a]-g.pos_t[b]).norm(dim=-1)<=1e-4)[0]
    out=[]
    for idx in j:
        v=g.edge_index[:,idx]
        frag=g.frag_idx_map[v[0]]
        out.append(dict(edge=int(g.edge_entity[idx]),nodes=v.tolist(),entities=g.node_entity[v].tolist(),
            fragment=int(frag),visible_real=int(((g.frag_idx_map==frag)&(g.node_entity<2)&g.mask).sum())))
    return out

def controls(m,g,q,u):
    # Counterfactual, diagnostic only. Keep all weights, nodes and directed edges.
    orig=native.init_edge_rot_mat
    cache=[]
    def capture(v):
        mat=orig(v)
        cache.append((v.clone(),mat.clone()))
        return mat
    with patch.object(native,'init_edge_rot_mat',capture):
        ref=raw(m,g)
    (vectors,axes),=cache
    out={}
    for kind in ['fallback_only','all_axes']:
        def transport(v):
            mat=orig(v)
            check(float((vectors@q.to(v)-v).abs().max())<1e-5,'vector correspondence')
            selected=vectors.norm(dim=-1)<=1e-5 if kind=='fallback_only' else torch.ones(len(v),dtype=torch.bool,device=v.device)
            mat[selected]=axes[selected]@q.to(v)
            out[kind+'_count']=int(selected.sum())
            return mat
        with patch.object(native,'init_edge_rot_mat',transport):
            out[kind]=errors(ref,raw(m,rotate(g,q,u)),q)
    return out

@torch.no_grad()
def evaluate(off,zero,m,x,dev):
    clean=instantiate(m,x,dev)[0]
    q,u=transform(642701,dev)
    out=dict(clean_off_controls=controls(off,clean,q,u))
    d=m.denoiser
    b=Batch.from_data_list([x.graph.clone()]).to(dev)
    p,T,R0,n=d._get_initial_states(b)
    seed_everything(642411)
    noise=d._sample_diffusion(T,R0,T.new_full((len(T),),.12))
    now=d._apply_transformations(p,b,T,R0,noise['R_t'],noise['T_t'])
    full=d._update_batch(b,p,now)
    for zero_cut in [False,True]:
        if zero_cut:hide(x,range(len(x.cuts)))
        g,_=view(full.clone(),[x],d)
        key='zero_cut' if zero_cut else 'full_cut'
        rec=out[key]=dict(edges=edges(g),short=details(g))
        if not rec["short"]:
            q,u=transform(642701+int(zero_cut),dev)
            rec['raw']=attribute(off,zero,m,g,642701+int(zero_cut))
            rec['raw']['pose']=f'noisy {key} t=0.12'
            rec['off_controls']=controls(off,g,q,u)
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
            Q,U=transform(642801+zero_cut*10+i,'cpu')
            res,k1=observed(map_obs(obs,lambda t:t.double()@Q+2.7*U))
            rec['production'].append(dict(**errors(ref,res,Q),n=k,n_rot=k1))
        print('PRODUCTION',rec['production'],flush=True)
        rec['production_pass']=all(v['n']==v['n_rot']>0 and max(v['force'],v['h'])<1e-4 for v in rec['production'])
    return out

def diagnose():
    g=stopped()
    dev=device('diagnose31')
    seed_everything(642011)
    precision(False)
    src=Pool()
    off=load(dev)
    m=load(dev)
    params=enable(m)
    m.eval()
    zero=load(dev)
    enable(zero)
    zero.eval()
    large=[r for r in src.full if 7<=r['k']<=10]
    np.random.default_rng(642061).shuffle(large)
    row=sorted([r for r in large if r['k']==10 and r.get('P')],key=lambda r:-r['P'])[0]
    check(row['sha']==read('GEOMETRY_AUDIT.json')['input_sha'],'input')
    wake(m,src,params,row,dev,read('FROZEN_SHA256.json')|g['new_constant_buffers'])
    out=evaluate(off,zero,m,src.example(row,None),dev)
    for rec in g['equivariance']:
        check(out[rec['mode']]['edges']==rec['original'],'geometry mismatch')
    a=g['equivariance'][0]['raw']
    check(all(abs(out['full_cut']['raw']['on_woke'][k]-a[k])<1e-6 for k in ('force','h')),'replay mismatch')
    owner()
    write('DIAGNOSTIC.json',dict(gate_sha=sha(R/'GATE0.json'),diagnostic_only=True,
        input_sha=row['sha'],noise_seed=642411,t=.12,**out))
    print(out)
if __name__=='__main__':diagnose()
