"""One logical batch of eight. Native marginals and stochastic masks survive any retry."""
from model6 import *
from torch_geometric.data import Batch
from torch.utils.data import Dataset,DataLoader
from unittest.mock import patch
from contextlib import ExitStack,contextmanager
from objectives import norm
from sigmadock.net import edge_rot_mat
from sigmadock.net.drop import GraphDropPath
import gc,math,statistics

class Pool(Dataset):
    def __init__(self):
        self.meta=read(W/'graphs.json')
        self.sets=read(PW/'sets.json')
        self.plan=read(PW/'stream.json')
    def __len__(self):return 16001
    @lru_cache(192)
    def get(self,k):
        v=self.meta[k]
        p=W/v['path']
        fixed(p,v['sha256'])
        x=torch.load(p,map_location='cpu',weights_only=False)
        check(x.key==k and not x.links,'scope')
        verify_input(x)
        return x
    def label(self,k):
        f=W/'targets'/(k+'.pt')
        fixed(f,self.meta[k]['target'])
        return torch.load(f,map_location='cpu',weights_only=False)
    def pack(self,keys):
        xs=[self.get(k) for k in keys]
        graphs=[]
        for x in xs:
            y=self.label(x.key)
            g=x.graph.clone();g.target_T=y.T;g.target_R=y.R
            graphs.append(g)
        return Batch.from_data_list(graphs),[dict(key=x.key,P=x.P,N=x.N,n=len(x.graph.x),
            hop=x.hop,rl=x.rl,rp=x.rp,geom=x.geom) for x in xs]
    def __getitem__(self,i):
        return i,self.pack(self.plan[i-1])

def worker(i):
    # Keep the local fd-passing socket below Linux sun_path's 108-byte limit.
    import multiprocessing as mp
    check(Path.cwd()==R,'worker directory')
    mp.current_process()._config['tempdir']=str(work().relative_to(R))
    os.environ['CUDA_VISIBLE_DEVICES']=''
    torch.set_num_threads(1)
def passthrough(x):return x

def move(obj,dev):
    if isinstance(obj,dict):return {k:move(v,dev) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [move(v,dev) for v in obj]
    if torch.is_tensor(obj):return obj.to(dev,non_blocking=True)
    return obj

class Masks:
    """All upstream stochastic layers indexed by step, logical slot and layer, independent of chunk size."""
    def __init__(self,bb,seed,first):
        self.seed=seed;self.first=first;self.width=bb.num_heads
        self.att=0;self.path=0
        self.reals=sum(1 for n,m in bb.named_modules() if n.endswith('.alpha_dropout') and m is not None)
    def attach(self,b):
        edge_batch=b.batch[b.edge_index[0]]
        sizes=torch.bincount(edge_batch,minlength=b.num_graphs).tolist()
        self.device=b.x.device
        gen=torch.Generator(device=self.device)
        pieces=[]
        for j,e in enumerate(sizes):
            gen.manual_seed(self.seed*32+self.first+j)
            pieces.append(torch.rand(e,3+self.width*self.reals,device=self.device,generator=gen))
        order=torch.argsort(edge_batch,stable=True)
        self.values=torch.cat(pieces)[torch.argsort(order)]
        self.depth=torch.rand((32,8),generator=gen.manual_seed(self.seed*32+16),device=self.device)
    def rand_like(self,x):
        check(x.shape==(len(self.values),3),'edge random shape')
        return self.values[:,:3]
    def __getattr__(self,k):
        return getattr(torch,k)
    def dropout(self,module,x):
        off=3+self.att*self.width
        self.att+=1
        return x*(self.values[:,off:off+self.width]>=module.p).view_as(x)/(1.-module.p)
    def droppath(self,module,x,batch):
        mult=(self.depth[self.path,self.first+batch]>=module.drop_prob).to(x)/(1.-module.drop_prob)
        self.path+=1
        return x*mult[:,None,None]

@contextmanager
def streams(bb,seed,first):
    mask=Masks(bb,seed,first)
    base=bb.generate_geometry
    def setup(data,*a,**kw):
        mask.attach(data)
        return base(data,*a,**kw)
    with ExitStack() as stack:
        def bind(m,k,f):stack.enter_context(patch.object(m,k,f))
        bind(bb,'generate_geometry',setup)
        bind(edge_rot_mat,'torch',mask)
        for n,m in bb.named_modules():
            if n.endswith('.alpha_dropout'):bind(m,'forward',MethodType(Masks.dropout.__get__(mask),m))
            elif isinstance(m,GraphDropPath):bind(m,'forward',MethodType(Masks.droppath.__get__(mask),m))
        yield mask
        check(mask.att==mask.reals and mask.path==2*len(bb.blocks),'stochastic layer count')

class LogicalBatch:
    def __init__(self,net,item,seed,times=None):
        b,aux=item
        self.dev=dev=next(net.parameters()).device
        self.seed=seed
        self.aux=aux
        self.parts=np.cumsum([0]+b.p6_nf.tolist())
        self.keys=[r['key'] for r in aux]
        self.graph=b.to(dev,non_blocking=True)
        self.meta=[NS(**move(row,dev)) for row in aux]
        self.count=len(aux)
        check(self.count==8,'batch size')
        d=net.denoiser
        seed_everything(seed)
        self.times=d.sample_time(8) if times is None else torch.tensor(times,dtype=torch.float32)
        with torch.no_grad():
            self.states=d._get_initial_states(self.graph)
            _,T,Q,n=self.states
            check(self.parts[-1]==len(T),'fragment count')
            self.noise=d._sample_diffusion(T,Q,self.times.to(dev).repeat_interleave(n))
        finite(*self.noise.values())
    def pieces(self,n):
        if n==8:
            yield 0,self.graph.clone()
            return
        data=self.graph.to_data_list()
        for start in range(0,8,n):
            yield start,Batch.from_data_list(data[start:start+n])
    def compute(self,net,b,first,alpha):
        d=net.denoiser
        end=first+b.num_graphs
        lo,hi=self.parts[first],self.parts[end]
        refs=b.ref_pos;pc=b.pocket_com
        def diffuse(T0,R0,t_batch):
            check(len(T0)==hi-lo,'slice alignment')
            return {k:v[lo:hi] for k,v in self.noise.items()}
        with ExitStack() as stack:
            stack.enter_context(patch.object(d,'sample_time',lambda n:self.times[first:end]))
            stack.enter_context(patch.object(d,'_sample_diffusion',diffuse))
            if first==0 and end==8:stack.enter_context(patch.object(d,'_get_initial_states',lambda batch:self.states))
            stack.enter_context(streams(net.backbone,self.seed,first))
            y=d(b)
        losses=d.compute_losses(y)
        finite(*losses.values())
        v=d.scaled_fragmented_loss(losses,y['num_fragments'],net.hp['fragment_scaling'])
        native=(2.*v['T_score']+.5*v['R_score']).sum()/8
        xyz=predicted_xyz(d,b,y)
        finite(xyz)
        bondi=native.new_zeros(())
        cov=native.new_zeros(4)
        idx=0
        for j,(x,t) in enumerate(zip(self.meta[first:end],y['t'].tolist(),strict=True)):
            if t<=.25:
                lig=xyz[idx+x.P:idx+x.P+x.N]
                bondi=bondi+overlap(lig,refs[idx:idx+x.P]-pc[j],x)
                cov=cov+terms(lig,x.geom)
            idx+=x.n
        check(idx==len(xyz),'input graph layout')
        total=native+(BONDI*bondi+alpha*cov.sum())/8
        vec=torch.stack((total,native,bondi/8,*(cov/8)))
        finite(vec)
        return total,native,cov/8,vec.detach()
    def backward(self,net,micro,alpha):
        records=[]
        for first,b in self.pieces(micro):
            loss,_,_,v=self.compute(net,b,first,alpha)
            loss.backward()
            records.append(v)
        return torch.stack(records).sum(0)
    def describe(self):
        return dict(seed=self.seed,t=self.times.tolist(),samples=[dict(id=x.key,N_prot=x.P,N_lig=x.N) for x in self.meta])

def oom(exc):
    return isinstance(exc,torch.cuda.OutOfMemoryError) or isinstance(exc,RuntimeError) and any(
        s in str(exc).lower() for s in ('out of memory','alloc_failed','not enough memory'))
def cleanup(net,opt=None):
    (opt if opt is not None else net).zero_grad(set_to_none=True)
    for rot in net.backbone.SO3_rotation:
        rot.wigner=rot.wigner_inv=None
    gc.collect()
    torch.cuda.empty_cache()

def precision(training):
    torch.use_deterministic_algorithms(not training)
    torch.backends.cudnn.deterministic=not training
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('high' if training else 'highest')
    torch.backends.cuda.matmul.allow_tf32=training
    torch.backends.cudnn.allow_tf32=training
    check(not torch.is_autocast_enabled() and torch.get_default_dtype()==torch.float32 and
          torch.are_deterministic_algorithms_enabled()!=training and
          torch.backends.cuda.matmul.allow_tf32==torch.backends.cudnn.allow_tf32==training and
          'NVIDIA_TF32_OVERRIDE' not in os.environ,'mode')

@torch.no_grad()
def infer(net,x,seed,grid):
    verify_input(x)
    check(grid['time'][0]==1 and not hasattr(x.graph,'target_T') and not hasattr(x.graph,'target_R'),'prior only')
    seed_everything(seed)
    a,=trajectory(net,[x],grid=grid)
    z=oxygen(a,x.geom)
    finite(z)
    return z
