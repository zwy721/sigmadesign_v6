"""Train-only CPU layout prefetch. All transforms and GPU noise stay in step order."""
from link30 import *
from dataset import edge_ids,place,arm
import multiprocessing as mp

def init():
    global reader_src
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and not torch.cuda.is_initialized(),'CPU workers only')
    torch.set_num_threads(1)
    reader_src=Data()

def pack(x,src):
    l=src.sol.layouts.get(tuple(x['keys']))
    es=edge_ids(l,x['edges'])
    # Do not transport the entire template bank. Keep all candidate pairs and options.
    arrays={k:v.numpy() for k,v in vars(l).items() if isinstance(v,torch.Tensor)}
    sizes=list(map(len,l.options))
    choices=torch.cat(l.options).numpy()
    return arrays,sizes,choices,es
def prepare(j):
    return [(x,pack(x,reader_src)) for x in reader_src.draw(j)]

class Ahead:
    def __init__(self,src,first,last,n=3):
        self.src=src
        self.first=first
        self.last=last
        self.todo={}
        with sampler.patch.dict(os.environ,CUDA_VISIBLE_DEVICES=''):
            self.pool=mp.get_context('spawn').Pool(n,initializer=init)
        for i in range(first,min(last+1,first+2*n)):self.schedule(i)
    def schedule(self,i):self.todo[i]=self.pool.apply_async(prepare,(i,))
    def draw(self,j,stress=False):
        check(not stress and self.first==j,'ordered prefetch')
        self.first+=1
        res=self.todo.pop(j).get(timeout=300)
        if self.todo and max(self.todo)<self.last:self.schedule(max(self.todo)+1)
        result=[]
        for x,(a,lens,opts,es) in res:
            l=NS(**{k:torch.from_numpy(y) for k,y in a.items()},bodies=tuple(x['keys']),
                options=torch.from_numpy(opts).split(lens))
            x['_training_layout']=l,es
            result.append(x)
        return result
    def linker(self,x,rot,T,t):
        g=self.src.pocket(x['pocket_sha256'])['graph'] if x['pocket_sha256'] else arm.empty_protein()
        l,es=x['_training_layout']
        return place(l,NS(graph=g,xyz=g['pos']),rot,T,t),es
    def close(self):
        self.pool.close()
        self.pool.join()

def test():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    torch.set_num_threads(1)
    src=Data();ts=grid()
    a=Ahead(src,32000,32015)
    avg=[]
    for j in range(32000,32016):
        q=time.monotonic()
        rows=a.draw(j)
        times0=times(j,ts)[0]
        out=[a.linker(x,torch.tensor(x['R0']),torch.tensor(x['T0']),torch.tensor(tt)) for x,tt in zip(rows,times0)]
        avg.append(time.monotonic()-q)
        if j not in (32000,32015):continue
        for x,y,tt,(p,es) in zip(rows,src.draw(j),times0,out,strict=True):
            check((x['id'],x['split'],x['keys'])==(y['id'],y['split'],y['keys']),'draw')
            o,truth=src.linker(y,torch.tensor(y['R0']),torch.tensor(y['T0']),torch.tensor(tt))
            check(es==truth and torch.equal(p.time,o.time),'labels')
            for v in ('core_pos','tips','pocket_pos'):check(torch.equal(getattr(p,v),getattr(o,v)),v)
            for v in o.graph.keys():
                if isinstance(o.graph[v],torch.Tensor):check(torch.equal(o.graph[v],p.graph[v]),v)
            for k,v in vars(o.layout).items():
                if isinstance(v,torch.Tensor):check(torch.equal(v,getattr(p.layout,k)),k)
            for u,v in zip(o.layout.options,p.layout.options,strict=True):check(torch.equal(u,v),'options')
    a.close()
    print('CPU_PREFETCH_PASS',avg[0],np.mean(avg[1:]))
if __name__=='__main__':test()
