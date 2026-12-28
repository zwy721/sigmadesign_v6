"""Post-gate loader correction for graphs with no rotatable bonds."""
from objective31 import *
def draw(src,j,stress=None):
    rng=np.random.default_rng([642061,j])
    poses=[]
    for group,rows in enumerate([src.rows['train'],src.full]):
        c=src.cdf[group]
        for i in c.searchsorted(rng.random(8)*c[-1]):
            if stress is not None:
                x=src.example(stress[len(poses)],rng,0,True)
                mode=2
            else:
                r=rows[i]
                mode=rng.choice(3,p=[.5,.25,.25]) if int(r['n' if not group else 'k'])>=2 else 0
                x=src.example(r,rng,0 if mode else None,True)
            n=len(x.cuts)
            check(n==x.nfrag-1,"cut count")
            if n==0:mode=0
            if mode==2:hide(x,range(n))
            elif mode==1:
                count=min(max(1,n-1),max(1,round(rng.uniform(.3,.7)*n)))
                hide(x,rng.choice(n,count,replace=False))
            x.mode=int(mode)
            poses.append(x)
    c=src.cdf[2]
    links=[src.record(src.rows['train'][k]) for k in c.searchsorted(rng.random(8)*c[-1])]
    return poses,links
class Stream:
    def __init__(self,src):self.src=src
    def __getitem__(self,j):
        ex,links=draw(self.src,j)
        for x in ex:del x.mol
        return j,ex,links
def worker(i):
    import multiprocessing as mp
    os.environ['CUDA_VISIBLE_DEVICES']=''
    torch.set_num_threads(1)
    mp.current_process()._config['tempdir']='.work'
    src=torch.utils.data.get_worker_info().dataset.src
    src.link=db(C)
    src.pdb=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
    b1.fragmentation._frag_torsion_cache.clear()
def stream(src,start,end):
    return torch.utils.data.DataLoader(Stream(src),batch_size=None,sampler=range(start,end),num_workers=4,
        prefetch_factor=2,multiprocessing_context='fork',worker_init_fn=worker,collate_fn=lambda v:v,
        generator=torch.Generator().manual_seed(642061),timeout=300)

def recheck(src,params,m,ts,cfg):
    # Repeat stress and the actual first nine training draws on a disposable replica.
    dev=next(m.parameters()).device
    seed_everything(642011)
    probe=load(dev)
    train=enable(probe)
    for k,v in train.items():v.data.copy_(params[k].detach())
    opt=torch.optim.AdamW(train.values(),lr=.0003,weight_decay=.01)
    large=[r for r in src.full if 7<=r['k']<=10]
    np.random.default_rng(642061).shuffle(large)
    heavy=sorted([r for r in large if r['k']==10 and r.get('P')],key=lambda r:-r['P'])[:16]
    precision(True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    step(probe,src,31000,ts,train,opt,cfg['calibration'],draw(src,31000,heavy))
    torch.cuda.synchronize()
    peak=torch.cuda.max_memory_reserved()/2**30
    check(peak<48,'reserved')
    loader=iter(stream(src,1,10))
    timings=[];single=[]
    for j in range(1,10):
        start=time.monotonic()
        k,xs,ys=next(loader)
        check(k==j and all(x.mode==0 and not x.anchor.any() if x.nfrag==1 else True for x in xs),'single fragment')
        single.append(sum(x.nfrag==1 for x in xs))
        step(probe,src,j,ts,train,opt,cfg['calibration'],(xs,ys))
        torch.cuda.synchronize()
        timings.append(time.monotonic()-start)
    sync31.verify_same(train)
    check(fingerprint(probe.state_dict())==read('FROZEN_SHA256.json')|read('GATE0.json')['new_constant_buffers'],'probe frozen')
    metrics=sync31.gather(dict(rank=RANK,seconds=timings,reserved=peak))
    hours=float(np.mean(np.max([v['seconds'][1:] for v in metrics],axis=0))*4000/3600)
    check(hours<=8 and sum(single)>0,'retest')
    if not RANK:
        doc=dict(passed=True,first_nine_singletons=single,replicas=metrics,hours4000=hours,
            fit=sha(R/'code/fit.sha256'),gate=sha(R/'GATE0.json'),config=sha(R/'CONFIG.json'),
            reason='Use full_cut without anchors when the actual graph has no cut. No records discarded.')
        write('LOADER_AUDIT.json',doc)
        status('LOADER_PASS',hours4000=hours,counts=single)
    sync31.sync()
