"""Protein-only BagHead recalibration and val_select-only proposal test."""
from support import *
from dataset import protein,Source
from model_m2 import load_model,fingerprint
from unified_model import M
from torch.utils.data import Dataset,DataLoader,get_worker_info
from sigmadock.chem import fragmentation

def bag(src,r):
    return sorted([src.ids[k] for k in src.record(r)['keys']],key=src.arr['rank'].__getitem__)

class Batches(Dataset):
    def __init__(self,src):self.src=src
    def __len__(self):return 2001
    def __getitem__(self,i):
        rng=np.random.default_rng(SEED25+100000+i)
        pool=self.src.rows['train']
        rows=[pool[k] for k in rng.integers(len(pool),size=16)]
        return [(protein(self.src.pocket(r['pocket'])['graph']),bag(self.src,r),bool(rng.random()<.1)) for r in rows]

def worker_init(i):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    torch.set_num_threads(1)
    import multiprocessing as mp
    mp.current_process()._config['tempdir']='.work'
    s=get_worker_info().dataset.src
    s.link=db(GEOM/'cd_linker_bare.sqlite')
    s.pdb=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
    s.decor=db(GEOM/'cd_deco_clean.sqlite')
    s.geom=db(GEOM/'geom_linker.sqlite')
    fragmentation._frag_torsion_cache.clear()

def raw(x):return x
def seed(*parts):
    data=json.dumps(parts,separators=(',',':'),ensure_ascii=False,sort_keys=True,allow_nan=False)
    return int(hashlib.sha256(data.encode()).hexdigest()[:15],16)

class Proposal:
    def propose(self,h,sd):
        # Pure protein coordinates and chemistry, no arm-B bags or native cores.
        g=self.src.pocket(h)['graph']
        _,_,hidden=self.net.production([protein(g)])
        rank=self.src.arr['rank']
        attempts=[]
        for attempt in range(8):
            stream=seed(h,sd,'proposal',attempt)
            draws=np.random.default_rng(stream).random(11,dtype=np.float32)
            ids=[]
            for pos in range(11):
                raw=self.net.bag_head(hidden,[ids])[0,-1]
                check(bool(torch.isfinite(raw).all()),'nonfinite proposal')
                support=np.ones(M+1,dtype=bool)
                support[M]=pos>=2
                if ids:support[:M]=rank>=rank[ids[-1]]
                if pos==10:support[:M]=False
                prob=(raw/.85).masked_fill(~torch.as_tensor(support,device=raw.device),-torch.inf).softmax(-1).cpu().numpy()
                order=np.argsort(-prob,kind='stable')
                cdf=np.cumsum(prob[order],dtype=np.float32)
                mass=cdf[int((cdf<.9).sum())]
                u=min(draws[pos]*mass,np.nextafter(mass,np.float32(0)))
                choice=int(order[int((cdf<=u).sum())])
                if choice==M:break
                ids.append(choice)
            check(2<=len(ids)<=10 and np.all(np.diff(rank[ids])>=0),'invalid proposal')
            proof=self.sol.check(ids,25000)
            attempts.append(dict(attempt=attempt,stream=stream,bag=ids,**proof))
            if proof['status']=='feasible':
                return dict(bag=ids,attempts=attempts)
        return dict(bag=None,attempts=attempts)


def ce(head,h,bags,drop=None):
    logits=head(h,bags,drop)
    return torch.stack([F.cross_entropy(z[:len(b)+1],torch.tensor(b+[M],device=z.device),
          label_smoothing=.05 if drop is not None else 0.) for z,b in zip(logits,bags,strict=True)])

@torch.no_grad()
def evaluate(net,src,tag):
    net.eval();precision(False);seed_everything(SEED25)
    engine=Proposal()
    engine.net,engine.src,engine.sol=net,src,src.sol
    val=src.rows['val_select'][:128]
    check(len({r['pocket'] for r in val})==128,'128 unique val')
    records=[]
    for r in val:
        h=r['pocket']
        ref=bag(src,r)
        _,a=net.encode([protein(src.pocket(h)['graph'])])
        loss=ce(net.bag_head,a,[ref])
        finite(loss)
        record=engine.propose(h,14317)
        first=record['attempts'][0]
        def size(b):return sum(len(src.q[j]) for j in b)
        records.append(dict(pocket=h,nll=loss.item(),target=size(ref),first=size(first['bag']),
            first_ok=int(first['status']=='feasible'),feasible=int(record['bag'] is not None),
            generated=size(record['bag']) if record['bag'] else None))
    write(W/(tag+'.json'),records)
    means={k:float(np.mean([r[k] for r in records if r[k] is not None])) for k in records[0] if k!='pocket'}
    v=dict(tag=tag,**means,count=128,abs_delta=abs(means['generated']-means['target']),hash=sha(W/(tag+'.json')))
    status('BAG_VALIDATE',**v)
    return v

def run():
    preflight()
    check(not LOCK.exists(),'locked')
    dev,record=setup(5)
    seed_everything(SEED25)
    src=Source()
    net=load_model(dev)
    frozen=fingerprint(net)
    check(frozen==read('GATE0_M25.json')['pre']['frozen'],'loaded buffers')
    native=evaluate(net,src,'B_native')
    fixed(U1,SHA)
    u=torch.load(U1,map_location='cpu',weights_only=False)['model']
    head=net.bag_head
    head.load_state_dict({k.removeprefix('bag_head.'):v for k,v in u.items() if k.startswith('bag_head.')},strict=True)
    del u
    head.train().requires_grad_(True)
    check({p for p in net.parameters() if p.requires_grad}==set(head.parameters()),'only bag')
    ema=copy.deepcopy(head).eval().requires_grad_(False)
    opt=torch.optim.AdamW(head.parameters(),weight_decay=.01)
    states=W/'bag_progress.pt'
    first=1;micro=8
    if states.exists():
        d=torch.load(states,map_location='cpu',weights_only=False)
        check(d['base']==HASH0,'restore')
        head.load_state_dict(d['head']);ema.load_state_dict(d['ema']);opt.load_state_dict(d['optimizer'])
        first=d['i']+1;micro=d['micro'];del d
    precision(True)
    stream=DataLoader(Batches(src),batch_size=None,sampler=range(first,2001),num_workers=4,
       persistent_workers=True,pin_memory=True,prefetch_factor=3,multiprocessing_context='fork',
       worker_init_fn=worker_init,collate_fn=raw,generator=torch.Generator().manual_seed(SEED25),timeout=300)
    ts=time.monotonic()
    for i,items in enumerate(stream,first):
        opt.param_groups[0]['lr']=anneal(i,2000,8.e-5,1.e-5)
        while True:
            seed_everything(SEED25+i);opt.zero_grad(set_to_none=True)
            try:
                refresh();total=0.
                for j in range(0,16,micro):
                    obs,bags,drop=zip(*items[j:j+micro])
                    with torch.no_grad():_,h=net.encode(obs)
                    loss=ce(head,h,bags,drop).sum()/16
                    finite(loss);loss.backward();total+=loss.item()
                    del loss,h
                gn=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                finite(gn);break
            except RuntimeError as exc:
                if not oom_error(exc):raise
                recovery('retry same bag batch',step=i,previous=micro)
            clear(net)
            if micro==1:time.sleep(20)
            micro=max(1,micro//2)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(head.parameters()),.005)
        if i%100==0 or i==first:
            save(states,dict(base=HASH0,i=i,micro=micro,optimizer=opt.state_dict(),head=head.state_dict(),ema=ema.state_dict()))
            status('BAG',step=i,loss=total,sec=(time.monotonic()-ts)/(i-first+1),micro=micro)
    del stream
    head.load_state_dict(ema.state_dict())
    adjusted=evaluate(net,src,'B_recal')
    check(fingerprint(net)==frozen,'bag training changed frozen weights')
    save(W/'recal.pt',dict(state=head.state_dict()))
    eligible=[v for v in (native,adjusted) if v['first_ok']>=.9 and v['nll']<=native['nll']+.03]
    best=min(eligible,key=lambda v:(v['abs_delta'],v['nll'])) if eligible else None
    result=dict(base=HASH0,before=frozen,after=fingerprint(net),device=record,steps=2000,micro=micro,
        peak_GiB=torch.cuda.max_memory_allocated()/2**30,native=native,recal=adjusted,chosen=best,
        condition='first attempt feasibility >= 0.90 and NLL within 0.03, min |meanHeavy-target| then min NLL',
        recal_sha=sha(W/'recal.pt'))
    write('VAL_BAG.json',result)
    status('BAG_DONE',chosen=best)
if __name__=='__main__':guard(run)
