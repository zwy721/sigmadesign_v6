"""One sampler for validation and final targets. The only conditioning input is a pocket ID or None."""
from base4 import *
from model4 import BOS,M,EOS_C,finite
import torch,numpy as np,time
from collections import Counter,defaultdict
from itertools import combinations

def proposal_seed(h,sd,attempt):
    return seed(h,int(sd),'proposal',int(attempt))
def reject_class(row):
    if row['status']=='feasible':return None
    if row['reason'].startswith('constraint_'):return 'constraint_rejected'
    if row['status']=='budget_exceeded':return 'budget_exceeded'
    assert row['status']=='proven_infeasible'
    return 'infeasible'

class Generator:
    @torch.no_grad()
    def __init__(self,model,store,dev,cfg):
        assert not model.training and next(model.parameters()).dtype==torch.float32
        self.model=model
        self.dev=dev
        self.weights=model.projections()
        self.p=float(cfg['top_p'])
        self.rank=model.rank.cpu().numpy()
        self.memory={};self.donors=store.donors
        names=sorted(self.donors,key=lambda h:(len(store.one(h)),h))
        micro=cfg['microbatch']
        for j in range(0,len(names),micro):
            ids=names[j:j+micro]
            x,m,y=model.memory(*store.pack(ids,dev))
            finite(x,y)
            for h,a in zip(ids,x,strict=True):self.memory[h]=a[:len(store.one(h))]
        self.memory[None]=model.memory(*store.pack([None],dev))[0][0]
    @torch.no_grad()
    def sample(self,jobs,mode,temp,attempt):
        assert mode in ('Real','Null','Donor') and len(jobs)
        who=[None if mode=='Null' else self.donors[h] if mode=='Donor' else h for h,s in jobs]
        xs=[self.memory[h] for h in who]
        mem=torch.nn.utils.rnn.pad_sequence(xs,batch_first=True)
        vis=torch.arange(mem.shape[1],device=self.dev)[None,:]<torch.tensor([len(x) for x in xs],device=self.dev)[:,None]
        n=len(xs);seq=np.full((n,11),BOS,np.int64)
        draws=np.stack([np.random.default_rng(proposal_seed(h,k,attempt)).random(11,dtype=np.float32) for h,k in jobs])
        done=np.zeros(n,bool);sizes=np.zeros(n,np.int64)
        for pos in range(11):
            v=torch.from_numpy(seq[:,:pos+1].copy()).to(self.dev)
            raw,support=self.model.decode(v,mem,vis,self.weights)
            finite(raw)
            # Stable nucleus. CPU FP32 prefix sums avoid non-deterministic CUDA scans.
            prob=(raw[:,-1]/temp).masked_fill(~support[:,-1],-torch.inf).softmax(-1).cpu().numpy()
            assert np.isfinite(prob).all()
            order=np.argsort(-prob,axis=1,kind='stable')
            cdf=np.cumsum(np.take_along_axis(prob,order,axis=1),axis=1,dtype=np.float32)
            cut=(cdf<self.p).sum(1)
            mass=cdf[np.arange(n),cut]
            assert (mass>0).all()
            u=np.minimum(draws[:,pos]*mass,np.nextafter(mass,np.float32(0)))
            pick=(cdf<=u[:,None]).sum(1)
            assert (pick<=cut).all()
            cls=order[np.arange(n),pick]
            assert (prob[np.arange(n),cls]>0).all()
            stop=cls==EOS_C
            sizes[stop&~done]=pos
            done|=stop
            if done.all():break
            # Completed rows are ignored, padded with a repeated previously selected core.
            if pos<10:seq[:,pos+1]=np.where(done,seq[:,pos],cls)
        assert done.all() and ((sizes>=2)&(sizes<=10)).all()
        out=[tuple(map(int,v[1:1+k])) for v,k in zip(seq,sizes,strict=True)]
        assert all((np.diff(self.rank[list(b)])>=0).all() for b in out)
        return out

class Empirical:
    def __init__(self,ds):
        labels=defaultdict(set);v={}
        for i in np.argsort(ds.ids):
            labels[ds.parents[i]].add(ds.bags[i])
            v.setdefault(ds.parents[i],ds.bags[i])
        self.pool=[v[key] for key in sorted(v)]
        self.info=dict(parents=len(v),unique_bags=len(set(self.pool)),parents_multiple_bags=sum(len(x)>1 for x in labels.values()),
            policy='One vote per canonical CD parent. Keep bag of lowest retained pair id, sample uniformly over parents. Equal bags retain multiple votes.',
            pool_sha=digest(self.pool),token_metrics=None,reason='Unsmoothed bag sampler has no neural token probabilities or ranking')
    def sample(self,jobs,mode,temp,attempt):
        return [self.pool[int(np.random.default_rng(proposal_seed(h,k,attempt)).integers(len(self.pool)))] for h,k in jobs]

def jaccard(a,b):
    x=Counter(a);y=Counter(b)
    return sum((x&y).values())/sum((x|y).values())
def diversity(bags):
    if len(bags)<2:return None
    return float(1.-np.mean([jaccard(a,b) for a,b in combinations(bags,2)]))
