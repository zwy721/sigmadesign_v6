"""Paired fixed-noise validation. No threshold is fitted on a test set."""
from runtime_c1b import *
from sklearn.metrics import average_precision_score,precision_recall_curve,auc

TIMES=(.05,.30)
def keyt(t):return f'{t:.2f}'
def combined(row):return float(np.mean([row[k] for k in ('pr_auc','tree','top1')]))
def scored(x,b,z):
    logits=finite(b[:,1]-b[:,0],'bond difference').cpu().numpy()
    zs=torch.cat(z).cpu().numpy()
    dirs=[];argmax=[]
    for v,cost in zip(np.split(zs,np.cumsum(list(map(len,z)))[:-1]),x.costs,strict=True):
        cost=cost.numpy()
        top=np.argsort(-v,kind='stable')[:3]
        argmax.append(top[0])
        good=cost[top]<=cost.min()+tpl.LABEL_TIE_ANGSTROM
        dirs.append((good[0],good.any(),cost[top[0]],cost.min()))
    return NS(i=x.r['id'],n=x.r['n'],parent=x.r['parent'],seen=x.r['seen_murcko'],
        y=x.positive.numpy(),logits=logits,tree=float(logits[x.refs].min()),dirs=np.array(dirs),
        top=np.array(argmax))

def summary(rows):
    s=np.concatenate([x.logits for x in rows])
    y=np.concatenate([x.y for x in rows])
    ok=s>0
    d=np.concatenate([x.dirs for x in rows])
    p,r,_=precision_recall_curve(y,s)
    out=dict(count=len(rows),parents=len({x.parent for x in rows}),edges=len(y),positive=int(y.sum()),directions=len(d),
        pr_auc=float(auc(r,p)), AP=float(average_precision_score(y,s)),f1=float(2*(ok&y).sum()/(ok.sum()+y.sum())),
        tree=float(np.mean([x.tree>0 for x in rows])),top1=float(d[:,0].mean()),top3=float(d[:,1].mean()),
        mean_tip_A=float(d[:,2].mean()),rms_A=float(np.sqrt(np.mean(d[:,2]**2))),best_possible_A=float(d[:,3].mean()))
    out['score']=combined(out)
    return out

def strata(rows):
    result={'all':summary(rows)}
    for label,seen in [('seen',1),('unseen',0)]:
        result[label]=summary([x for x in rows if x.seen==seen])
    for label in ('2-3','4-6','7+'):
        result[label]=summary([x for x in rows if group(x.n)==label])
    return result

def scan(data,rows):
    # OPEN processes edges in descending order. Every threshold is a prefix
    # of one pass. Assignment weights do not affect existence of a legal tree.
    import tree_decode
    grid=np.arange(-2.,1.01,.25)
    totals=np.zeros((len(grid),6))
    @lru_cache(32)
    def structure(keys):
        l=data.layouts.get(keys)
        cap=np.array([a.GetTotalNumHs() for k in keys for a in data.bank.reference_mol(k).GetAtoms()])
        return NS(l=l,n=len(keys),atoms=l.site_atom[l.pairs],f=l.atom_fragment,cap=cap)
    for x in sorted(rows,key=lambda x:x.parent):
        s=structure(tuple(data.record('c','val',x.i)['keys']))
        problem=tree_decode.domain(s)
        vals={e:np.zeros(len(v)) for e,v in problem.options.items()}
        selected=tree_decode.forest_open(s,(x.logits,vals),-2.)
        idx=np.array(list(selected),dtype=np.int64)
        use=x.logits[idx][None,:]>grid[:,None]
        totals[:,0]+=use.sum(1)==x.n-1
        totals[:,1]+=(use&~x.y[idx]).sum(1)
        totals[:,2]+=use.sum(1)
        totals[:,3]+=x.tree>grid
        totals[:,4]+=(x.logits[~x.y][None,:]>grid[:,None]).sum(1)
        totals[:,5]+=(~x.y).sum()
    points=[]
    for th,(con,fp,cnt,tree,fpall,negall) in zip(grid,totals):
        c=con/len(rows);precision=(cnt-fp)/max(cnt,1.)
        points.append(dict(threshold=float(th),connected=c,selected_false_fraction=1-precision,
            negative_fpr=fpall/negall,tree=tree/len(rows),balance=2*c*precision/max(1e-15,c+precision)))
    best=max(range(len(points)),key=lambda j:(points[j]['balance'],-abs(points[j]['threshold'])))
    a=b=best
    while a>0 and points[a-1]['balance']>=points[best]['balance']-.01:a-=1
    while b+1<len(grid) and points[b+1]['balance']>=points[best]['balance']-.01:b+=1
    return dict(points=points,peak=points[best],interval=[grid[a],grid[b]])

class Validator:
    def __init__(self,data,enc,progress):
        self.data=data;self.enc=enc;self.progress=progress;self.cache={}
        self.device=next(enc.parameters()).device
        self.items={}
        self.donors={}
        # Circular shift of sorted parent blocks yields a permutation.
        ix=sorted(data.val['c'],key=lambda a:a[1])
        for x,y in zip(ix,ix[len(ix)//2:]+ix[:len(ix)//2]):
            assert x[1]!=y[1]
            self.donors[x[0]]=data.record('c','val',y[0])['pocket_sha256']
        # Avoid identical pocket hashes in the shuffled control.
        original={x[0]:data.record('c','val',x[0])['pocket_sha256'] for x in ix}
        targets={x[0]:x[1] for x in ix}
        sources={x[0]:y[1] for x,y in zip(ix,ix[len(ix)//2:]+ix[:len(ix)//2])}
        for i in targets:
            if original[i]!=self.donors[i]:continue
            j=next(j for j in targets if targets[i]!=sources[j] and targets[j]!=sources[i] and
                   original[i]!=self.donors[j] and original[j]!=self.donors[i])
            self.donors[i],self.donors[j]=self.donors[j],self.donors[i]
            sources[i],sources[j]=sources[j],sources[i]
        assert all(targets[i]!=sources[i] and original[i]!=self.donors[i] for i in targets)
    @torch.no_grad()
    def evaluate(self,nets,k,t,mode='normal'):
        assert mode=='normal' or k=='c'
        for net in nets.values():net.eval()
        result={name:[] for name in nets}
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.manual_seed(SEED+int(t*1000)+(10000 if k=='c' else 0))
            idx=self.data.val[k]
            for j in range(0,len(idx),4):
                if j%400==0:self.progress('validation',source=k,mode=mode,t=t,finished=j,total=len(idx))
                block=idx[j:j+4]
                if (k,j) not in self.items:
                    self.items[k,j]=[self.data.example(k,'val',v[0]) for v in block]
                xs=self.items[k,j]
                token=k,t,j
                if token not in self.cache:
                    assert mode=='normal'
                    poses=noise(self.enc,xs,torch.full((len(xs),),t))
                    obs=build(self.data,xs,poses)
                    hs=[]
                    for s in packs(xs):
                        torch.cuda.manual_seed(SEED+int(t*1000)+j+s.start)
                        hs.extend([v.cpu() for v in encode(self.enc,obs[s])])
                    self.cache[token]=poses,obs,hs
                poses,obs,hs=self.cache[token]
                if mode!='normal':
                    obs=build(self.data,xs,poses,[mode=='null']*len(xs),[self.donors[x.r['id']] for x in xs])
                for s in packs(xs):
                    # Reset edge-frame RNG per pack for reproducible ablations.
                    if mode=='normal':h=[v.to(self.device) for v in hs[s]]
                    else:
                        torch.cuda.manual_seed(SEED+int(t*1000)+j+s.start)
                        h=encode(self.enc,obs[s])
                    for name,net in nets.items():
                        pred=outputs(net,obs[s],h,xs[s])
                        result[name].extend(scored(x,b,z) for x,(b,z) in zip(xs[s],pred,strict=True))
        return result
    def metrics(self,net,k):
        return {keyt(t):strata(self.evaluate({'current':net},k,t)['current']) for t in TIMES}
    def diagnose(self,models):
        comparison={};ablation={};thresholds={};reference={}
        for t in TIMES:
            ts=keyt(t)
            rows=self.evaluate(models,'c',t)
            comparison[ts]={k:strata(v) for k,v in rows.items()}
            actual=rows['C1b']
            ablation[ts]={'normal':comparison[ts]['C1b']}
            reference[ts]={'normal':comparison[ts]['C1']}
            pair={k:models[k] for k in ('C1','C1b')}
            for mode in ('null','shuffled'):
                current=self.evaluate(pair,'c',t,mode)
                for name,dest in [('C1b',ablation),('C1',reference)]:
                    normal,other=rows[name],current[name]
                    assert all(a.i==b.i for a,b in zip(normal,other,strict=True))
                    m=dest[ts][mode]=strata(other)
                    m['paired']=dict(mean_abs_logit_delta=float(np.concatenate([abs(a.logits-b.logits)
                        for a,b in zip(normal,other)]).mean()),direction_switch=float(np.concatenate(
                        [a.top!=b.top for a,b in zip(normal,other)]).mean()))
                    if t==.05:
                        for tag,seq in [(mode,other),('normal',normal)]:
                            if tag=='normal' and mode!='null':continue
                            np.savez(BIG/f'{name}_{tag}.npz',parent=[x.parent for x in seq],
                                tree=[x.tree>0 for x in seq],hit=[x.dirs[:,0].sum() for x in seq],
                                nd=[len(x.dirs) for x in seq],ne=[len(x.y) for x in seq],
                                y=np.concatenate([x.y for x in seq]),score=np.concatenate([x.logits for x in seq]))
            self.progress('thresholds',t=t)
            thresholds[ts]=scan(self.data,actual)
        return dict(comparison=comparison,ablation=ablation,reference_ablation=reference,thresholds=thresholds)
