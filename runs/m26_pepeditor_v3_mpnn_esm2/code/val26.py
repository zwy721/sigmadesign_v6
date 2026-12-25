"""Validation only. Use free-running predictions, never true AR prefixes."""
from support import *
from v3 import rollout,metadata,receptor
from pep_data import edit_input,jitter
from train import calibrate
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

def draw(logits,rng):
    a=(logits/.7).softmax(0).cpu().numpy().astype(float)
    a/=a.sum()
    ix=np.argsort(-a,kind='stable')
    take=ix[:1+int((a[ix].cumsum()<.9).sum())]
    return int(rng.choice(take,p=a[take]/a[take].sum()))

def stats(rows,cut):
    y,s=np.array(sum([r['risk'] for r in rows],[])).T
    n=sum(r['n'] for r in rows)
    calls=s>=cut
    p=y.sum()
    return dict(cases=len(rows),residues=n,nll=sum(r['loss'] for r in rows)/n,
        greedy=sum(r['hits'] for r in rows)/n,sampled=sum(r['sampled'] for r in rows)/n,
        auroc=float((rankdata(s)[y==1].sum()-p*(p+1)/2)/p/(len(y)-p)),
        f1=float(2*(y*calls).sum()/(p+calls.sum())))

@torch.no_grad()
def validation(net,lib):
    precision(False)
    seed_everything(SEED25)
    rng=np.random.default_rng(SEED25)
    cache=[]
    for k in lib.val:
        x=lib.load(k)
        items=[]
        for mode in (1,2,0):
            z,flag,aa=edit_input(x,mode,rng,True)
            z.rec=receptor(metadata(k),net.pep_editor_head.esm)
            if mode==1:targets=aa
            items.append((z,flag))
        jitter(net,[z for z,_ in items])
        local,_,h=net.production([z for z,_ in items])
        cache.append((lib.meta[k]['origin'],targets,[v for _,f in items[1:] for v in f],
                      h,local))
    return cache

@torch.no_grad()
def assess(head,cache,order='NC',T=1.,fit=False):
    rows=[];outputs={'pepbench':[],'ProtFrag':[]}
    for j,(origin,aa,y,h,obs) in enumerate(cache):
        state=head.encode(h[0],obs[0])
        seq,logits,_=rollout(head,state,len(aa),order=order,temperature=T)
        truth=torch.tensor(aa,device=logits.device)
        outputs[origin].append((logits.double().cpu()*T,truth.cpu()))
        rng=np.random.default_rng(SEED25+j)
        sampled=rollout(head,state,len(aa),lambda v,_:draw(v,rng),order,T)[0]
        risks=head(h[1:],obs[1:])[0].softmax(1)[:,1]
        finite(logits,risks)
        hits=lambda s:sum(v==u for v,u in zip(s,aa,strict=True))
        rows.append(dict(domain=origin,loss=F.cross_entropy(logits,truth,reduction='sum').item(),hits=hits(seq),
                 sampled=hits(sampled),risk=list(zip(y,risks.tolist(),strict=True)),n=len(aa)))
    cut=float(calibrate([(s,y) for r in rows for y,s in r['risk']]))
    out={g:stats([r for r in rows if r['domain']==g],cut) for g in outputs}
    out.update(order=order,T=T,threshold=cut,all38=stats(rows,cut),balanced=.5*(out['pepbench']['nll']+out['ProtFrag']['nll']))
    if fit:
        def nll(t):
            return np.mean([F.cross_entropy(torch.cat([v[0] for v in data])/t,torch.cat([v[1] for v in data])).item()
                           for data in outputs.values()])
        opt=minimize_scalar(nll,bounds=(.5,2.5),method='bounded')
        out['temperature_fit']=float(min([.5,opt.x,2.5],key=nll))
    return out
