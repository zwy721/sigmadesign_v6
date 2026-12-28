from card import *
import b1, sampler, torch,numpy as np, reader,witness_b
from objectives import seed_everything,noisy
from dataset import Source
from unified_model import UnifiedModel,soft_ports,link_loss,F
from stream import precision as mode
from functools import lru_cache
from types import SimpleNamespace as NS
import math
def precision(train):
    mode(train)
    for k in ('flash','mem_efficient','cudnn'):getattr(torch.backends.cuda,'enable_'+k+'_sdp')(train and k!='cudnn')
    torch.backends.cuda.enable_math_sdp(True)
def atomic_save(path,data):
    f=path.with_suffix('.part')
    with f.open('wb') as w:
        torch.save(data,w);w.flush();os.fsync(w.fileno())
    f.replace(path)
def fingerprint(sd):
    return {k:hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
        for k,t in sd.items() if not k.startswith('linker_head.')}
def load(dev,path=START):
    if path==START:fixed(START,W_SHA)
    doc=torch.load(path,map_location='cpu',weights_only=False)
    st=doc['model']
    m=b1.attach(UnifiedModel(doc['hp'],st['editor_head.chem'],st['editor_head.degree']))
    m.load_state_dict(st,strict=True)
    check(all(torch.equal(t,st[k]) for k,t in m.state_dict().items()) and 'denoiser.model.b1_anchor.weight' in st,'load')
    m.denoiser.diffuser._so3_diffuser.set_device(dev)
    return m.eval().requires_grad_(False).to(dev)
def train_mode(m):
    m.eval().requires_grad_(False)
    m.linker_head.train().requires_grad_(True)
    check(not m.training and m.linker_head.training and all(not mod.training for name,mod in m.named_modules()
        if not name.startswith('linker_head')),'mode')
    train={n for n,p in m.named_parameters() if p.requires_grad}
    check(train and train=={'linker_head.'+n for n,p in m.linker_head.named_parameters()},'parameters')
    return list(m.linker_head.parameters())
class Data(Source):
    def __init__(self,dev=False):
        self.test=dev
        self.sol=witness_b.Solver()
        self.pdb=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
        if dev:
            check(read('DECISION_LOCK.json')['eligible'],'sealed')
            self.allow={x['pocket'] for x in read(M28/'task1b/DEV90_STANDARD.json')+read(M28/'task1b/DEV_K7_10_PANEL.json')['slots']}
            return
        sets=roster()
        self.rows={k:sets[k] for k in ['train','val_select']}
        self.allow={x['pocket'] for rs in self.rows.values() for x in rs}
        self.link=db(C);self.geom=db(K)
        self.cd=self.rows['train']
        self.gg=read(TMP/'geom_k.json')
        self.pools=[self.cd,self.gg]
        self.ks=[np.array([int(x['n']) for x in self.cd]),np.array([x[1] for x in self.gg])]
        self.cdf=[np.cumsum(np.where(k>=7,4.,np.where(k>=4,1.5,1.))) for k in self.ks]
    def fetch(self,p,j):
        if not p:return self.record(self.cd[j])
        i,n=self.gg[j]
        x=reader.get_example(self.geom,'train',i)
        check(x['id']==i and not x['pocket_sha256'] and x['n']==n and not x['quarantined'],'GEOM')
        return x
    def draw(self,j,stress=False):
        rng=np.random.default_rng(642031+j)
        batch=[]
        for p,n in enumerate([12,4]):
            c=self.cdf[p]
            ids=rng.choice(np.flatnonzero(self.ks[p]==10),n,replace=False) if stress else np.searchsorted(c,rng.random(n)*c[-1],side='right')
            batch.extend(self.fetch(p,i) for i in ids)
        rng.shuffle(batch)
        return batch
def grid():
    f=S/'tmp/work/engine/PROTOCOL.json'
    fixed(f,read(A/'BACKEND_LOCK.json')['scoped_protocol_sha'])
    g=read(f)['grids'][sampler.MAIN]
    check(g['refresh']==list(range(0,17,2)),'refresh')
    return g['time']
def times(j,ts):
    rng=np.random.default_rng(942101+j)
    component=rng.choice(3,16,p=[.5,.3,.2])
    jitter=np.clip(rng.choice(ts[:17:2],16)*np.exp(rng.uniform(-.15,.15,16)),.0002,1.)
    t=np.choose(component,[jitter,np.exp(rng.uniform(np.log(.0002),np.log(.25),16)),rng.uniform(.25,1.,16)])
    return t,component
@torch.no_grad()
def extract(m,src,batch,t):
    obs,edges=zip(*(src.linker(x,*noisy(m,x,tt)) for x,tt in zip(batch,t,strict=True)))
    loc,_,h=m.production(obs)
    return loc,h,edges
def hard(pred,obs,edges):
    losses=[]
    for (logits,ports),o,es in zip(pred,obs,edges,strict=True):
        y=torch.zeros(len(logits),device=logits.device,dtype=torch.long)
        y[es]=1
        ce=F.cross_entropy(logits,y,reduction='none')
        pos=ce[es].mean()
        if len(logits)>len(es):
            neg=ce[y==0]
            n=min(max(2*len(es),8),len(neg))
            edge=.5*(pos+.5*neg.mean()+.5*neg.topk(n).values.mean())
        else:edge=pos
        direct=torch.stack([-(soft_ports(o,k,tau=.35).to(z)*z.log_softmax(0)).sum() for k,z in zip(es,ports,strict=True)]).mean()
        losses.append(edge+2*direct)
    return torch.stack(losses).mean()
def update(m,src,j,ts,params,opt,stress=False,inspect=False):
    seed_everything(742151+j)
    examples=src.draw(j,stress)
    t,comp=times(j,ts)
    opt.zero_grad(set_to_none=True)
    obs,h,edges=extract(m,src,examples,t)
    loss=hard(m.linker_head(obs,h,edges),obs,edges)
    loss.backward()
    if inspect:
        detailed={k:float(p.grad.norm()) if p.grad is not None else 0. for k,p in m.linker_head.named_parameters()}
        write(TMP/'gradients.json',detailed)
        check(all(math.isfinite(v) and v>0 for v in detailed.values()),'gradient '+str([k for k,v in detailed.items() if not v]))
    check(all(p.grad is None for p in m.parameters() if not p.requires_grad),'frozen grad')
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    check(bool(torch.isfinite(loss)),'loss')
    opt.step()
    return float(loss.detach()),float(norm),comp,t,[x['n'] for x in examples]
@torch.no_grad()
def vl1(m,src):
    precision(False);m.eval()
    vals=[]
    for i in range(0,128,2):
        seed=742020+i
        seed_everything(seed+1)
        vals.append(float(b1.auxiliary(m,src,'linker',src.rows['val_select'][i:i+2],seed,'val_select')))
    return float(np.mean(vals))
