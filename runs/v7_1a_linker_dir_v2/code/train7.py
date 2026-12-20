"""CD-only adapter, DirV2 objective, hard unit tests and restartable optimization."""
from base7 import *
import torch, numpy as np, random, math, copy, gc
from torch.nn import functional as Fnn
import linker as lk
import backend7 as be
import reader
from scipy.spatial.transform import Rotation

class Data(lk.Data):
    def __init__(self,parts):
        self.parts=parts
        self.ids=read('FIXED_IDS.json')
        self.index=sorted(parts['train'])
        self.bank=be.sol.bank
        self.layouts=be.sol.layouts
        self.alt=reader.Alternatives(self.bank)
        self.db={'c':reader.connect(B,'cd_linker_bare')}
        self.pdb=be.pockets.dbs
        self.sites={k:{v:j for j,v in enumerate(b['site'].tolist())} for k,b in self.bank.bodies.items()}
        require(len(self.bank.bodies)==2183 and '920/C1CCCCCCCCC1' not in self.bank.bodies,'bare bank')
    def record(self,k,split,i):
        key={'train':'train','val':'val_select'}[split]
        require(k=='c' and i in self.parts[key],'forbidden ID')
        r=super().record(k,split,i)
        g,_,h,n=self.parts[key][i]
        require((r['parent'],r['pocket_sha256'],r['n'])==(g,h,n) and bool(h),'record identity')
        return r
    def batch(self,ids,split='train'):
        return [self.example('c',split,int(i)) for i in ids]

def save_pt(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(path)
def load_pt(p):return torch.load(p,map_location='cpu',weights_only=True)
def head(src=None,learn=False):
    net=lk.ConnectionDecoder(be.engine.enc.width)
    net.load_state_dict(be.engine.direction.state_dict() if src is None else load_pt(src)['decoder'],strict=True)
    return net.to(be.engine.dev).requires_grad_(learn).eval()

def reset(seedval):
    torch.manual_seed(seedval)
    random.seed(seedval)
    np.random.seed(seedval)
    return np.random.default_rng(seedval)

def training_device():
    be.engine.enc.native.diffuser._so3_diffuser.set_device(torch.device('cpu'))

def bounds(t):
    return 0 if t<.25 else (1 if t<.60 else 2)

def obs_for(data,xs,times):
    poses=lk.noise(be.engine.enc,xs,torch.as_tensor(times,dtype=torch.float32))
    return lk.build(data,xs,poses)

def observed(data,states,split):
    xs=data.batch([st['id'] for st in states],split)
    poses=[(st['R'],st['T_A'],st['t']) for st in states]
    for x,st in zip(xs,states,strict=True):
        require(st['split']==split and st['k'] in KS and st['pocket']==x.r['pocket_sha256'],'state split or pocket mismatch')
        require(st['refs']==x.refs and all(torch.equal(a,b.float()) for a,b in zip(st['costs'],x.costs,strict=True)),'DAgger truth')
    return xs,lk.build(data,xs,poses)

def geometry(x,o):
    l=x.l
    lengths=(l.tips-l.q[l.site_atom[l.candidate_site]]).norm(dim=-1)
    counts=[len(l.options[e]) for e in x.refs]
    u,v=torch.cat([l.options[e][:,:2] for e in x.refs]).T
    a,b=l.site_atom[l.pairs[x.refs]].repeat_interleave(torch.tensor(counts),dim=0).T
    X=o.core_pos
    delta=X[b]-X[a]
    unit=lambda d:d/d.norm(dim=1,keepdim=True).clamp_min(1.e-6)
    ca=(unit(delta)*unit(o.tips[u]-X[a])).sum(1)
    cb=(-unit(delta)*unit(o.tips[v]-X[b])).sum(1)
    err=(delta.norm(dim=-1)-(lengths[u]+lengths[v])*.5).abs()
    bad=((ca<.35)|(cb<.35)|(err>.35)).float()
    return lk.finite(torch.stack([bad,err,ca,cb],1),'slot geometry').split(counts)

FIELDS=['loss','direction_NLL','bad_mass','edge_BCE','top1','target_MAE_A']
def objective(xs,obs,outputs):
    rows=[]
    for x,o,(b,z) in zip(xs,obs,outputs,strict=True):
        require(len(o.pocket_pos)>0 and x.k=='c' and b.dtype==torch.float32,'CD-only FP32')
        mask=x.positive.to(b.device)
        e=Fnn.binary_cross_entropy_with_logits(b[:,1]-b[:,0],mask.float(),reduction='none')
        edge=torch.stack([e[m].mean() for m in [mask,~mask] if m.any()]).mean()
        terms=[]
        for s,c,g in zip(z,x.costs,geometry(x,o),strict=True):
            y=lk.soft.SoftTarget(torch.ones_like(c,dtype=torch.bool),c.float(),TAU)
            q=(-(y.cost-y.cost.min())/y.tau).softmax(0)
            require(s.dtype==q.dtype==torch.float32 and torch.isfinite(q).all().item(),'target finite')
            target=torch.stack((q,g[:,0],(y.cost==y.cost.min()).float(),g[:,1])).to(b.device)
            k=s.detach().argmax().view(1)
            nll=-torch.dot(target[0],s.log_softmax(0))
            mass=torch.dot(target[1],s.softmax(0))
            hit,mae=target[2:].index_select(1,k).flatten()
            terms.append(torch.stack((nll,mass,hit,mae)))
        nll,mass,hit,mae=torch.stack(terms).mean(0)
        rows.append(torch.stack([nll+.5*mass+.1*edge,nll,mass,edge,hit,mae]))
    return lk.finite(torch.stack(rows),'objective')

def predict(net,xs,obs):
    h=lk.encode(be.engine.enc,obs)
    return lk.outputs(net,obs,h,xs)
def micros(xs,cap):
    for sl in lk.packs(xs):
        for a in range(sl.start,sl.stop,cap):yield slice(a,min(sl.stop,a+cap))

def gate(data):
    tests=dict(passed=False,active=len(data.bank.bodies),quarantine_920=True,zero=[],se3=[])
    try:
        training_device()
        reset(SEED)
        net=head(learn=False)
        enc=be.engine.enc
        xs=data.batch(data.index[:3])
        obs=obs_for(data,xs,[.05,.30,.75])
        with torch.no_grad():
            h=lk.encode(enc,obs)
            c0=be.engine.direction
            require(all(torch.equal(v,net.state_dict()[k]) for k,v in c0.state_dict().items()),'C0 state')
            require(not any(p.requires_grad for m in (c0,net) for p in m.parameters()),'inference flags')
            a,b=[lk.outputs(m,obs,h,xs,True) for m in [c0,net]]
            scores=lambda out:torch.cat([v for _,parts in out for v in parts])
            tests['c0_max_diff']=float((scores(a)-scores(b)).abs().max())
            tests['slot_count']=int(scores(a).numel())
            require(tests['c0_max_diff']==0. and torch.equal(scores(a),scores(b)),'C0 parity')
            # Compare an independent checkpoint copy in the trainable configuration too.
            # Preserve the real C0 in its frozen inference configuration at all times.
            ref_train=lk.baseline(enc.width,be.engine.dev).requires_grad_(True)
            net.requires_grad_(True)
            u,v=[scores(lk.outputs(m,obs,h,xs,True)) for m in (ref_train,net)]
            tests['c0_trainable_pair_max_diff']=float((u-v).abs().max())
            tests['unmatched_grad_flags_diagnostic']=float((scores(a)-v).abs().max())
            require(tests['c0_trainable_pair_max_diff']==0. and torch.equal(u,v),'trainable copies parity')
            del ref_train,u,v
            net.requires_grad_(False)
            # The stock sinusoid forces float32. Use v6-2d's double-only basis for this copy.
            dual=copy.deepcopy(net)
            high=lk.Time(64)
            high.load_state_dict(net.time.state_dict())
            dual.time=high.to(be.engine.dev)
            dual.double().eval()
            rng=np.random.default_rng(291)
            for x,o in zip(xs,obs):
                fixed=lk.encode(enc,[o])[0].double()
                def f64(u):return scores(lk.outputs(dual,[u],[fixed],[x],True))
                def f32(u):
                    osrc=[lk.frame(u)]
                    return scores(lk.outputs(net,osrc,lk.encode(enc,osrc),[x],True))
                dest=f64(lk.move(o,torch.eye(3,dtype=torch.double),torch.zeros(3,dtype=torch.double)))
                ref=f32(o)
                for _ in range(3):
                    moved=lk.move(o,torch.from_numpy(Rotation.random(random_state=rng).as_matrix()),torch.from_numpy(rng.normal(size=3)))
                    e64=float((dest-f64(moved)).abs().max())
                    e32=float((ref-f32(moved)).abs().max())
                    tests['se3'].append(dict(id=x.r['id'],decoder_fp64=e64,end_to_end_fp32=e32))
                    require(e64<1e-10 and e32<5e-5,'SE(3) invariance')
        net.requires_grad_(True).train()
        losses=objective(xs,obs,predict(net,xs,obs))
        losses[:,0].mean().backward()
        be.check_frozen()
        tests['frozen_grad_count']=sum(p.grad is not None for p in enc.parameters())
        norms={k:float(lk.finite(p.grad,k).norm()) for k,p in net.named_parameters() if p.grad is not None}
        tests['grad_norms']={prefix:math.sqrt(sum(v*v for k,v in norms.items() if k.startswith(prefix))) for prefix in ['template_head','candidate_proj','layers','site_proj','bond_head']}
        require(all(math.isfinite(v) and v>0 for v in tests['grad_norms'].values()),'direction/trunk gradient')
        tests['force_sign']=be.sign_test()
        enc.native.diffuser._so3_diffuser.set_device(be.engine.dev)
        for j in be.panel()[:4]:
            r=be.run_slot(j,ARMS[0],be.engine.direction,BIG/'regression')
            require(set(r['A3_max_abs_A'])=={'full','bare'},'empty regression')
            tests['zero'].append(dict(slot=j['slot'],max_diff_A=r['A3_max_abs_A'],input_sha=r['input_sha'],prior_sha=r['prior_sha']))
            write('UNIT_TESTS.json',tests)
        be.fingerprint(0)
        tests.update(passed=True,fp64_scope='decoder, fixed invariant scalar features',fp32_scope='protein frame + frozen encoder + decoder')
    finally:write('UNIT_TESTS.json',tests)
    mark(0,tests_sha=sha(R/'UNIT_TESTS.json'),split_sha=sha(R/'SPLIT_AUDIT.json'))

def metrics(mat):
    return dict(zip(FIELDS,lk.finite(mat,'metrics').mean(0).tolist()))
@torch.no_grad()
def validate(data,net,proxy,cap):
    net.eval()
    rng=reset(SEED+91)
    ids=data.ids['static']
    bands=np.repeat([0,1,2],[256,154,102])
    rng.shuffle(bands)
    ts=rng.uniform(np.array([.002,.25,.60])[bands],np.array([.25,.60,.90])[bands])
    def sweep(states):
        out=[]
        for j in range(0,512,16):
            if states is None:
                xs=data.batch(ids[j:j+16],'val')
                obs=obs_for(data,xs,ts[j:j+16])
            else:xs,obs=observed(data,states[j:j+16],'val')
            for sl in micros(xs,cap):
                out.append(objective(xs[sl],obs[sl],predict(net,xs[sl],obs[sl])).cpu())
        return torch.cat(out)
    m=sweep(None)
    r=dict(static=metrics(m),bands={k:metrics(m[bands==i]) for i,k in enumerate(['low','mid','high'])})
    r['score']=r['static']['direction_NLL']
    if proxy is not None:
        require(len(proxy)==512,'128 x 4 proxy')
        r['proxy']=metrics(sweep(proxy))
        r['score']=.5*(r['score']+r['proxy']['direction_NLL'])
    require(math.isfinite(r['score']),'nonfinite selection')
    return r

def step_data(data,stage,step,states):
    rng=reset(SEED+stage*100000+step)
    nd=(5 if step%5 else 4) if stage==2 else 0
    n=16-nd
    xs=data.batch([data.index[i] for i in rng.integers(len(data.index),size=n)])
    u=rng.random(n)
    t=rng.uniform(np.where(u<.5,.002,np.where(u<.8,.25,.60)),np.where(u<.5,.25,np.where(u<.8,.6,.90)))
    obs=obs_for(data,xs,t)
    weights=[(.70 if nd else 1.)/n]*n
    if nd:
        dx,do=observed(data,[states[i] for i in rng.integers(len(states),size=nd)],'train')
        xs.extend(dx);obs.extend(do);weights.extend([.30/nd]*nd)
    require(len(xs)==16 and abs(sum(weights)-1.)<1e-7,'batch')
    return xs,obs,torch.tensor(weights,device=be.engine.dev),nd

def train(data,stage,states=None,proxy=None):
    require(read('UNIT_TESTS.json')['passed'] and read('SPLIT_AUDIT.json')['passed'] and done(0),'hard gates')
    training_device()
    net=head(None if stage==1 else S1,True)
    opt=torch.optim.AdamW(net.parameters(),weight_decay=.01,lr=1.e-4,fused=True)
    cfg=read('CONFIG.json')['stage'+str(stage)]
    total,interval,warm=cfg['steps'],cfg['validation'],cfg['warmup']
    bestfile=S1 if stage==1 else S2
    last=BIG/f'latest_s{stage}.pt'
    sel=R/f'STAGE{stage}_VAL.jsonl'
    start=0
    history=lines(sel) if sel.exists() else []
    capfile=R/f'MICROBATCH_{stage}.json'
    cap=read(capfile)['cap'] if capfile.exists() else 4
    if last.exists():
        ck=load_pt(last)
        net.load_state_dict(ck['decoder'])
        opt.load_state_dict(ck['optimizer'])
        start=ck['step']
        require(ck['stage']==stage and ck['ids']==sha(R/'FIXED_IDS.json'),'resume fingerprint')
        del ck
    def evaluate(step):
        if any(r['step']==step for r in history):return
        r=validate(data,net,proxy,cap)
        improved=not history or r['score']<min(q['score'] for q in history)
        if improved:
            if step==0:shutil.copyfile(S1,bestfile)
            else:save_pt(bestfile,dict(stage=stage,step=step,score=r['score'],decoder=net.state_dict()))
        history.append(dict(step=step,stage=stage,improved=improved,best_sha=sha(bestfile),**r))
        jsonlines(sel,history)
        state(stage,f'验证完成 {step}/{total}',step=step,score=r['score'],improved=improved)
        be.fingerprint(stage)
    if start%interval==0 and (start or stage==2):evaluate(start)
    wall=time.monotonic()
    for step in range(start+1,total+1):
        rate=cfg['lr']*(step/warm if step<=warm else .5*(1+math.cos(math.pi*(step-warm)/(total-warm))))
        for group in opt.param_groups:group['lr']=rate
        net.train()
        xs,obs,w,nd=step_data(data,stage,step,states)
        opt.zero_grad(set_to_none=True)
        vals=[]
        for sl in micros(xs,cap):
            loss=objective(xs[sl],obs[sl],predict(net,xs[sl],obs[sl]))
            (loss[:,0]*w[sl]).sum().backward()
            vals.append(loss.detach())
        be.check_frozen()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        tensors=list(net.parameters())+[t for group in opt.state.values() for t in group.values() if torch.is_tensor(t)]
        with torch.no_grad():
            lk.finite(torch.stack(torch._foreach_norm(tensors)),'optimizer')
        record=dict(step=step,lr=rate,gradient=float(norm),microbatches=len(vals),dagger=nd,
            metrics=metrics(torch.cat(vals)),mean_step_s=(time.monotonic()-wall)/(step-start))
        if step%100==0:
            save_pt(last,dict(stage=stage,step=step,ids=sha(R/'FIXED_IDS.json'),decoder=net.state_dict(),optimizer=opt.state_dict()))
        if step<=3 or step%50==0:
            write(BIG/f'train{stage}_{step:05d}.json',record)
            state(stage,f'训练 {step}/{total}',**record)
        if step%interval==0:evaluate(step)
    best=min(history,key=lambda x:x['score'])
    require(len(history)==8+int(stage==2) and sha(bestfile)==history[-1]['best_sha'],'selection history')
    mark(stage,best_step=best['step'],best_sha=sha(bestfile),score=best['score'],fallback=best['step']==0)
