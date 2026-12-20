from deco71 import *
import math,gc
def save(path,obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)
def load(path):
    return torch.load(path,map_location='cpu',weights_only=False)
def tests(enc,base,data,dev):
    res=dict(samples=6,transforms=3,probe_max=0.,logit_max=0.,passed=False)
    try:
        net=DecoV2().to(dev).eval()
        rng=np.random.default_rng(7101)
        rows=[data.get('train',i) for i in rng.choice(len(data.rows['train']),6,replace=False)]
        def make6(**kw):
            return make(enc,[observe(r,data.pockets,**kw) for r in rows],rows)
        def run6(fs):
            return torch.cat([r['probe'] for r in fs]),net(fs)
        with torch.no_grad():
            orig=make6()
            a,b=run6(orig)
            for i in range(3):
                c,d=run6(make6(move=(Rotation.random(random_state=rng).as_matrix(),rng.normal(size=3)*10)))
                res['probe_max']=max(res['probe_max'],float((a-c).abs().max()))
                res['logit_max']=max(res['logit_max'],float((b-d).abs().max()))
                require(res['probe_max']<1.e-6 and res['logit_max']<1.e-4,'SE(3) failure')
            bare=make6(drop=True,replacement={'pos':torch.ones(7,3)})
            v,y=run6(bare)
            w,z=run6(make6(drop=True,replacement={'pos':torch.randn(7,3)*100}))
            res['dummy_delta']=max(float((v-w).abs().max()),float((y-z).abs().max()))
            active=torch.cat([r['active'] for r in bare])
            require(res['dummy_delta']==0 and (v[active,:3]==1).all() and (v[active,6:11]==0).all() and (v[active,11:16]==1).all() and (v[active,16:]==0).all(),'bare masking')
            # Carbon wall collinear with a methyl probe, 1.80 A from its added atom.
            o=observe(rows[0],data.pockets)
            j=np.flatnonzero(rows[0]['active'])[0]
            x=o.core_pos.numpy()
            idx=np.array([o.atom[j].item()])
            direction=o.tip.numpy()[j]-x[idx]
            direction/=norm(direction)[:,None]
            tp=rows[0]['types'][j:j+1]
            vals=[]
            for dist in [3.,2.2,1.8]:
                v,m=space(x,idx,direction,x[idx]+(length5(tp)[0,2]+dist)*direction,[6],tp,[False])
                vals.append(float(np.expm1(v[0,8])))
                require(abs(vals[-1]-max(0,2.55-dist)**2)<1.e-5 and abs(m[0,2]-dist)<1.e-5,'wall distance/overlap')
            res['methyl_E75_at_3_2.2_1.8']=vals
            require(vals[0]==0 and vals[0]<vals[1]<vals[2],'wall monotonicity')
        net.train()
        loss(net,orig+bare).backward()
        res['grad_norm']={n:float(p.grad.norm()) if p.grad is not None else 0. for n,p in net.named_parameters()}
        require(all(math.isfinite(x) and x>0 for x in res['grad_norm'].values()),'nonfinite or zero gradient')
        res.update(frozen=audit(enc,base),frozen_gradients=0,parameters=sum(p.numel() for p in net.parameters()),passed=True)
    finally:write('UNIT_TESTS.json',res)
def gate_row(r,o):
    return (o.core_pos.numpy(),r['atom'].astype(int),r['neighbors'],(o.tip.numpy()-o.core_pos.numpy()[r['atom']])/1.45,length5(r['types']))
def fallback(row,p):
    core,atom,nbs,unit,ll=row['gate']
    xyz=list(core);extra={};count=0
    for k in sorted(np.flatnonzero((row['y'].numpy()>=0)&(p.argmax(1)!=0)),key=lambda k:-p[k].max()):
        i=atom[k];nb=list(nbs[k])+extra.get(i,[])
        signs=[1,-1] if len(nbs[k])==3 and bridge_normal(core,i,nbs[k])[1] else [1]
        for t in np.argsort(-p[k],kind='stable'):
            if t==0:break
            opts=[]
            for sign in signs:
                delta=sign*ll[k,t-1]*unit[k]
                q=core[i]+delta
                dp=norm(row['ppos'].numpy()-q).min()
                d=norm(np.array(xyz)-q);d[i]=999.
                vec=np.array(xyz)[nb]-core[i]
                ok=(vec@delta/(norm(vec)*norm(delta))).max()<=np.cos(np.deg2rad(85))
                opts.append((min(dp,d.min()),ok and dp>=1.50 and d.min()>=1.60,q))
            _,ok,q=max(opts,key=lambda v:v[0])
            if ok:
                extra.setdefault(i,[]).append(len(xyz));xyz.append(q)
                break
        count+=int(t!=p[k].argmax())
    return count
@torch.no_grad()
def validate(step,net,enc,data,dev):
    was_training=net.training
    net.eval()
    yy=[];pp=[];soft=hard=fb=0
    total=len(data.rows['val_select'])
    for i in range(0,total,12):
        path=BIG/'val'/f'{i}.pt'
        if not path.exists():
            rr=[data.get('val_select',j) for j in range(i,min(i+12,total))]
            oo=[observe(r,data.pockets) for r in rr]
            fs=make(enc,oo,rr)
            cpu=[dict({k:v.cpu() if torch.is_tensor(v) else v for k,v in f.items()},gate=gate_row(r,o)) for f,r,o in zip(fs,rr,oo)]
            save(path,cpu)
        fs=load(path)
        probs=net(fs).softmax(1).cpu().numpy()
        for f,p in zip(fs,np.split(probs,np.cumsum([len(x['y']) for x in fs])[:-1])):
            y=f['y'].numpy()
            ids=np.flatnonzero((y>=0)&(p.argmax(1)>0))
            t=p[ids].argmax(1)-1
            soft+=int((f['probe'].numpy()[ids,6+t]>0).sum())
            hard+=int((f['mind'][ids,t]<1.5).sum())
            fb+=fallback(f,p)
            yy.append(y[y>=0]);pp.append(p[y>=0])
    net.train(was_training)
    p=np.concatenate(pp)
    out=metrics(np.concatenate(yy),p)
    n=int((p.argmax(1)>0).sum())
    out.update(step=step,model='DecoV2' if step else 'Deco_ArmA',complexes=total,predicted_nonH=n,raw_soft=soft,raw_hard=hard,raw_soft_rate=soft/max(n,1),raw_hard_rate=hard/max(n,1),soft_per_site=soft/len(p),hard_per_site=hard/len(p),fallbacks=fb,fallback_rate=fb/max(n,1),quality=(out['pr_auc']+out['macro_f1'])/2)
    return out
def fit(enc,base,data,dev):
    state('1','固定验证集校准与 20,000 步 CD 训练')
    torch.manual_seed(71012)
    net=DecoV2().to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001)
    last=BIG/'latest.pt'
    step=0;micro=12
    if last.exists():
        d=load(last)
        net.load_state_dict(d['decoder']);opt.load_state_dict(d['optimizer'])
        step=d['step'];micro=d['micro']
    def checkpoint():
        save(last,dict(step=step,decoder=net.state_dict(),optimizer=opt.state_dict(),micro=micro))
    vf=R/'VAL_METRICS.jsonl'
    history=[json.loads(s) for s in vf.read_text().splitlines()] if vf.exists() else []
    def evaluate():
        if step in {r['step'] for r in history}:return
        audit(enc,base)
        out=validate(step,net if step else base,enc,data,dev)
        audit(enc,base)
        out['eligible']=bool(step and out['predicted_nonH'] and out['raw_soft_rate']<=history[0]['raw_soft_rate'])
        if out['eligible'] and out['quality']>max([v['quality'] for v in history if v['eligible']]+[-1]):
            save(R/'best_deco_v2.pt',dict(step=step,decoder=net.state_dict(),quality=out['quality'],encoder=PINS[CKPT],split=sha(R/'SPLIT_AUDIT.json')))
        history.append(out)
        write(vf,''.join(json.dumps(v,allow_nan=False)+'\n' for v in history))
        state('1',f"{step} 步验证完成，综合分 {out['quality']:.5f}，门控前软撞率 {out['raw_soft_rate']:.4%}",step=step)
    if step%2000==0:evaluate()
    while step<20000:
        try:
            j=step+1
            rng=np.random.default_rng(71010000+j)
            ids=rng.choice(len(data.rows['train']),12,replace=False)
            rows=[data.get('train',i) for i in ids]
            obs=[observe(r,data.pockets,rng) for r in rows]
            lr=1.e-6+(.0003-1.e-6)*.5*(1+math.cos(math.pi*(j-1)/19999))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            val=0.
            for i in range(0,12,micro):
                fs=make(enc,obs[i:i+micro],rows[i:i+micro])
                v=loss(net,fs)*(micro/12)
                v.backward();val+=float(v.detach())
            require(all(p.grad is None for p in enc.parameters()),'encoder gradient')
            g=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            step=j
            if step%100==0:
                require(torch.isfinite(torch.cat([p.detach().flatten() for p in net.parameters()])).all(),'nonfinite parameter')
                checkpoint()
                state('1',f'{step}/20000 步，损失 {val:.5f}，学习率 {lr:.8f}',step=step,micro=micro,grad=float(g))
            if step%2000==0:evaluate()
        except torch.cuda.OutOfMemoryError:
            if micro%2 or incident('OOM',traceback.format_exc())>3:raise Red('OOM repair limit')
            micro//=2;opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();checkpoint()
        except Exception as e:
            if not isinstance(e,(Red,AssertionError,FloatingPointError)) and 'nonfinite' not in str(e):checkpoint()
            raise
    if not (R/'best_deco_v2.pt').exists():raise Red('No validation checkpoint passes soft-clash constraint')
    best=load(R/'best_deco_v2.pt')
    require(best['step']==max([r for r in history if r['eligible']],key=lambda x:x['quality'])['step'],'selection')
    write('FROZEN_AFTER.json',dict(before=read('UNIT_TESTS.json')['frozen'],after=audit(enc,base),steps=step,best=best['step'],inputs=check_inputs(),peak_MiB=torch.cuda.max_memory_allocated()/2**20))
    mark('1',f"训练完成，选择第 {best['step']} 步")
