from gates72 import *
from scipy.stats import rankdata
import gc
def compact(x):
    return NS(**{k:getattr(x,k) for k in ('id','bag','edges','target','y','real','h')})
@torch.no_grad()
def validation(src,enc,net,step):
    net.eval()
    kinds=([0,1,2]*171)[:512]
    used=set();ys=[];ps=[];ranks=[];abl=[];legal=[];examples=[]
    for j in range(0,512,16):
        path=BIG/f'val_{j:03}.pt'
        if not path.exists():
            torch.manual_seed(72100+j)
            xs=src.synthetic(enc,'val_select',kinds[j:j+16],('validation',j),used)
            v=encode(src,enc,xs)
            cached(path,([compact(x) for x in xs],[[a.cpu() for a in row] for row in v],sorted(used)))
        xs,v,seen=load(path);used=set(seen)
        examples.extend([x.id for x in xs])
        b=pack(v,net.chem.device)
        c,e=net(b);_,e0=net(b,True)
        y,t=labels(xs,c.device)
        mask=net.mask(xs)
        require(mask.gather(1,t[:,None]).all().item() and torch.isfinite(c).all() and torch.isfinite(e).all(),'validation logits')
        i=y>0
        def rank(x):
            x=x[i].masked_fill(~mask[i],-torch.inf)
            return ((x>x.gather(1,t[i,None])).sum(1)+1).cpu()
        ranks.append(rank(e));abl.append(rank(e0))
        legal.append(mask[i].sum(1).cpu());ys.append(y.cpu());ps.append(c.softmax(1).cpu())
    require(len(set(examples))==512,'duplicate validation examples')
    y=torch.cat(ys).numpy();p=torch.cat(ps).numpy()
    yhat=p.argmax(1);bad=y>0;pb=1-p[:,0]
    def top(z):
        rank=torch.cat(z).numpy()
        return {str(k):float((rank<=k).mean()) for k in [1,5,10]}
    f1=[2*((y==i)&(yhat==i)).sum()/((y==i).sum()+(yhat==i).sum()) for i in range(3)]
    n=bad.sum()
    auroc=(rankdata(pb)[bad].sum()-n*(n+1)/2)/(n*(~bad).sum())
    m=dict(step=step,complexes=512,counts=Counter(kinds),fragments=len(y),corrupted=int(n),macro_f1=np.mean(f1),auroc=auroc,
           recall_clash=(yhat[y==1]==1).mean(),recall_chem=(yhat[y==2]==2).mean(),fpr=(yhat[y==0]!=0).mean(),
           top=top(ranks),without_pocket=top(abl),random_degree={str(k):np.minimum(1.,k/torch.cat(legal).numpy()).mean() for k in [1,5,10]})
    m['selection']=float((m['macro_f1']+m['top']['5'])/2)
    cached(BIG/f'val_logits_{step}.pt',dict(ids=examples,p=p,y=y))
    write(BIG/f'metrics_{step}.json',m)
    return m
def evaluate(src,enc,net,step):
    file=BIG/f'metrics_{step}.json'
    if not file.is_file():validation(src,enc,net,step)
    history=[read(BIG/f'metrics_{n}.json') for n in range(2000,step+1,2000)]
    write('VAL_METRICS.jsonl',''.join(json.dumps(m,ensure_ascii=False,allow_nan=False)+'\n' for m in history))
    best=max(history,key=lambda m:m['selection'])
    if best['step']==step:cached(R/'best_critic_editor.pt',dict(model=net.state_dict(),metrics=best,step=step))
    state('1',f"第 {step} 步验证完成，Macro-F1 {history[-1]['macro_f1']:.4f}，最佳步数 {best['step']}",step=step)
    net.train()
def calibrate():
    best=load(R/'best_critic_editor.pt')
    d=load(BIG/f"val_logits_{best['step']}.pt")
    scores=np.float32(1.)-d['p'][:,0]
    clean=np.sort(scores[d['y']==0])[::-1]
    rec=dict(split='val_select',step=best['step'],sha=sha(R/'best_critic_editor.pt'),n_clean=len(clean),selection=best['metrics']['selection'])
    for key,rate in [('high',.10),('mid',.25)]:
        t=float(np.nextafter(clean[int(len(clean)*rate)],np.float32(np.inf)))
        fpr=float((clean>=t).mean())
        require(fpr<=rate,'FPR')
        rec[key]=dict(tau=t,fpr=fpr,recall=float((scores[d['y']!=0]>=t).mean()))
    write('CALIBRATED_THRESHOLDS.json',rec)
def schedule(step):
    return 3.e-4*(step/500 if step<=500 else .5*(1+math.cos(math.pi*(step-500)/15500)))
def build_batch(src,enc,step,bank):
    rng=np.random.default_rng(seed('train',step))
    n=0 if step<=10000 else (2,2,3,2,3)[(step-10001)%5]
    kinds=rng.choice(3,size=16-n,p=[.35,.35,.30]).tolist()
    xs=src.synthetic(enc,'train',kinds,('train',step))
    if n:
        require(bool(bank),'real hard samples missing')
        xs.extend(bank[i] for i in rng.integers(0,len(bank),n))
    return xs
def optimize(src,enc,net,opt,xs,micro):
    opt.zero_grad(set_to_none=True)
    csum=sum(1. if y>0 else .15 if y==0 else 0. for x in xs for y in x.y)
    esum=sum(1. if y>0 else .25 for x in xs if not x.real for y in x.y)
    value=0.
    for j in range(0,16,micro):
        sub=xs[j:j+micro]
        lc,_,le,_=losses(net,sub,predict(net,src,enc,sub))
        loss=lc/csum+le/esum
        require(torch.isfinite(loss).item(),'nonfinite train loss')
        loss.backward();value+=float(loss.detach())
    require(all(p.grad is None for p in enc.parameters()),'nonzero gradient on frozen encoder')
    nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return value
def train(src,enc,net,last,bank=None):
    require(read('UNIT_TESTS.json')['passed'] and (R/'DONE_0.json').is_file(),'train blocked')
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01,fused=True)
    path=BIG/'resume.pt';first=0;micro=16;counts=Counter();start=time.perf_counter()
    if path.exists():
        p=load(path);first=p['step'];micro=p['micro'];counts.update(p['counts'])
        net.load_state_dict(p['model']);opt.load_state_dict(p['optimizer'])
        if first and first%2000==0 and not (BIG/f'eval_{first}.done').exists():
            evaluate(src,enc,net,first);write(BIG/f'eval_{first}.done','done')
    require(first<=last and (last==10000 or first>=10000),'resume step')
    state('1',f'开始训练，起点 {first}，本段终点 {last}',pid=os.getpid(),step=first)
    net.train();window=[]
    for step in range(first+1,last+1):
        torch.manual_seed(720000+step)
        xs=build_batch(src,enc,step,bank)
        for group in opt.param_groups:group['lr']=schedule(step)
        while True:
            try:
                torch.manual_seed(1720000+step)
                value=optimize(src,enc,net,opt,xs,micro)
                break
            except torch.cuda.OutOfMemoryError:
                n=incident('oom',traceback.format_exc())
                require(n<=3 and micro>1,'OOM budget')
                micro//=2;opt.zero_grad(set_to_none=True)
            gc.collect();torch.cuda.empty_cache()
        counts.update(['real' if x.real else str(max(x.y)) for x in xs]);window.append(value)
        if step%100==0 or step==first+1:
            cached(path,dict(model=net.state_dict(),optimizer=opt.state_dict(),step=step,micro=micro,counts=dict(counts)))
            state('1',f'训练已达 {step}/16000 步，最近平均损失 {np.mean(window):.5f}',step=step,counts=dict(counts),
                micro=micro,seconds_per_step=(time.perf_counter()-start)/(step-first),lr=schedule(step),peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            window=[]
        if step%2000==0:
            frozen(enc);check_inputs()
            evaluate(src,enc,net,step);write(BIG/f'eval_{step}.done','done')
    frozen(enc)
    if last==10000:mark('1a','合成样本训练 10000 步完成，下一阶段为训练集真实轨迹')
    else:
        require(counts['real']==14400 and sum(counts.values())==256000,'mixture')
        calibrate();mark('1','16000 步训练与验证集阈值校准完成')
