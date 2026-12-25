"""Two independently restartable runs on the registered splits. No test inputs in optimization."""
import safety as s
from support import *
from gate26 import gates
from v3 import metadata,receptor,base,hashes
from val26 import validation,assess
from pep_data import Library,jitter,edit_input
from torch.utils.data import Dataset,DataLoader
import multiprocessing as mp,fcntl

SEED26=642261
ARMS=['V3a','V3b']
def init(i):
    mp.current_process()._config['tempdir']='.work'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    torch.set_num_threads(1)
def collate(x):return x
class Data(Dataset):
    def __init__(self,lib,arm):
        self.lib=lib
        self.esm=arm=='V3b'
        self.cells=[[k for k in part if lib.meta[k]['origin']==origin] for origin in ['pepbench','ProtFrag'] for part in lib.bins]
        check(all(self.cells),'empty training cell')
    def __len__(self):return 8001
    def row(self,k,mode,rng):
        x=self.lib.load(k)
        z,y,aa=edit_input(x,mode,rng,True)
        if mode==1:
            check(z.seq=='A'*x.aa and z.N==5*x.aa+1 and min(aa)>=0,'stub')
            atoms=z.graph.ref_pos[:z.P+z.N]
            atoms.add_(torch.from_numpy(rng.normal(0,rng.uniform(0,.25),atoms.shape)).to(atoms))
            z.truth=aa
            z.rank=rng.permutation(x.aa)
        z.drop_esm=bool(rng.random()<.15)
        z.rec=receptor(metadata(k),self.esm)
        z.id26=k
        del z.mol
        return z,y,aa
    def __getitem__(self,i):
        r=np.random.default_rng(SEED26+(i-1)//5)
        domain=np.stack([r.permutation(np.repeat(np.arange(3),[16,16,8])) for _ in range(2)]).reshape(2,5,8)
        modes=r.permutation(np.repeat([1,2,0],[48,20,12])).reshape(5,16)
        j=(i-1)%5
        r=np.random.default_rng(SEED26+16000+i)
        rows=[]
        for g,m in zip(r.permutation(np.r_[domain[0,j],domain[1,j]+3]),modes[j]):
            cell=self.cells[g]
            rows.append(self.row(cell[r.integers(len(cell))],int(m),r))
        return rows
    def pressure(self):
        rng=np.random.default_rng(2601)
        rows=[self.row(k,[1,2,0,2][j%4],rng) for j,k in enumerate(self.lib.ordered[:16])]
        for j,(z,y,a) in enumerate(rows):z.drop_esm=j%4==0
        return rows

def backward(net,rows,i,micro):
    dev=next(net.parameters()).device
    denom=[max(1,sum(v!=-100 for r in rows for v in r[j])) for j in (1,2)]
    seed_everything(i+SEED26)
    refresh()
    loss=0.
    for start in range(0,len(rows),micro):
        subset=rows[start:start+micro]
        xs=[]
        for z,_,_ in subset:
            q=copy.copy(z);q.graph=z.graph.clone()
            xs.append(q)
        jitter(net,xs)
        seed_everything(SEED26+i*17+start)
        out=net.editing(xs)
        obj=sum(F.cross_entropy(logits,torch.tensor([v for r in subset for v in r[j+1]],device=dev),
            reduction='sum',label_smoothing=.1 if j else 0.)/denom[j] for j,logits in enumerate(out))
        finite(obj)
        obj.backward()
        loss+=obj.detach().item()
    return loss

def step(net,rows,arm,i,micro,gate=False):
    while True:
        net.zero_grad(set_to_none=True)
        failed=False
        try:value=backward(net,rows,i,micro)
        except RuntimeError as e:
            if not oom_error(e):raise
            failed=True
        if not failed:break
        clear(net)
        recovery('retry identical batch',keys=[z.id26 for z,_,_ in rows],arm=arm,step=i,before=micro,after=max(1,micro//2))
        if micro==1:time.sleep(20)
        micro=max(1,micro//2)
    head=net.pep_editor_head
    if gate:
        bad=[k for k,p in head.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.count_nonzero()]
        check(not bad,'gradient '+str(bad))
    norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
    finite(norm)
    return value,norm.item(),micro

def test(arm,dev,record,lib,net,data):
    checks,frozen=gates(net,lib,dev)
    status('INVARIANCE',arm=arm)
    head=net.pep_editor_head
    head.requires_grad_(True).train()
    check({p for p in net.parameters() if p.requires_grad}==set(head.parameters()),'freeze')
    precision(True)
    torch.cuda.reset_peak_memory_stats()
    value,norm,micro=step(net,data.pressure(),arm,0,8,True)
    peak=torch.cuda.max_memory_reserved()/2**30
    clear(net)
    check(hashes(net)==frozen,'preflight immutable')
    write(W/(arm+'_frozen.json'),frozen)
    checks.update(card=record,gradient=dict(tensors=len(list(head.parameters())),norm=norm,loss=value,finite_nonzero=True),
        reserved_peak_GiB=peak,micro=micro,parameters=sum(p.numel() for p in head.parameters()))
    write(W/(arm+'_pre.json'),checks)
    return micro

def fit(arm,dev,record,lib,net,data):
    gate=read('GATE0_M26.json')
    conf=sha(R/'CONFIG.json')
    frozen=read(W/(arm+'_frozen.json'))
    check(gate['passed'] and hashes(net)==frozen and digest(frozen)==gate['before'][arm]['frozen'],'gate provenance')
    seed_everything(SEED26)
    cache=validation(net,lib)
    head=net.pep_editor_head
    head.requires_grad_(True).train()
    opt=torch.optim.AdamW(head.parameters(),weight_decay=.03)
    ema=copy.deepcopy(head).eval().requires_grad_(False)
    monitor=R/('VAL_'+arm.upper()+'.jsonl')
    progress=W/(arm+'_progress.pt')
    best=W/(arm+'_best.pt')
    micro=gate['before'][arm]['micro']
    curves=[];start=0;stream_hash='';elapsed=0.
    if progress.exists():
        o=torch.load(progress,map_location='cpu',weights_only=False)
        check(o['conf']==conf,'resume config')
        head.load_state_dict(o['head']);ema.load_state_dict(o['ema']);opt.load_state_dict(o['opt'])
        curves,start,micro,stream_hash,elapsed=o['curves'],o['step'],min(micro,o['micro']),o['stream'],o['seconds']
        del o
    precision(True)
    if start<8000:
        mp.current_process()._config['tempdir']='.work'
        stream=DataLoader(data,batch_size=None,sampler=range(start+1,8001),num_workers=4,worker_init_fn=init,pin_memory=True,
          persistent_workers=True,prefetch_factor=2,multiprocessing_context='fork',generator=torch.Generator().manual_seed(SEED26),
          collate_fn=collate,timeout=480)
        begin=time.monotonic()
        for i,rows in enumerate(stream,start+1):
            s.STEP=i
            stream_hash=digest([stream_hash,[(z.id26,z.mode,z.drop_esm,y,aa) for z,y,aa in rows]])
            opt.param_groups[0]['lr']=anneal(i,8000,3.e-4,1.e-5,400)
            value,gn,micro=step(net,rows,arm,i,micro)
            opt.step()
            with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(head.parameters()),.005)
            if i==start+1 or i%100==0:
                status('TRAIN',arm=arm,step=i,micro=micro,seconds=(time.monotonic()-begin)/(i-start),loss=value,norm=gn,
                       peak=torch.cuda.max_memory_reserved()/2**30,stream=stream_hash[:14])
            if i%500==0:
                precision(False)
                row=dict(step=i,stream=stream_hash,**assess(ema,cache))
                if not curves or row['balanced']<min(x['balanced'] for x in curves):
                    save(best,dict(state=ema.state_dict(),row=row))
                curves.append(row)
                write(monitor,''.join(json.dumps(q,allow_nan=False)+'\n' for q in curves))
                status('VAL',arm=arm,step=i,balanced_nll=row['balanced'],**row['all38'])
                precision(True)
            if i%200==0 or i%500==0:
                save(progress,dict(head=head.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),curves=curves,
                     step=i,micro=micro,conf=conf,stream=stream_hash,seconds=elapsed+time.monotonic()-begin))
        del stream
        elapsed+=time.monotonic()-begin
    precision(False)
    check(hashes(net)==frozen,'frozen drift')
    o=torch.load(best,map_location='cpu',weights_only=False)
    check(len(curves)==16 and min(curves,key=lambda x:x['balanced'])==o['row'],'editor selection')
    ema.load_state_dict(o['state'])
    opts=[]
    for order in ['NC','confidence']:
        raw=assess(ema,cache,order,fit=True)
        if order=='NC':check(abs(raw['balanced']-o['row']['balanced'])<1.e-6,'NLL parity')
        opts.append(dict(raw=raw,cal=assess(ema,cache,order,raw['temperature_fit'])))
    cal=min([x['cal'] for x in opts],key=lambda x:(x['balanced'],-x['all38']['greedy']))
    net.eval().requires_grad_(False)
    head.load_state_dict(o['state'])
    net.order=cal['order'];net.temperature=cal['T']
    p=W/(arm+'_full.pt')
    save(p,dict(model=net.state_dict(),hp=net.hp,arm=arm,calibration=cal,base=HASH0,step=o['row']['step']))
    verify=base(dev,arm,p)
    after,current=gates(verify,lib,dev)
    check(current==frozen,'serialized bytes')
    check(all(torch.equal(v,verify.state_dict()[k]) for k,v in net.state_dict().items()),'disk recheck')
    write(W/(arm+'_post.json'),after)
    write(W/(arm+'_done.json'),dict(arm=arm,selected=o['row']['step'],options=opts,chosen=cal,curves=sha(monitor),
                sha256=sha(p),config=conf,stream=stream_hash,seconds=elapsed,micro=micro,frozen=digest(current)))
    status('CALIBRATED',arm=arm,step=o['row']['step'],choice=cal)

def run():
    arm,stage=sys.argv[1:]
    preflight()
    check(not LOCK.exists() and read('ESM2_STATUS.json')['coverage']==1.,'prerequisite')
    dev,record=setup(ARMS.index(arm))
    seed_everything(SEED26)
    precision(False)
    lib=Library()
    net=base(dev,arm)
    data=Data(lib,arm)
    status('LOADED',arm=arm,phase=stage)
    {'gate':test,'fit':fit}[stage](arm,dev,record,lib,net,data)
if __name__=='__main__':guard(run)
