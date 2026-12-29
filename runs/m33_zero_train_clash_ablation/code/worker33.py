from inputs33 import *
from unittest.mock import patch
import time
from types import SimpleNamespace as NS
import torch
import numpy as np
from stream import precision as mode
from dataset import Source
from objectives import seed_everything
import b1, sampler as sm, witness_b
sys.path.append(str(M25/'code'))
import mechanisms as mech
from launcher33 import owner

def precision(training):
    check(training is False,'no training')
    mode(False)
    for k in ('flash','mem_efficient','cudnn'):getattr(torch.backends.cuda,'enable_'+k+'_sdp')(False)
    torch.backends.cuda.enable_math_sdp(True)

def fp32():
    check(torch.are_deterministic_algorithms_enabled() and not torch.is_grad_enabled() and
          not torch.is_autocast_enabled() and not torch.is_autocast_enabled('cpu') and
          not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'FP32')

class Dev(Source):
    def __init__(self):
        self.allow=set(payloads())
        self.sol=witness_b.Solver()
        self.pdb=[db(TRAIN_DB),db(EXTRA_DB)]

def engine(dev,inter):
    fixed(START,W_SHA)
    doc=torch.load(START,map_location='cpu',weights_only=False)
    st=doc['model']
    net=b1.attach(b1.UnifiedModel(doc['hp'],st['editor_head.chem'],st['editor_head.degree']))
    net.load_state_dict(st,strict=True)
    net.denoiser.diffuser._so3_diffuser.set_device(dev)
    net.eval().requires_grad_(False).to(dev)
    if inter:
        fixed(EMA,INTER_SHA)
        mech.enable(net)
        st=torch.load(EMA,map_location='cpu',weights_only=False)['model']
        net.load_state_dict(st,strict=True)
    net.eval().requires_grad_(False)
    check(all(t.dtype==st[k].dtype and t.cpu().contiguous().numpy().tobytes()==st[k].contiguous().numpy().tobytes()
              for k,t in net.state_dict().items()),'loaded model bits')
    check(all(p.dtype==torch.float32 and not p.requires_grad for p in net.parameters()),'model dtype')
    e=sm.Sampler(Dev(),net,.79)
    precision(False)
    check(abs(e.z.floor+4.59511985)<1.e-7,'threshold')
    return e

def audit(e,s,r,root,name,init,split=False):
    z=e.z
    doc=read(root/(name+'.json'))
    q=doc['row']
    v=z.saved(root/(name+'.pt'))
    first=0 if name==sm.MAIN else 8
    check(doc['protocol']==v['protocol']==z.version and q['complete'] and q['arm']==name,'protocol')
    check(q['id']==s.i==v['id'] and v['seed']==r['seed']==q['seed'] and q['init']==init,'identity')
    check([x['k'] for x in doc['steps']]==list(range(first,17)) and q['steps']==17-first,'grid')
    trace={k:v0['graph'] for k,v0 in doc['decisions'].items()}
    check(sorted(map(int,trace))==list(range(first,17,2))+[17],'refresh')
    prev=init
    for x in doc['steps']:
        k=x['k']
        check(x['pre']==prev and x['refresh']==(k%2==0) and x.get('graph')==(trace[str(k)] if k%2==0 else None),'step chain')
        prev=x['post']
        check(x['reverse']==z.rng(s.i,r['seed'],k,'reverse') and x['native_frame']==z.rng(s.i,r['seed'],k,'native_frame'),'rng')
        check(x['dT_bound_A']<=.20 and x['dR_bound_rad']<=.12 and bool(x.get('extra_weight'))==split,'bounds')
        if name==sm.W:
            check(x['prot_alpha']==e.alpha and x['prot_c']==.90 and x['prot_dummy_force']==0,'A3')
        else:check(x.get('prot_alpha',0)==x['pairs_active']==0,'native main')
    check(prev==q['terminal']==z.hash_t(v['T'],v['R']) and torch.equal(z.validate(s,v['T'],v['R'])[0],v['core_A']),'terminal')
    check(v['output']==z.assess.signature(trace['17'])==z.assess.signature(json.loads(q['output'])),'graph')
    z.check(s,v['output'])
    maxima={k:max(x.get(k,0) for x in doc['steps']) for k in ['dT_bound_A','dR_bound_rad','peak_over_cap','residual','intra_max']}
    steps=[(x['k'],x['native_frame'],x['reverse'],x['pre'],x['post']) for x in doc['steps']]
    return NS(q=q,v=v,trace=trace,rng=digest(steps),peak=maxima,metrics=mech.risk(e,s,v))

def run_path(e,s,r,root,name,prior,base,control,active):
    import dual
    z=e.z
    oldstep=z.instrument
    call=e.forces
    inter=getattr(e.net.backbone,'inter',None)
    flags=[]
    state=[]
    def step(pack,k,debug):
        check(len(pack)==1 and pack[0].arm==name,'one trajectory')
        state.append(k)
        try:return oldstep(pack,k,debug)
        finally:state.pop()
    def forces(b,t):
        fp32()
        k,=state
        on=bool(active and name==sm.MAIN and 0<=k<=10)
        flags.append((k,on))
        if inter is None:
            check(not on,'missing inter')
            return call(b,t)
        check(not inter.active,'stale switch')
        before=inter.calls
        inter.active=on
        try:
            result=call(b,t)
            check(inter.calls-before==int(on) and (on or inter.n==0),'switch calls')
            return result
        finally:inter.active=False
    check(not (root/(name+'.json')).exists(),'unexpected cached trajectory')
    with patch.object(z,'instrument',step),patch.object(e,'forces',forces),patch.object(e,'control',control),patch.object(dual,'combine',control):
        if name==sm.MAIN:e.simulate(s,r['seed'],name,root,prior)
        else:e.simulate(s,r['seed'],name,root,prior,(base.q,base.v),a3=True)
    start=0 if name==sm.MAIN else 8
    check(flags==[(k,bool(active and name==sm.MAIN and k<=10)) for k in range(start,17)],'activation grid')
    return audit(e,s,r,root,name,r['prior_sha'] if not start else base.q['terminal'],split=bool(start))

def world(row,kind='full'):return row['files'].get(kind,{}).get('sha256','')

def slot(e,r,stage):
    a={'baseline':0,'split':2,'off':'off','inter':3}[stage]
    pk=e.src.pocket(r['pocket'])
    root=folder(r,a)
    root.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(r['seed'])
    s=e.sample(r['pocket'],r['bag'],pk,root)
    mech.radii(s)
    z=e.z
    z.activate(sm.MAIN)
    prior=z.start(s.i,r['seed'])
    init=z.hash_t(*prior)
    check(init==r['prior_sha'],'prior')
    legacy=read(old(r)/'0/summary.json') if a in (0,2,'off') else None
    if a in (0,2):
        main=audit(e,s,r,old(r)/'common',sm.MAIN,init)
        check(main.q==legacy['main'],'main reuse')
    else:main=run_path(e,s,r,root,sm.MAIN,prior,None,e.control,a==3)
    raw=main.q
    native_energy=sm.contact(s,main.v)['E90']
    native=sm.force6.trigger(raw,native_energy)
    need=native if a==0 else bool(raw['eligible'] and (not raw['success'] or main.metrics['E_total']>0))
    w=None
    if a==0:
        check(need==bool(legacy['suffix']),'trigger')
        if need:
            w=audit(e,s,r,old(r)/'0',sm.W,raw['terminal'])
            check(w.q==legacy['suffix'],'suffix reuse')
        use,why=sm.force6.choose_prot(raw,w.q if w else None,native_energy,sm.contact(s,w.v if w else None).get('E90'))
    else:
        if need:w=run_path(e,s,r,root,sm.W,prior,main,mech.mount(e),False)
        use,why=mech.choose_prot_intra(raw,w.q if w else None,main.metrics,w.metrics if w else None)
    picked=w if use else main
    check(not raw['success'] or picked.q['success'],'raw protection')
    if a in (2,'off') and legacy['row']['output']['bare_success'] and not picked.q['success']:
        check(not raw['success'] and legacy['suffix']['success'],'native rescue guard')
        picked=audit(e,s,r,old(r)/'0',sm.W,raw['terminal'])
        why='protect_native_W_rescue'
    fp32()
    rows,probs=mech.decorate(e,s,picked.q,picked.v,pk,root/'picked',a==0)
    if a==0:
        baseline=rows[0]
        prev=legacy['row']
        ref=r['ref']
        check(prev['initial']==init and prev['bag']==r['bag'] and prev['terminal']==picked.q['terminal'],'baseline pose')
        check(prev['selection']==why and prev['selected']==picked.q['arm']==ref['selected'],'selection')
        check(world(prev)==world(baseline)==ref['world_sha'] and world(baseline,'bare')==world(prev,'bare'),'world')
        check(baseline['output']==prev['output'] and baseline['output']['success']==int(ref['success']),'replay output')
        for key,f in prev['files'].items():
            check(M29/'.work'/f['path']==old(r)/'0/picked'/('D2.rdmol' if key=='full' else 'bare.rdmol'),'archive path')
            fixed(M29/'.work'/f['path'],f['sha256'])
        check(bool(world(baseline)) or 'disconnected' in baseline['output']['failure'],'missing world')
    for idx,row in enumerate(rows):
        arm=1 if idx else a
        dest=folder(r,arm)
        dest.mkdir(parents=True,exist_ok=True)
        for f in row['files'].values():fixed(TMP/f['path'],f['sha256'])
        out=row['output']
        check(out['strict']==int(out['success'] and out['added']>0),'strict')
        actions=root/'picked'/('D2_actions.json' if arm==0 else 'DI_actions.json')
        rejected=Counter(g for action in (read(actions) if actions.exists() else []) for t in action['trials'] for g in t['rejected_by'])
        info=dict(arm=arm,slot=r['slot'],panel=r['panel'],initial=init,main_terminal=raw['terminal'],terminal=picked.q['terminal'],
            trace=digest(main.trace),suffix_trace=digest(w.trace) if w else '',main_rng=main.rng,suffix_rng=w.rng if w else '',
            native_trigger=int(native),W=int(need),main_success=raw['success'],W_success=w.q['success'] if w else None,
            selected=picked.q['arm'],selection=why,metrics=picked.metrics,raw_metrics=main.metrics,world_sha256=world(row),
            bare_sha256=world(row,'bare'),probs_sha256=hashlib.sha256(probs.tobytes()).hexdigest() if probs is not None else '',
            peak=w.peak if w else main.peak,active_steps=11 if a==3 else 0,rejected=rejected,row=row)
        sm.record(dest/'summary.json',info)
    fp32()
    if a in (3,'off'):check(not e.net.backbone.inter.active,'inter leak')

def worker():
    stage,rank,n=sys.argv[1:]
    rank,n=int(rank),int(n)
    owner()
    check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==os.environ['CUDA_VISIBLE_DEVICES'],'UUID')
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    seed_everything(642011)
    precision(False)
    check(torch.arange(5.,device='cuda').square().sum()==30,'CUDA self test')
    status('SELFTEST',stage_name=stage,rank=rank,uuid=os.environ['CUDA_VISIBLE_DEVICES'])
    data=panels()
    if stage=='off':data=[r for r in data if r['panel']=='D2' and r['slot']==0]
    e=engine(torch.device('cuda:0'),stage in ('off','inter'))
    status('INFERENCE',stage_name=stage,worker=rank)
    for j,r in enumerate(data[rank::n],1):
        owner()
        slot(e,r,stage)
        if j%5==0 or j==1:status('SLOTS',stage_name=stage,worker=rank,done=j)
    owner()
    if stage=='inter':check(e.net.backbone.inter.calls==11*len(data[rank::n]),'active count')
    if stage=='off':check(e.net.backbone.inter.calls==0,'off calls')
if __name__=='__main__':worker()
