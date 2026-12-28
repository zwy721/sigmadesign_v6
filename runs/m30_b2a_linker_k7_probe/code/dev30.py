from card import *
from panel30 import *
from unittest.mock import patch

def slot(sm,e,r,name):
    import torch
    z=e.z
    d=folder(name,r)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/'summary.json'
    if dest.exists():
        check(read(dest)['lock']==sha(R/'DECISION_LOCK.json'),'resume')
        return
    h,sd,bag=r['pocket'],r['seed'],r['bag']
    pk=e.src.pocket(h)
    torch.manual_seed(sd)
    s=e.sample(h,bag,pk,d)
    prior=z.start(s.i,sd)
    check(z.hash_t(*prior)==r['prior_sha'],'prior')
    early=name.endswith('earlylock')
    refresh=list(range(0,11 if early else 17,2))
    original=z.basepath.spec
    choose=z.choose
    def spec(arm):
        sch=original(arm)
        if arm==sm.MAIN:
            check(sch['refresh']==list(range(0,17,2)),'grid')
            return dict(sch,refresh=refresh)
        return sch
    def terminal(t,v,k,threshold):
        if t.arm!=sm.MAIN or k!=17 or not early:return choose(t,v,k,threshold)
        # Keep the normal terminal port DP. Its feasible edge domain is fixed to step 10.
        sel=z.assign(s,list(t.h.sel),v[1])
        check(sel is not None and set(sel)==set(t.h.sel),'terminal lock')
        t.attempt=sel
        cond,reason=z.source_build(s,sel)
        check(cond is not None,'terminal '+str(reason))
        return sel,cond
    with patch.object(z.basepath,'spec',spec),patch.object(z,'choose',terminal):
        raw,v=e.simulate(s,sd,sm.MAIN,d,prior)
    z.activate(sm.MAIN)
    def audit(arm,steps):
        doc=read(d/(arm+'.json'))
        check(doc['row']['status']!='severe_motion_guard','motion guard')
        for x in doc['steps']:
            k=x['k']
            check(x['refresh']==(k in steps) and x['dT_bound_A']<=.2 and x['dR_bound_rad']<=.12,'schedule')
            check(x['reverse']==z.rng(s.i,sd,k,'reverse') and x['native_frame']==z.rng(s.i,sd,k,'native_frame'),'RNG')
        if doc['row']['complete']:check(sorted(map(int,doc['decisions']))==steps+[17],'refresh')
        return doc
    main=audit(sm.MAIN,refresh)
    trace={k:sorted(map(int,vv['graph'])) for k,vv in main['decisions'].items()}
    if early and raw['complete']:check(trace['10']==trace['17'],'changed after lock')
    prefix=[x['post'] for x in main['steps'][:12]]
    if name=='D2_B2a_earlylock':
        prev=read(folder('D2_B2a',r)/'summary.json')
        check(prev['prefix']==prefix,'early steps differ')
    E=sm.contact(s,v).get('E90')
    ref=u=None
    if raw.get('eligible') and sm.force6.trigger(raw,E):
        ref,u=e.simulate(s,sd,sm.W,d,prior,(raw,v),a3=True)
        audit(sm.W,list(range(8,17,2)))
    use,why=sm.force6.choose_prot(raw,ref,E,sm.contact(s,u).get('E90'))
    q,pose=(ref,u) if use else (raw,v)
    check(not raw['success'] or q['success'],'protected success')
    row=e.decorate(s,q,pose,pk,d/'picked')['D2']
    row.update(bag=bag,initial=raw.get('init'),terminal=q.get('terminal'),selection=why,selected=q['arm'])
    check(row['initial']==r['prior_sha'],'prior journal')
    sm.record(dest,dict(lock=sha(R/'DECISION_LOCK.json'),row=row,main=raw,suffix=ref,trace=trace,prefix=prefix))
    print(name,r['slot'],row['output']['failure'],flush=True)

def gpu(rank,n,extra):
    os.environ['OUT']=str(TMP/f'engine_{rank}')
    dev=device('dev30')
    from link30 import load,Data,fingerprint,seed_everything,precision,torch,sampler as sm
    sys.path.append(str(M25/'code'))
    import empty_sites
    sm.Sampler.decorate=empty_sites.decorate
    original=empty_sites.store_mol
    def atomic(m,pk,path):
        t=path.with_suffix('.part')
        result=original(m,pk,t)
        t.replace(path)
        return dict(result,path=str(path.relative_to(TMP)))
    empty_sites.store_mol=atomic
    torch.set_grad_enabled(False)
    seed_everything(642011)
    d=locked()
    data=panels()
    m=load(dev,START if extra else TMP/d['file'])
    check(fingerprint(m.state_dict())==read('FROZEN_SHA256.json'),'nonlinker changes')
    src=Data(dev=True)
    expected=read(B/'ASSETS.json')['pocket_payload_sha256']
    for h in src.allow:
        for con in src.pdb:
            item=con.execute('select payload from pockets where sha=?',(h,)).fetchone()
            if item:break
        check(item and hashlib.sha256(item[0]).hexdigest()==expected[h],'pocket')
    e=sm.Sampler(src,m,.79)
    precision(False)
    check(abs(e.z.floor+4.59511985)<1e-7,'threshold')
    for name in programs(extra):
        for r in data[name[:2]][rank::n]:
            owner()
            slot(sm,e,r,name)

if __name__=='__main__':
    extra=int(sys.argv[1])
    check(extra in (0,1),'stage')
    if len(sys.argv)>2:gpu(int(sys.argv[2]),int(sys.argv[3]),extra)
    else:
        locked();programs(extra);owner()
        n=3
        children=[subprocess.Popen([sys.executable,'-Bu',__file__,str(extra),str(i),str(n)]) for i in range(n)]
        codes=[p.wait() for p in children]
        check(not any(codes),'dev worker '+str(codes))
