from backend import *
from unittest.mock import patch
from cards28 import acquire,subprocess
from concurrent.futures import ThreadPoolExecutor
import math
ARMS=['Base_A3','A3_IntraBound','A3_SoftPort_Suffix','A3_SoftPort_MidLow','Intra_only','Boundary_only']
def folder(r):return TMP/'gen'/r['panel']/str(r['slot'])
def result(r,i):return folder(r)/str(i)/'summary.json'
def tag(row):
    return {k:row.get(k) for k in ['terminal','initial','output','selection','selected','bag']}|dict(
        files={k:x['sha256'] for k,x in row['files'].items()})
def replay(e,r,history):
    h,sd=r['pocket'],r['seed']
    d=folder(r)/'replay';dst=d/'verified.json'
    if dst.exists():return
    ref=history[h,sd]
    import torch
    torch.manual_seed(sd)
    got=e.branch(h,sd,ref['initial_bag'],d/'historical',True)['results']['D2']
    check(json.loads(json.dumps(tag(got),default=lambda n:n.item()))==tag(ref) and got['edited']==ref['edited'],
          'archive replay '+str((r['slot'],got['terminal'],ref['terminal'])))
    fresh=e.generate(h,sd,r['bag'],d/'R1',True)[0]['D2']
    actual=read(result(r,0))['row']
    check(json.loads(json.dumps(tag(fresh),default=lambda n:n.item()))==tag(actual),'R1 baseline drift')
    write(dst,dict(slot=r['slot'],seed=sd,archive_slot=ref['slot'],historical_input_equal=r['bag']==ref['initial_bag'],
          archive_byte_parity=True,archive_terminal=got['terminal'],R1_byte_parity=True,R1_terminal=fresh['terminal']))
def run_arm(sm,e,r,i):
    import torch,dual,guide
    if result(r,i).exists():return
    torch.manual_seed(r['seed'])
    d=result(r,i).parent
    begin=time.perf_counter()
    h,sd,bag=r['pocket'],r['seed'],r['bag']
    pk=e.src.pocket(h)
    shared=folder(r)/('mid' if i==3 else 'common')
    s=e.sample(h,bag,pk,shared);z=e.z
    prior=z.start(s.i,sd)
    if 'prior_sha' in r:check(z.hash_t(*prior)==r['prior_sha'],'R1 prior')
    tool=guide.mount(e,i) if i else e.control
    def simulate(name,root,*args,**kwargs):
        path=root/(name+'.json')
        dur=root/(name+'.time')
        start=time.perf_counter()
        with patch.object(e,'control',tool),patch.object(dual,'combine',tool):
            q,v=e.simulate(s,sd,name,root,prior,*args,**kwargs)
        if not dur.exists():write(dur,dict(seconds=time.perf_counter()-start))
        check(q['status']!='severe_motion_guard','motion guard')
        log=read(path)['steps']
        for x in log:
            w=x.get('extra_weight',0)
            should=i and ((name==sm.W and x['k']>=8) or (i==3 and x['k']>=6))
            check(bool(w)==bool(should) and x['dT_bound_A']<=.2 and x['dR_bound_rad']<=.12,'schedule/bound')
            check(x['reverse']==z.rng(s.i,sd,x['k'],'reverse') and x['native_frame']==z.rng(s.i,sd,x['k'],'native_frame'),'rng')
            check(x['refresh']==(x['k']%2==0),'refresh')
            if i in (2,3) and w:check('port_max' in x,'port absent')
        return q,v,log,read(dur)['seconds']
    raw,v,main,dt=simulate(sm.MAIN,shared)
    start=time.perf_counter()
    if i==3:
        check([x['post'] for x in main[:6]]==[x['post'] for x in read(folder(r)/'common'/(sm.MAIN+'.json'))['steps'][:6]],'early divergence')
    E=sm.contact(s,v).get('E90')
    normal=bool(raw.get('eligible') and sm.force6.trigger(raw,E))
    target=bool(raw.get('bad_direction') or raw.get('escaped'))
    expand=bool(i in (2,3) and target and raw.get('complete') and raw.get('connected'))
    need=normal or expand
    ref=u=None;steps=[];dw=0
    if need:ref,u,steps,dw=simulate(sm.W,d,(raw,v),a3=True)
    use,why=sm.force6.choose_prot(raw,ref,E,sm.contact(s,u).get('E90'))
    q,pose=(ref,u) if use else (raw,v)
    check(not raw['success'] or q['success'],'protect_raw_success')
    row=e.decorate(s,q,pose,pk,d/'picked')['D2']
    row.update(bag=bag,initial=raw.get('init'),terminal=q.get('terminal'),selection=why,selected=q['arm'])
    elapsed=time.perf_counter()-start+dt
    if i:
        orig=read(result(r,0))
        check(orig['row']['initial']==row['initial'],'paired prior')
    # Measure the intervention as-is and separately tabulate a deployable guard.
    fallback=bool(i and orig['row']['output']['success'] and not row['output']['success'])
    mx={k:max([x.get(k,0) for x in main+steps]+[0]) for k in
         ['dT_bound_A','dR_bound_rad','peak_atom','port_max','intra_max','pull_max']}
    sm.record(result(r,i),dict(row=row,arm=ARMS[i],main=raw,suffix=ref,normal=normal,target=target,expanded=need and not normal,
        disconnected_target=target and not raw.get('eligible'),fallback=fallback,time_s=elapsed,main_s=dt,W_s=dw,
        applied=sum(bool(x.get('extra_weight')) for x in main+steps),steps=len(main+steps),peak=mx))
    print('SLOT',r['panel'],r['slot'],i,round(elapsed,2),row['output']['failure'],flush=True)
def worker(stage,rank,n):
    sm,e=make(stage,rank)
    d1,d2=load_panels()
    hist={(v['pocket'],v['seed']):v for v in historical().values()}
    if stage=='pre':rows=d2[:10]
    else:
        check(read(B/'PREFLIGHT.json')['passed'],'preflight')
        rows=sum(([a,b] for a,b in zip(d1,d2)),[])
    for r in rows[rank::n]:
        for i in range(4 if stage=='pre' else 6):run_arm(sm,e,r,i)
        if r['panel']=='D1':replay(e,r,hist)
    fixed(WEIGHT,W_SHA)
def gate(stage):
    d1,d2=load_panels()
    rows=d2[:10] if stage=='pre' else d1+d2
    stats=[]
    for i in range(4 if stage=='pre' else 6):
        data=[read(result(r,i)) for r in rows]
        for o in data:
            for f in o['row']['files'].values():fixed(TMP/f['path'],f['sha256'])
            check(o['steps']>=17 and math.isfinite(o['time_s']),'incomplete or nonfinite')
        def hard(x):return int(x.get('hard_overlaps',0))
        z=dict(arm=ARMS[i],n=len(rows),time_s=sum(x['time_s'] for x in data)/len(rows),
            hard_slots=sum('hard_overlaps' in x['row']['output']['failure'] for x in data),
            main_hard=sum(hard(x['main']) for x in data),W_hard=sum(hard(x['suffix'] or {}) for x in data),
            steps=sum(x['steps'] for x in data),applied=sum(x['applied'] for x in data),
            max={k:max(x['peak'][k] for x in data) for k in data[0]['peak']})
        print(z)
        if stage=='pre' and i:
            base=stats[0]
            check(z['hard_slots']<=base['hard_slots']+2 and z['main_hard']<=base['main_hard']+3 and
                z['W_hard']<=base['W_hard']+3 and z['time_s']<3*base['time_s'] and z['applied']>0,'preflight explosion')
        stats.append(z)
    if stage=='full':
        par=[read(folder(r)/'replay/verified.json') for r in d1]
        check(all(x['R1_byte_parity'] and x['archive_byte_parity'] for x in par),'replay')
        write(B/'REPLAY.json',par)
    write(B/('PREFLIGHT.json' if stage=='pre' else 'GENERATION.json'),dict(passed=True,stats=stats,
        code=sha(R/'code/B.sha256'),audit=sha(B/'CODE_AND_TRAJ_AUDIT.json'),roster=sha(B/'ASSETS.json'),
        max_hard_slot_increment_pre=2,max_hard_pairs_increment_per_branch_pre=3,max_runtime_ratio_pre=3,
        results=digest([sha(result(r,i)) for i in range(len(stats)) for r in rows])))
def launch(stage):
    n=4 if stage=='pre' else 6
    def card(i):
        with acquire([2,7][i],stage) as env:
            ps=[subprocess.Popen([sys.executable,'-Bu',__file__,stage,str(j),str(n)],env=env) for j in range(i,n,2)]
            while any(p.poll() is None for p in ps):
                if any(p.returncode for p in ps):
                    for p in ps:
                        if p.poll() is None:p.terminate()
                    break
                time.sleep(1)
            check(all(p.wait()==0 for p in ps),'GPU shard failure')
    with ThreadPoolExecutor(2) as pool:list(pool.map(card,[0,1]))
    gate(stage)
if __name__=='__main__':
    check(len(read(B/'CODE_AND_TRAJ_AUDIT.json')['trajectories'])==10,'diagnostic')
    if len(sys.argv)>1:worker(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    else:
        for stage in ['pre','full']:launch(stage)
