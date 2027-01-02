"""Use native probe.simulate including its last-only pass for Direct."""
from inputs_s0 import *
setup()
from routing import Engine,Dev,sm,mech,route,verify_trace,seed_everything,torch,fp32,model,precision
from card import owner
from unittest.mock import patch
import inspect, time, networkx as nx

def truncated(e,s,r,d,prior,start):
    import dual
    z=e.z
    if start==6:
        return e.simulate(s,r.seed,MAIN,d,prior,rewind=True)
    check(start in (8,17),'MAIN start')
    # init_task uses unmodified z.spec for its native (unlocked) MAIN init.
    # basepath.activate sees the truncated schedule. For step 8, preserve
    # the source-pose assertions and scope the W-only endpoint check to W.
    old=z.basepath.spec
    def spec(a):
        sch=old(a)
        check(a==MAIN and sch['start']==0,'MAIN schedule')
        return dict(sch,start=start,refresh=[k for k in sch['refresh'] if k>=start])
    init=z.init_task
    def begin(*args):
        t=init(*args)
        t.start=start
        t.model='U1'
        t.gain=0.
        if start==8:
            t.source=dict(T=prior[0],R=prior[1],core_A=z.validate(s,*prior)[0],output={})
        return t
    src=inspect.getsource(z.finish)
    check(src.count('if t.start==8:')==1,'probe finish')
    ns=dict(vars(z))
    exec(compile(src.replace('if t.start==8:','if t.start==8 and t.arm in fixed:'),'S0/finish','exec'),ns)
    e.control.policy=lambda k:(0.,.9)
    with (patch.object(z,'prior',lambda *args:tuple(x.clone() for x in prior)),
          patch.object(z,'init_task',begin),patch.object(z,'finish',ns['finish']),
          patch.object(z.basepath,'spec',spec),patch.object(z,'predict',e.predict),
          patch.object(e.net.denoiser,'_compute_forces',e.forces)):
        result,=z.simulate([(s.i,r.seed)],MAIN,False)
    q=result['row']
    check(q['complete'] and q['init']==z.hash_t(*prior) and q['steps']==17-start,'MAIN grid')
    p=d/(MAIN+'.pt')
    z.loc(MAIN,s.i,r.seed).with_suffix('.pt').replace(p)
    z.dump(d/(MAIN+'.json'),result)
    return q,z.saved(p)

def base(e,r,d):
    v,_,_=pose(e.z,r)
    fixed(locate(r)[0],hashes[r.key][1])
    e.select(e.net,2,vars(r))
    seed_everything(r.seed)
    s=e.sample(r.pocket,r.bag,e.src.pocket(r.pocket),d)
    return v,e.terminal(s,r.pocket,r.bag,v)
def feasible(e,r,x,i):
    g=nx.Graph()
    g.add_nodes_from(range(len(r.bag)))
    g.add_edges_from((a,b) for a,_,b,*_ in x.edges)
    g.remove_node(i)
    return len(g)>=2 and nx.is_connected(g) and e.sol.check(r.bag[:i]+r.bag[i+1:],25000,verify_layout=True)['status']=='feasible'

def run(e,r,i,start,d):
    d.mkdir(parents=True,exist_ok=True)
    v0,x=base(e,r,d/'origin')
    check(feasible(e,r,x,i),'not deletable')
    keep=[j for j in range(len(r.bag)) if j!=i]
    bag=[r.bag[j] for j in keep]
    prior=tuple(v0[k][keep].clone() for k in ('T','R'))
    pk=e.src.pocket(r.pocket)
    s=e.sample(r.pocket,bag,pk,d)
    mech.radii(s)
    z=e.z
    import dual
    raw,v=truncated(e,s,r,d,prior,start)
    check(z.hash_t(v['T'],v['R'])==raw['terminal'] and torch.equal(z.validate(s,v['T'],v['R'])[0],v['core_A']),'MAIN')
    if start==17:
        check(raw['terminal']==z.hash_t(*prior) and raw['heads']==1,'direct')
        main=dict(steps=0)
    else:
        main=verify_trace(e,vars(r),s,d,MAIN,z.hash_t(*prior),start,False)
    a=mech.risk(e,s,v)
    kind=route(raw,a,start!=17,True,sm.contact(s,v)['E90'])
    ref=u=b=None
    if kind in ('native','split'):
        control=mech.mount(e) if kind=='split' else e.control
        with patch.object(e,'control',control),patch.object(dual,'combine',control):
            ref,u=e.simulate(s,r.seed,W,d,prior,(raw,v),a3=True)
        verify_trace(e,vars(r),s,d,W,raw['terminal'],8,kind=='split')
        b=mech.risk(e,s,u)
    use,why=mech.choose_prot_intra(raw,ref,a,b)
    q,w,risk=(ref,u,b) if use else (raw,v,a)
    check(not raw['success'] or q['success'],'raw rollback')
    (row,),probs=mech.decorate(e,s,q,w,pk,d/'picked',False)
    orig=sorted((keep.index(j),a,keep.index(k),b) for j,a,k,b,*_ in x.edges if i not in (j,k))
    now=sorted(t[:4] for t in sm.to_edges(s,v['output']))
    traces={}
    for name in ([MAIN,W] if ref else [MAIN]):
        state=read(d/(name+'.json'))
        traces[name]=dict(refresh=sorted(map(int,state['decisions'])),decisions=state['decisions'],
            poses=[t['post'] for t in state['steps']],terminal=state['row']['terminal'])
    if start!=17 and not ref:check(not row['output']['success'],'ineligible W')
    fp32()
    rec=dict(key=r.key,frag=i,bag=bag,start=start,kept_edges=orig,main_edges=now,edges_equal=orig==now,
             initial=raw['init'],terminal=q['terminal'],route=kind,main_steps=main['steps'],W_steps=9 if ref else 0,
             selected=q['arm'],selection=why,output=row['output'],risk=risk,files=row['files'],traces=traces,
             logits=hashlib.sha256(probs.tobytes()).hexdigest() if probs is not None else None)
    sm.record(d/'done.json',rec)
    return read(d/'done.json')
def stable(x):
    return dict(x,files={k:v['sha256'] for k,v in x['files'].items()})
def smoke(e,g,rs,u,info):
    r=rs['D1_0']
    d=TMP/'smoke'/str(time.time_ns())
    _,x=base(e,r,d/'orig')
    i=next(i for i in range(len(r.bag)) if feasible(e,r,x,i))
    j=g['start_gentle']
    pair=[stable(run(e,r,i,j,d/str(k))) for k in (0,1)]
    a=pair[0]
    check(pair[0]==pair[1] and a['traces'][MAIN]['refresh']==g['refresh'] and e.net.backbone.zero_calls>0,'bitwise')
    g.update(passed=True,physical=int(os.environ['M33C_CARD']),uuid=u,model=info,anchor_calls=e.net.backbone.zero_calls,
             replay=dict(slot=r.key,deleted=i,bitwise=True,sha256=digest(a),trajectory=a['traces']))
    write('GATE0.json',g)
    status('GATE0_PASS',uuid=u,replay=True)
def state(net):
    return digest({k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in net.named_parameters()})
def worker(stage):
    global hashes
    rank,count=map(int,sys.argv[2:])
    owner()
    g=read(TMP/'input.json')
    hashes=read(TMP/'hashes.json')
    rs={r.key:r for r in data()}
    torch.set_num_threads(1)
    seed_everything(642011)
    dev=torch.device('cuda:0')
    u='GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    check(torch.cuda.device_count()==1 and u==os.environ['CUDA_VISIBLE_DEVICES'] and torch.arange(5.,device=dev).square().sum()==30,'GPU')
    torch.cuda.set_per_process_memory_fraction(.20/count,0)
    status('SELFTEST',uuid=u)
    net,info=model(1,dev)
    precision(False)
    before=state(net)
    def verify_anchor(module,args):
        fp32()
        check(not args[0].is_anchor.count_nonzero() and not module.training,'zero anchor')
    net.backbone.register_forward_pre_hook(verify_anchor)
    e=Engine(Dev({r.pocket for r in rs.values()}),net,.79)
    precision(False)
    if stage=='diag':
        smoke(e,g,rs,u,info)
        for n,r in enumerate(rs.values()):
            owner()
            p=TMP/'risks'/(r.key+'.json')
            if not p.exists():
                _,x=base(e,r,TMP/'orig')
                a=e.risk(x)[0].tolist()
                check(len(a)==len(r.bag),'editor risk')
                write(p,dict(terminal=r.a['terminal'],risk=a))
            if n%30==0:status('EDITOR',slot=n)
    else:
        check(read('GATE0.json')['passed'],'Gate-0')
        if stage in ('fill5','fill6'):
            jobs=read(TMP/'rule.json')[::-1][int(stage[-1])-5::2][rank::count]
        else:
            jobs=read(TMP/(stage+'.json'))[rank::count]
        for n,(key,i,start) in enumerate(jobs):
            owner()
            root=TMP/'jobs'/key/str(i)/str(start)
            if stage.startswith('fill'):
                # Publish only into an unstarted arm by a single directory rename.
                if root.exists():
                    if (root/'done.json').exists():continue
                    break
                tmp=TMP/'backfill'/key/str(i)/str(start)
                rec=run(e,rs[key],i,start,tmp)
                if root.exists():break
                root.parent.mkdir(parents=True,exist_ok=True)
                for f in rec['files'].values():
                    f['path']=str(root.relative_to(TMP)/(TMP/f['path']).relative_to(tmp))
                rec['device']=u
                write(tmp/'done.json',rec)
                if root.exists():break
                try:tmp.rename(root)
                except OSError:
                    if root.exists():break
                    raise
            if not (root/'done.json').exists():
                run(e,rs[key],i,start,root)
            rec=read(root/'done.json')
            check((rec['key'],rec['frag'],rec['start'])==(key,i,start),'resume id')
            for f in rec['files'].values():fixed(TMP/f['path'],f['sha256'])
            if n%5==0:status('PROGRESS',index=n,total=len(jobs))
    check(state(net)==before,'parameter changes')
    owner()
    write(TMP/f'{stage}_{rank}_done.json',dict(model_sha=before,uuid=u,anchor_calls=net.backbone.zero_calls))
if __name__=='__main__':worker(sys.argv[1])
