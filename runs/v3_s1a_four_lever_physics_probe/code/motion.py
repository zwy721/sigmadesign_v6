from geometry_s1a import *
fixed(S0/'code/delete.py','1971aaa62f5d23d61c9ca0aea46c35792ee73b0856acad85c0076b32c0e8a9db')
from delete import truncated
import networks,textwrap
from collections import defaultdict
D_ARMS=['D1','D2','D3']
audit={}
def control(module,args):
    fp32()
    g=args[0]
    if audit.get('in_force'):
        k=audit['step']
        expected=torch.isin(g.frag_idx_map,audit['ix'].to(g.x.device)) if k<audit['hold'] else torch.zeros_like(g.node_entity,dtype=torch.bool)
        mask=getattr(g,'is_anchor',None)
        if mask is None:mask=torch.zeros_like(g.node_entity,dtype=torch.long)
        check(torch.equal(mask,expected.long()) and not mask[g.node_entity>=4].any(),'native anchors')
        # m29 also tags fragment-owned boundary and virtual nodes. Physical
        # atoms occupy the first h.m ligand entries after the protein prefix.
        a=audit['offset']
        real=slice(a,a+len(audit['frags']))
        check(torch.equal(g.frag_idx_map[real].cpu(),audit['frags']),'real atom layout')
        count=int(mask[real].sum())
        check(count==(audit['atoms'] if k<audit['hold'] else 0) and not mask[:a].any(),'real core anchors')
        audit['observed'][k]=count
        audit['aux'][k]=int(mask.sum())-count
        g.is_anchor=mask
    else:g.is_anchor=torch.zeros_like(g.node_entity,dtype=torch.long)
    module.zero_calls+=1
def anchored(e,r,s,prior,d,hard):
    z=e.z
    ix=torch.arange(len(r.bag))
    T,R0=[t[ix].clone() for t in prior]
    hold=17 if hard else 6
    audit.update(ix=ix,hold=hold,atoms=sum(f['size'] for f in r.fragments),observed={},aux={},offset=len(s.pk.xyz),frags=s.f)
    drift=[]
    # Only extract the pinned native time-grid, mask and per-step pinning helpers.
    # Do not import develop.py: its main program loads a separate historical stack.
    path=M29/'code/develop.py'
    fixed(path,PINS[path])
    src=path.read_text()
    src=textwrap.dedent(src[src.index('    def spec(arm):'):src.index('    try:\n        with patch.object(z.basepath,')])
    check(src.count("k<6 and pack[0].arm==sm.MAIN")==1,'m29 helper mismatch')
    if hard:src=src.replace('k<6 and','k<17 and')
    original_force=e.forces
    def native(b,t):
        audit['in_force']=True
        try:return original_force(b,t)
        finally:audit['in_force']=False
    ns=dict(torch=torch,sm=sm,check=check,state={},oldspec=z.basepath.spec,native=native,
            instrument=z.instrument,T=T,R0=R0,ix=ix)
    exec(compile(src,'S1A/m29-anchor','exec'),ns)
    def step(pack,k,debug):
        audit['step']=k
        result=ns['fixed_step'](pack,k,debug)
        if k<hold:
            delta=[float((q[ix]-v).abs().max()) for q,v in zip(result[0],(T,R0),strict=True)]
            check(delta==[0.,0.],'core drift')
            drift.append(delta)
        return result
    def force(b,t):
        if not ns['state']['hold']:b.is_anchor=torch.zeros_like(b.node_entity,dtype=torch.long)
        return ns['force'](b,t)
    spec=z.basepath.spec if hard else ns['spec']
    try:
        with patch.object(z.basepath,'spec',spec),patch.object(z,'instrument',step),patch.object(e,'forces',force):
            raw,v=e.simulate(s,r.seed,MAIN,d,prior)
    finally:z.activate(MAIN)
    check(raw['complete'] and sorted(audit['observed'])==list(range(17)) and len(drift)==hold,'anchor coverage')
    return raw,v,dict(hold=hold,anchor_atom_counts=[audit['observed'][k] for k in range(17)],drift=drift,
          core_owned_aux=[audit['aux'][k] for k in range(17)],protein_anchors=0,new_fragment_anchors=0,times=spec(MAIN)['time'])
def plan(key):
    p=TMP/'plans'/(key+'.json')
    fixed(p,read(TMP/'plans.json')[key])
    return read(p)
def test(e,r,arm,j,d):
    import dual
    section=arm[0]
    doc=plan(r.key)
    a=doc[section]
    i=a['i']
    cand=a['candidates'][j]
    c=cand['core']
    s0,v0,x,pk,_=original(e,r,d)
    z=e.z
    bag=list(r.bag)
    rot=torch.tensor(cand['R'],dtype=torch.float32)
    t=torch.tensor(cand['T'],dtype=torch.float32)/sm.SCALE
    if section=='D':
        bag.append(c)
        prior=(torch.cat([v0['T'],t[None]]),torch.cat([v0['R'],rot[None]]))
    else:
        bag[i]=c
        prior=v0['T'].clone(),v0['R'].clone()
        prior[0][i]=t
        prior[1][i]=rot
    s=e.sample(r.pocket,bag,pk,d)
    mech.radii(s)
    coords=z.validate(s,*prior)[0]
    check(torch.allclose(coords[s.f==i],torch.from_numpy(e.src.q[c])@rot.T+t*sm.SCALE,atol=3e-6),'placed coordinates')
    placed=z.hash_t(*prior)
    anchor=None
    if arm in ('D1','D2'):
        start=0
        prior=z.start(s.i,r.seed)
        prior[0][:-1]=v0['T']
        prior[1][:-1]=v0['R']
        raw,v,anchor=anchored(e,r,s,prior,d,arm=='D1')
    else:
        start=17 if arm=='C1' else 8
        raw,v=truncated(e,s,r,d,prior,start)
    check(raw['init']==z.hash_t(*prior) and raw['terminal']==z.hash_t(v['T'],v['R']),'trace')
    if start!=17:verify_trace(e,vars(r),s,d,MAIN,raw['init'],start,False)
    else:check(raw['terminal']==raw['init'] and raw['heads']==1,'direct')
    ra=mech.risk(e,s,v)
    kind=route(raw,ra,start==8,True,sm.contact(s,v)['E90'])
    ref=w=rb=None
    if kind in ('native','split'):
        control_fn=mech.mount(e) if kind=='split' else e.control
        with patch.object(e,'control',control_fn),patch.object(dual,'combine',control_fn):
            ref,w=e.simulate(s,r.seed,W,d,prior,(raw,v),a3=True)
        verify_trace(e,vars(r),s,d,W,raw['terminal'],8,kind=='split')
        rb=mech.risk(e,s,w)
    use,why=mech.choose_prot_intra(raw,ref,ra,rb)
    q,v,risk=(ref,w,rb) if use else (raw,v,ra)
    check(not raw['success'] or q['success'],'success rollback')
    (row,),pr=mech.decorate(e,s,q,v,pk,d/'picked',False)
    occ,pol=final_contacts(s,pk,row['files'])
    success=row['output']['success']
    if section=='A':
        ok=success and (not int(r.success) or (risk['clash_pairs']<int(r.clash_pairs) and risk['E_total']<float(r.E_total)))
    else:
        ok=success and risk['clash_pairs']==0 and occ>=doc['old_occ']+2
    traces={}
    for name in ([MAIN,W] if ref else [MAIN]):
        state=read(d/(name+'.json'))
        traces[name]=dict(decisions=state['decisions'],poses=[t['post'] for t in state['steps']],terminal=state['row']['terminal'])
    rec=dict(key=r.key,arm=arm,rank=j,frag_idx=i,bag=bag,placed=placed,initial=raw['init'],terminal=q['terminal'],selected=q['arm'],
             selection=why,output=row['output'],files=row['files'],risk=risk,route=kind,steps=17-start,W_steps=9 if ref else 0,
             anchor=anchor,traces=traces,occ=occ,polar=pol,old_occ=doc['old_occ'],accept=int(ok),
             probabilities=hashlib.sha256(pr.tobytes()).hexdigest() if pr is not None else None)
    sm.record(d/'done.json',rec)
    return read(d/'done.json')
def smoke(e,pools,rs,rank):
    a=next(k for k in pools['A'] if k.startswith('C2_') and plan(k)['A']['candidates'])
    cd=next('C2_'+str(i) for i in pools['CD'] if all(plan('C2_'+str(i))[l]['candidates'] for l in 'CD'))
    outputs={}
    for arm in ['A1','C2',*D_ARMS]:
        r=rs[a if arm=='A1' else cd]
        d=TMP/'smoke'/str(rank)/arm/str(time.time_ns())
        item=test(e,r,arm,0,d)
        normalized=dict(item,files={k:v['sha256'] for k,v in item['files'].items()})
        outputs[arm]=dict(slot=r.key,digest=digest(normalized),anchor=item['anchor'],initial=item['initial'],terminal=item['terminal'],
                          main_steps=item['steps'],W_steps=item['W_steps'])
        status('SMOKE',arm=arm,rank=rank)
    complete(e,'smoke',rank,outputs=outputs)
if __name__=='__main__':
    stage=sys.argv[1]
    rank,n=map(int,sys.argv[2:])
    with patch.object(networks,'zero_anchor',control):e,pools,rs=gpu(stage,rank,n)
    if stage=='smoke':smoke(e,pools,rs,rank)
    else:
        check(read('GATE0.json')['passed'] and e.initial==read('GATE0.json')['model_parameter_sha256'],'gate')
        from queue_s1a import job
        steps=read(TMP/(stage[:-1]+'.json'))[int(stage[-1])-4::3][rank::n]
        for index,(key,arm,j) in enumerate(steps):
            owner()
            root=job(key,arm,j)
            if not (root/'done.json').exists():
                # Only committed per-arm records are resumed; incomplete attempts remain isolated.
                if root.exists():root.rename(root.with_name(f'{j}_partial_{time.time_ns()}'))
                test(e,rs[key],arm,j,root)
            rec=read(root/'done.json')
            check((rec['key'],rec['arm'],rec['rank'])==(key,arm,j),'resume')
            for f in rec['files'].values():fixed(TMP/f['path'],f['sha256'])
            if index%4==0:status('PROGRESS',part=stage,rank=rank,n=index+1,total=len(steps))
        complete(e,stage,rank,tasks=len(steps))
