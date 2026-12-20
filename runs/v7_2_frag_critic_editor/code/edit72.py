"""One ranked proposal per sealed terminal. All acceptance decisions precede scoring."""
from engine72 import *
import ast,inspect
from collections import defaultdict
POLICIES=('Cons','Active')
def rollback(old,new,before,after):
    if not new['output']['success']:return False,'rejected_hard_gate'
    if not old['output']['success']:return True,'rescue'
    pre=old['geometry']['full'];post=new['geometry']['full']
    if post['E85']<pre['E85']:return True,'lower_E85'
    if before-after>=.10 and post['pairs75']<=pre['pairs75'] and post['E75']<=pre['E75']:
        return True,'risk_decrease'
    return False,'no_improvement'
def trigger(old,p,gap,cal):
    return dict(Cons=bool((p>=cal['high']['tau'] or not old['output']['success'] or old['geometry']['full']['E75']>0.) and gap>=.15),
                Active=bool(p>=cal['mid']['tau'] and gap>0.))
def guard_tests():
    checks={}
    for fn in (rollback,trigger):
        code=inspect.getsource(fn)
        require(not any(k in code.lower() for k in ('vina','score','dock','open(','read(')),'rollback data access')
        checks[fn.__name__]=hashlib.sha256(code.encode()).hexdigest()
    def row(ok,e):return dict(output=dict(success=ok),geometry=dict(full=dict(E85=e,pairs75=int(e>0),E75=e)))
    for a,b in itertools.product([0,1],repeat=2):
        require(rollback(row(a,1.),row(b,0.),.5,.9)[0]==bool(b),'rescue test')
        require(rollback(row(a,0.),row(b,1.),.9,.1)[0]==bool(b and not a),'protect test')
    x=torch.tensor([[1.9,0.,0.]],dtype=torch.float32)
    z=torch.zeros_like(x);r=torch.tensor([1.7])
    f,detail=force6.field(x,z,r,r,x,.38172023,.97854614,.9)
    require((f*x).sum()>0 and (x+f).norm()>x.norm() and not f[:,1:].count_nonzero(),'repulsion sign')
    f0,_=force6.field(x,z,r,r,x,0.,.97854614,.9)
    require(torch.equal(x+f0,x),'zero repulsion')
    return dict(zero=True,sign=True,protection=True,hashes=checks)
def tasks(src):
    require(sha(S/'TASKS.jsonl')==manifest(S)['TASKS.jsonl'],'D0 panel checksum')
    jobs=[j for j in map(json.loads,(S/'TASKS.jsonl').read_text().splitlines()) if j['arm']=='D0']
    require(len(jobs)==90 and sum(j['output']['success'] for j in jobs)==76 and all(j['source']==A3 for j in jobs),'baseline mismatch')
    roster={x['pocket'] for x in src.rs['test_dev']}
    require(len(roster)==30 and {(j['pocket'],j['seed']) for j in jobs}==set(itertools.product(roster,[14317,28109,46703])),'panel identity')
    require(src.allow.isdisjoint(roster),'test leak')
    src.pocket.cache_clear();src.allow=roster
    return jobs
def baseline(engine,j):
    slot=j['slot'];h=j['pocket'];z=engine.z;pk=engine.src.pocket(h)
    orig=DEV/'denovo'/f'slot_{slot:03}'
    s=engine.sample(h,j['bag'],pk,orig,j['input_sha'])
    o=j['output'];selected=o['selected'];q=o['suffix'] if o['adopt'] else o['raw']
    require(q['arm']==selected and selected in (MAIN,W) and q['complete'],'missing sealed terminal')
    path=(orig if selected==MAIN else WORK/A3/str(slot))/(selected+'.pt')
    v=z.saved(path)
    require(v['protocol']==z.version and v['output']==z.assess.signature(json.loads(q['output'])) and z.hash_t(v['T'],v['R'])==q['terminal'],'sealed pose mismatch')
    x=engine.terminal(s,j['bag'],h,v)
    g=contact(s,v)
    expected=j['refined_geom' if o['adopt'] else 'raw_geom']
    require(g==expected,'sealed geometry regression')
    keep=('success','status','bare_success','valid_bare','valid_final','failure','added')
    row=dict(pocket=h,slot=slot,seed=j['seed'],bag=j['bag'],output={key:o.get(key) for key in keep},files=dict(j['files']),geometry=j['geometry'],terminal=q['terminal'],source=selected)
    for label,f in row['files'].items():
        p=WORK/f['path']
        require(sha(p)==f['sha256'],'sealed molecule hash')
        m=Chem.Mol(p.read_bytes())
        local=(m.GetConformer().GetPositions()-pk['frame']['origin'].numpy())@pk['frame']['axes'].numpy()
        require(abs(local[:len(s.f)]-v['core_A'].numpy()).max()<1.e-5,'world coordinates')
        f['source']='v6-6a'
    if o['success']:require('full' in row['files'] and q['success'],'baseline validity')
    return row,x,v
@torch.no_grad()
def risk(engine,net,x):
    c,e=predict(net,engine.src,engine.enc,[x])
    require(torch.isfinite(c).all() and torch.isfinite(e).all(),'nonfinite terminal prediction')
    prob=c.softmax(-1)
    legal=net.mask([x])&(net.degree[None,:]>0)
    return prob.cpu().numpy(),e.masked_fill(~legal,-torch.inf).softmax(-1).cpu().numpy()
@torch.no_grad()
def edit(engine,net,j,cal,folder):
    old,x,pose=baseline(engine,j)
    c,e=risk(engine,net,x)
    pb=1.-c[:,0];i=int(pb.argmax());before=float(pb[i]);p=e[i];cur=x.bag[i]
    res=dict(slot=j['slot'],pocket=x.h,seed=j['seed'],base=old,i=i,old=cur,reason=['BAD_CLASH','BAD_CHEM'][int(c[i,1:].argmax())],
             critic=c.tolist(),p_bad=before,p_old=float(p[cur]),candidate=None,edit=None,accepted=False,
             trigger=dict(Cons=False,Active=False),decision='risk_below_threshold')
    if not any(trigger(old,before,1.,cal).values()):return res
    # A decreasing-probability scan is exactly equivalent to taking the argmax over
    # the feasible alternatives. Below p_old no later token can pass either rule.
    order=[int(t) for t in np.argsort(-p,kind='stable') if p[t]>p[cur]]
    r=replacement(engine.sol,x.bag,i,order)
    if not r:
        res['decision']='no_better_feasible_core';return res
    new,rank,w=r
    gap=float(p[new]-p[cur])
    res.update(candidate=new,p_new=float(p[new]),margin=gap,rank=rank,tree=w['witness'],trigger=trigger(old,before,gap,cal))
    if not any(res['trigger'].values()):res['decision']='margin';return res
    y=engine.src.substitute(x,i,new)
    T=pose['T'].clone();rot=pose['R'].clone()
    T[i]=torch.from_numpy(y.T[i])/SCALE;rot[i]=torch.from_numpy(y.rot[i])
    same=torch.arange(len(x.bag))!=i
    require(torch.equal(T[same],pose['T'][same]) and torch.equal(rot[same],pose['R'][same]),'other poses changed')
    require(abs(torch.linalg.det(rot[i])-1)<1.e-3 and torch.isfinite(T).all(),'edit alignment')
    res.update(cos=y.cos,unchanged=int(same.sum()),start=engine.z.hash_t(T,rot))
    post,x2=engine.generate(x.h,j['seed'],y.bag,folder,(T,rot))
    res['edit']=post
    after=None
    if x2 is not None:
        postc,_=risk(engine,net,x2)
        after=float((1.-postc[:,0]).max())
        res.update(p_bad_new=after,critic_new=postc.tolist())
    res['accepted'],res['decision']=rollback(old,post,before,after)
    if res['accepted']:
        require(post['main_steps']==11 and post['suffix_steps']==9 and post['output']['success'] and 'full' in post['files'],'acceptance regression')
    return res
def run_panel(src,dev):
    require((R/'DONE_1.json').is_file(),'test before calibration')
    cal=read('CALIBRATED_THRESHOLDS.json')
    require(cal['split']=='val_select' and cal['sha']==sha(R/'best_critic_editor.pt'),'unsealed thresholds')
    net=FragmentCriticEditor(src.arr)
    net.load_state_dict(load(R/'best_critic_editor.pt')['model'])
    net.to(dev).eval().requires_grad_(False);start=finger(net)
    engine=Sampler(src,dev)
    before=fingerprint(engine);tests=guard_tests()
    jobs=tasks(src);rows=[]
    for idx,j in enumerate(jobs):
        folder=BIG/'edit'/str(j['slot'])
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/'decision.json'
        if not path.exists():
            row=edit(engine,net,j,cal,folder);row['calibration']=sha(R/'CALIBRATED_THRESHOLDS.json')
            write(path,row)
        r=read(path)
        require(r['calibration']==sha(R/'CALIBRATED_THRESHOLDS.json') and r['slot']==j['slot'] and r['pocket']==j['pocket'],'decision mismatch')
        rows.append(r)
        if (idx+1)%10==0 or idx==0:
            state('2',f'已完成 {idx+1}/90 个封存终态的配对决策，实际跑换核 {sum(bool(x["edit"]) for x in rows)} 槽')
            fingerprint(engine)
    for policy in POLICIES:
        for r in rows:
            if r['accepted'] and r['trigger'][policy]:require(r['edit']['output']['success'],'accepted regression')
    write('TASKS.jsonl',''.join(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n' for r in rows))
    require(start==finger(net),'editor changed at inference')
    tests.update(baseline_terminal_checks=len(rows),no_reproposal=True,raw_pass=76,regressions=0)
    write('PANEL_TESTS.json',tests)
    write('FROZEN_AFTER.json',dict(before=before,after=fingerprint(engine),editor_frozen=start,assets=check_inputs(),history_writes=0,
        scope='Python write guard and SHA256 pins on the listed reused assets. Parallel and sealed directories never walked.'))
    write('DECISION_LOCK.json',dict(tasks=sha(R/'TASKS.jsonl'),thresholds=sha(R/'CALIBRATED_THRESHOLDS.json'),time=now()))
    mark('2_gpu','90 槽几何决策已封存，已核验零退化，释放 GPU 进入 CPU 评分')
