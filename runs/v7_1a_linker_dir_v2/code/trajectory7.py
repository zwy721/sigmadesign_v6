"""On-policy main-only rollouts. Pose k is the state entering update k."""
from train7 import *
from unittest.mock import patch

@torch.no_grad()
def collect_one(data,split,i,net):
    z=be.z
    x=data.example('c',split,i)
    h=x.r['pocket_sha256']
    protein=data.pocket(h)
    stable=seed('v7-1a',split,i)
    sd=seed('rollout',split,i)%2**31
    folder=BIG/'rollouts'/split/str(i)
    bundle=folder/'inputs'/f'{stable}.pt'
    save_pt(bundle,dict(keys=tuple(x.r['keys']),graph=protein['graph'],element=protein['element']))
    z.c.archive=folder
    z.c.sample.cache_clear()
    z.rows.clear()
    z.rows[stable]=dict(id=stable,complex=stable,parent=-1,mono=0,panel=split,stratum=z.strata(x.r['n']),input_sha=sha(bundle))
    s=z.sample(stable)
    require(2<=s.n<=10 and torch.equal(x.l.pairs,s.l.pairs) and torch.equal(s.pk.xyz,protein['graph']['pos']),'DAgger sample')
    orig=z.instrument
    states=[]
    def capture(t,k):
        if k in KS:
            z.validate(s,t.T,t.R)
            costs=[c.float() for c in x.costs]
            require(all(torch.isfinite(c).all().item() for c in costs),'nonfinite label')
            states.append(dict(split=split,id=i,pocket=h,parent=x.r['parent'],k=k,t=z.c.ts[k].clone(),
                R=t.R.clone(),T_A=z.SCALE*t.T.clone(),refs=x.refs,costs=costs))
    def observe(tasks,k,debug):
        t,=tasks
        capture(t,k)
        return orig(tasks,k,debug)
    be.extra.policy=lambda k:(0.,.90)
    def rejected(diag):
        return dict(id=i,seed=sd,split=split,parent=x.r['parent'],pocket=h,states=states,failures=[],
                    success=False,terminal=None,rejection=diag,source=read('STAGE1_DONE.json')['best_sha'])
    if (OUT/'STOP.json').exists():
        # Recover the already rejected sample directly from its recorded snapshot.
        import ast
        from types import SimpleNamespace
        failure=R/'incident_s2_01'
        audit=read(failure/'numeric_check.json')
        require(split=='train' and i==audit['id'] and audit['finite'] and read(OUT/'STOP.json')==read(failure/'engine_stop.json'),'unrecognized prior stop')
        error=FloatingPointError(ast.literal_eval(audit['guard']))
        diag,task=be.rejected_motion(error,stable,sd,be.MAIN)
        require(diag['sha256']==audit['sha256'] and task['k']==6,'recovered snapshot digest')
        z.activate(be.MAIN)
        capture(SimpleNamespace(**task),task['k'])
        return rejected(diag)
    try:
        with patch.object(z.basepath.move,'heads',be.heads(z,be.engine.edge,net)),patch.object(z,'instrument',observe):
            result,=z.simulate([(stable,sd)],be.MAIN,False)
    except FloatingPointError as exc:
        diag,_=be.rejected_motion(exc,stable,sd,be.MAIN)
        return rejected(diag)
    q=result['row']
    require(q['complete'] and q['steps']==17 and [st['k'] for st in states]==list(KS),'incomplete DAgger trajectory')
    tags=[k for k in ('bad_direction','n_targets_bad','short','hard_overlaps') if q.get(k)]
    if not q['connected']:tags.append('disconnected')
    return dict(id=i,seed=sd,split=split,parent=x.r['parent'],pocket=h,states=states,failures=tags,
                success=bool(q['success']),terminal=q['terminal'],source=read('STAGE1_DONE.json')['best_sha'])

def collect(data):
    require(done(1) and sha(S1)==read('STAGE1_DONE.json')['best_sha'],'stage1 check')
    cache=BIG/'dagger_states.pt'
    if (R/'STAGE2_DAGGER_AUDIT.json').exists():
        require(read('STAGE2_DAGGER_AUDIT.json')['sha256']==sha(cache),'DAgger cache integrity')
        saved=load_pt(cache)
        return saved['train'],saved['proxy']
    be.engine.enc.native.diffuser._so3_diffuser.set_device(be.engine.dev)
    net=head(S1)
    sets={};rejections=[]
    forbidden=set(data.ids['static']+data.ids['proxy'])
    reserve=sorted([i for i,x in data.parts['val_select'].items() if i not in forbidden and 2<=x[3]<=10],
                   key=lambda i:seed('fixed_proxy_reserve',SEED,i))
    write('PROXY_POLICY.json',dict(rule='Only if a validation trajectory is rejected by the frozen motion guard, take the next preordered val_select ID. No training replacements.',reserve=reserve))
    for split,key in [('train','dagger'),('val','proxy')]:
        items=[]
        for j,i in enumerate(data.ids[key]+(reserve if split=='val' else []),1):
            file=BIG/'rollouts'/split/str(i)/'trajectory.pt'
            if not file.exists():save_pt(file,collect_one(data,split,i,net))
            item=load_pt(file)
            require(item['id']==i and item['split']==split and item['source']==read('STAGE1_DONE.json')['best_sha'],'trajectory mismatch')
            if 'rejection' in item:
                rejections.append(dict(id=i,split=split,saved_k=[s['k'] for s in item['states']],**item['rejection']))
                if split=='val':continue
            items.append(item)
            if j%20==0 or j==len(data.ids[key]):
                state(2,f'{split} 真实轨迹 {j}/{len(data.ids[key])}')
            if len(items)==len(data.ids[key]):break
        sets[split]=items
    hard=[v for v in sets['train'] if v['failures']]
    ok=[v for v in sets['train'] if v['success'] and not v['failures']]
    require(len({v['parent'] for v in sets['train']})==1000 and len(sets['val'])==128,'cohort')
    require(hard and ok,'empty DAgger stratum')
    rng=random.Random(SEED+2)
    picked=rng.sample(ok,min(len(hard),len(ok)))
    if len(picked)<len(hard):picked+=rng.choices(ok,k=len(hard)-len(picked))
    flatten=lambda rows:[s for v in rows for s in v['states']]
    train=flatten(hard+picked)
    proxy=flatten(sets['val'])
    require(len(train)==8*len(hard) and len(proxy)==512,'state count')
    require({s['pocket'] for s in train}.isdisjoint(s['pocket'] for s in proxy),'proxy leakage')
    require(all(torch.isfinite(t).all().item() for s in train+proxy for t in (s['R'],s['T_A'],s['t'],*s['costs'])),'state finite')
    save_pt(cache,dict(train=train,proxy=proxy,rejected=[v for v in sets['train'] if 'rejection' in v]))
    write('STAGE2_DAGGER_AUDIT.json',dict(source=sha(S1),sha256=sha(cache),unique_parents=1000,train_rollouts=1000,
        proxy_rollouts=128,ks=KS,position='T_A = SCALE * T before update k; R unchanged',train_states=len(train),
        proxy_states=len(proxy),finite=True,label='Retain clean_cost on GT reference edge slots. Recompute cosines and length residuals at the observed pose.',
        hard=len(hard),successes=len(ok),sampled_successes=len(picked),success_replacement=max(0,len(hard)-len(ok)),
        other=len(sets['train'])-len(hard)-len(ok),counts=collections.Counter(k for v in hard for k in v['failures']),
        rejections=rejections,proxy_ids=[v['id'] for v in sets['val']],
        hard_ids=[v['id'] for v in hard],success_ids=[v['id'] for v in picked]))
    be.fingerprint('2-rollout')
    return train,proxy

def paired():
    require(done(2) and sha(S2)==read('STAGE2_DONE.json')['best_sha'] and sha(S1)==read('STAGE1_DONE.json')['best_sha'],'final heads')
    be.engine.enc.native.diffuser._so3_diffuser.set_device(be.engine.dev)
    models=dict(zip(ARMS,[be.engine.direction,head(S1),head(S2)]))
    rows=[]
    for idx,j in enumerate(be.panel()):
        # Rotate order to balance cold-cache and slot order effects.
        group=[]
        order=ARMS[idx%3:]+ARMS[:idx%3]
        for arm in order:
            path=BIG/'paired'/arm/str(j['slot'])/'record.json'
            if not path.exists():
                r=be.run_slot(j,arm,models[arm],BIG/'paired')
                write(path,r)
            r=read(path)
            require(r['input_sha']==j['output']['input_sha'] and r['prior_sha']==j['output']['prior_sha'] and r['arm']==arm,'paired IDs')
            for f in r['files'].values():require(sha(BIG/f['path'])==f['sha256'],'molecule archive')
            group.append(r)
        rows.extend(sorted(group,key=lambda r:ARMS.index(r['arm'])))
        jsonlines(R/'TASKS.jsonl',rows)
        if idx%3==2:state(3,f'三组均已完成 {idx+1}/90 槽')
    require(len(rows)==270 and len({r['pocket'] for r in rows})==30,'panel coverage')
    be.fingerprint('3-GPU')
    write('PAIRED_GPU_DONE.json',dict(rows=len(rows),sha=sha(R/'TASKS.jsonl')))
    state(3,'三组配对回放完成，释放 GPU 进入 CPU 评分')
