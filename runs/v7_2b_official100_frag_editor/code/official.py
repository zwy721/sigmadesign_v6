"""Bind official terminal archives to unchanged edit72.edit. No training store."""
from guard72 import *
import edit72 as ed
from edit72 import Source,torch,np,force6,Chem
class Official(Source):
    def __init__(self):
        ed.vocab4.R=A
        self.sol=ed.witness_b.Solver()
        self.keys=self.sol.keys
        self.arr=dict(np.load(A/'core_static.npz'))
        self.deg=self.arr['degree']
        with gzip.open(A/'vocabulary.csv.gz','rt') as f:
            require([(int(r['id']),r['key'],int(r['max_deg'])) for r in csv.DictReader(f)]==list(zip(range(2183),self.keys,self.deg)),'vocabulary')
        self.body=[self.sol.bank.body(k) for k in self.keys]
        self.q=[b['q'].numpy() for b in self.body]
        self.atoms=[np.array(a,dtype=int) for a in self.sol.atoms]
        self.vec=[b['tip'].numpy()-q[a] for b,q,a in zip(self.body,self.q,self.atoms)]
        self.r=[ed.rad(b['x'][:,0].tolist()) for b in self.body]
        self.neg={'rg':np.array([np.sqrt(((q-q.mean(0))**2).sum(1).mean()) for q in self.q])}
        self.pk=torch.load(EXT/'proteins.pt',map_location='cpu',weights_only=True)
        require(len(self.pk)==100 and all(set(v)=={'graph','element','frame'} for v in self.pk.values()),'pocket bank')
    def pocket(self,h):return self.pk[h]

def roster(src,cfg):
    audit=read(FIVE/'OFFICIAL100_POCKETS_AUDIT.json')
    require(audit['sources']=={'frozen_read_pocket':24,'official.sqlite':76} and audit['n']==audit['unique']==100,'pocket provenance')
    ids={v['id']:v for v in audit['records']}
    require(set(src.pk)=={v['pocket'] for v in ids.values()},'pocket identity')
    with (O/'TASKS.jsonl').open() as f:jobs=[j for j in map(json.loads,f) if j['arm']==BASE]
    require(len(jobs)==1000 and sum(j['output']['success'] for j in jobs)==835,'baseline count')
    for i,j in enumerate(jobs):
        require(j['slot']==i and j['id']==i//10 and ids[j['id']]['pocket']==j['pocket'] and j['seed']==cfg['seeds'][i%10],'slot pairing')
        require(j['accepted'] and 2<=len(j['bag'])<=10 and j['output']['raw']['init']==j['prior_sha'],'proposal')
        j['origin']=ids[j['id']]['source']
    return jobs
def baseline(engine,j,verify=False):
    slot=j['slot'];h=j['pocket'];z=engine.z;pk=engine.src.pocket(h)
    orig=ORIG/f'slot_{slot:03}'
    s=engine.sample(h,j['bag'],pk,orig,j['input_sha'])
    o=j['output'];selected=o['selected'];q=o['suffix'] if o['adopt'] else o['raw']
    require(q['arm']==selected and selected in (ed.MAIN,ed.W) and q['complete'],'incomplete sealed terminal')
    path=(orig if selected==ed.MAIN else ARCH/BASE/str(slot))/(selected+'.pt')
    v=z.saved(path)
    require(v['protocol']==z.version and v['output']==z.assess.signature(json.loads(q['output'])) and z.hash_t(v['T'],v['R'])==q['terminal'],'pose or graph mismatch')
    x=engine.terminal(s,j['bag'],h,v)
    expected=j['refined_geom' if o['adopt'] else 'raw_geom']
    require(ed.contact(s,v)==expected,'E75/E85/E90 regression')
    keep='success status bare_success valid_bare valid_final failure added strict connected physical'.split()
    row=dict(pocket=h,slot=slot,seed=j['seed'],bag=j['bag'],output={key:o[key] for key in keep},files=j['files'],geometry=j['geometry'],terminal=q['terminal'],source=selected)
    if verify:
        require(set(j['files'])==set(j['geometry']),'geometry coverage')
        frame=pk['frame']
        for label,f in row['files'].items():
            p=ARCH/f['path']
            require(sha(p)==f['sha256'],'sealed molecule hash')
            m=Chem.Mol(p.read_bytes())
            xyz=m.GetConformer().GetPositions()
            local=(xyz-frame['origin'].double().numpy())@np.linalg.inv(frame['axes'].double().numpy().T)
            err=float(abs(local[:len(s.f)]-v['core_A'].numpy()).max())
            require(err<1.e-5 and force6.elements(m)[:len(s.f)]==force6.elements(s.mol),'world coordinates')
            g=force6.soft(torch.tensor(local,dtype=torch.float32),s.pk.xyz,force6.radii(force6.elements(m)),s.rp)
            require(g==j['geometry'][label],f'world geometry {slot} {label} {g} {j["geometry"][label]}')
        if o['success']:require('full' in row['files'] and q['success'],'baseline validity')
        if 'disconnected' in o['failure']:
            m=z.assess.compose(s,v['output'],v['core_A']).GetMol()
            require(len(Chem.GetMolFrags(m))>1,'disconnected graph')
            from backend4 import conformer,to_world
            m=to_world(conformer(m,v['core_A'].numpy()),frame)
            (BIG/'broken'/f'{slot}.rdmol').write_bytes(m.ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble)))
    return row,x,v
def tests(engine,net,jobs,cfg):
    u=dict(passed=False,training_steps=0,assets=read('INPUT_LOCK.json'),guards=ed.guard_tests(),sources={},checked=0,files=0,se3=[],finite=[],steps=0)
    (BIG/'broken').mkdir(exist_ok=True)
    try:
        xs=[];origins=Counter();seen=[]
        for j in jobs:
            old,x,v=baseline(engine,j,True)
            origins[j['origin']]+=1
            u['checked']+=1;u['files']+=len(j['files'])
            seen.append(dict(slot=j['slot'],terminal=old['terminal'],source=old['source'],graph=digest(str(v['output'])),core=hashlib.sha256(v['core_A'].numpy().tobytes()).hexdigest()))
            if j['slot'] in cfg['tests']:xs.append(x)
            if u['checked']%100==0:state('0',f"逐位坐标、图签名和碰撞能量核验 {u['checked']}/1000")
        require(origins=={'frozen_read_pocket':240,'official.sqlite':760},'origins')
        write('TERMINALS.json',seen)
        u.update(sources=origins,coord_bitwise=True,graph_exact=True,energy_exact=True,terminals=sha(R/'TERMINALS.json'),base_pass=835)
        c,e=ed.predict(net,engine.src,engine.enc,xs)
        n=sum(len(x.bag) for x in xs)
        require(len(xs)==6 and c.shape==(n,3) and e.shape==(n,2183) and torch.isfinite(c).all() and torch.isfinite(e).all(),'terminal logits')
        u['finite']=cfg['tests'];u['shapes']=[list(c.shape),list(e.shape)]
        rng=np.random.default_rng(cfg['se3_seed'])
        for _ in range(3):
            a,b=ed.predict(net,engine.src,engine.enc,[ed.transformed(x,rng) for x in xs])
            dif=[float((c-a).abs().max()),float((e-b).abs().max())]
            require(np.isfinite(dif).all(),'NaN in SE3')
            u['se3'].append(dif)
            require(max(dif)<1.e-4,'SE(3) logits '+str(dif))
        u.update(passed=True,backend=ed.fingerprint(engine),editor=ed.finger(net))
    finally:write('UNIT_TESTS.json',u)
    mark('0','1000 个终态、回滚与符号测试、6 槽网络有限性和 SE(3) 通过',tests=sha(R/'UNIT_TESTS.json'))
def view(r,k):
    return r['edit'] if r['use'][k] else r['base']
def decisions(rows):
    result={}
    for k in POL:
        hits=[r for r in rows if r['use'][k]]
        fired=[r for r in rows if r['fire'][k]]
        rescued=[r for r in hits if not r['base']['output']['success']]
        passed=sum(view(r,k)['output']['success'] for r in rows)
        lost=sum(not view(r,k)['output']['success'] for r in rows if r['base']['output']['success'])
        require(lost==0 and passed==835+len(rescued),'zero regression '+k)
        result[k]=dict(trigger=len(fired),adopt=len(hits),rescued=len(rescued),protected=sum(r['base']['output']['success'] and not r['use'][k] for r in fired),passed=passed,lost=lost,reasons=Counter(r['why'][k] for r in rows))
    return result
@torch.no_grad()
def panel(cfg,dev):
    require(Path(ed.__file__)==C/'code/edit72.py','editor binding')
    src=Official()
    jobs=roster(src,cfg)
    net=ed.FragmentCriticEditor(src.arr)
    net.load_state_dict(ed.load(C/'best_critic_editor.pt')['model'])
    net.to(dev).eval().requires_grad_(False)
    engine=ed.Sampler(src,dev)
    before=ed.fingerprint(engine);start=ed.finger(net)
    if not (R/'DONE_0.json').exists():tests(engine,net,jobs,cfg)
    require(sha(R/'UNIT_TESTS.json')==read('DONE_0.json')['tests'] and read('UNIT_TESTS.json')['passed'] and start==read('UNIT_TESTS.json')['editor'],'gate')
    state('1','开始单次换核，共享候选，逐槽写入独立决策')
    ed.baseline=baseline
    rows=[]
    for j in jobs:
        folder=BIG/'edit'/str(j['slot'])
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/'decision.json'
        if not path.exists():
            torch.cuda.synchronize();t=time.perf_counter()
            r=ed.edit(engine,net,j,cfg['thresholds'],folder)
            torch.cuda.synchronize();dt=time.perf_counter()-t
            a=r['trigger']['Active'];b=r['trigger']['Cons'];success=bool(r['base']['output']['success'])
            fire={BASE:False,ACTIVE:a,CONS:b,RESCUE:a and not success}
            use={k:v and r['accepted'] for k,v in fire.items()}
            require(bool(r['edit'])==bool(a or b) and (not r['accepted'] or r['edit']['output']['success']),'rollback failure')
            why={BASE:'unchanged'}
            for k in POL[1:]:
                risk=ed.trigger(r['base'],r['p_bad'],1.,cfg['thresholds'])['Cons' if k==CONS else 'Active']
                why[k]=r['decision'] if fire[k] else 'pass_excluded' if k==RESCUE and success else 'risk_below_threshold' if not risk else 'no_better_feasible_core' if r['candidate'] is None else 'margin'
            r.update(id=j['id'],origin=j['origin'],seconds=dt,calibration=CAL,input_sha=j['input_sha'],prior_sha=j['prior_sha'],fire=fire,use=use,why=why)
            write(path,r)
        r=read(path)
        require(r['calibration']==CAL and all(r[k]==j[k] for k in ('id','slot','pocket','seed','input_sha','prior_sha')),'decision mismatch')
        rows.append(r)
        if len(rows)%25==0 or len(rows)==1:
            state('1',f"已封存 {len(rows)}/1000 槽，共享候选 {sum(bool(x['edit']) for x in rows)} 个")
            ed.fingerprint(engine);require(ed.finger(net)==start,'editor drift')
    stats=decisions(rows)
    write('TASKS.jsonl',''.join(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n' for r in rows))
    require(assets72()==read('INPUT_LOCK.json') and start==ed.finger(net) and before==ed.fingerprint(engine),'frozen change')
    write('FROZEN_AFTER.json',dict(before=before,after=ed.fingerprint(engine),editor_before=start,editor_after=ed.finger(net),assets=assets72(),training_steps=0,gradients=False))
    write('DECISION_LOCK.json',dict(time=now(),rows=len(rows),stats=stats,shared_trajectories=sum(bool(r['edit']) for r in rows),shared_reasons=Counter(r['decision'] for r in rows),
          seconds_per_slot=sum(r['seconds'] for r in rows)/1000,tasks=sha(R/'TASKS.jsonl'),config=sha(R/'CONFIG.json'),tests=sha(R/'UNIT_TESTS.json'),thresholds=CAL,primary=ACTIVE,
          code={n:sha(R/'code'/n) for n in ['env.sh','gpu.sh','guard72.py','launch.py','official.py']}))
    mark('1','1000 槽几何决策已锁定，三本账均零退化，释放 GPU 3',lock=sha(R/'DECISION_LOCK.json'))
