"""Read-only diagnosis, hard physics gates, then the 5 paired arms."""
from common6 import *
import ast,inspect
from unittest.mock import patch
import numpy as np
import torch
from rdkit import Chem
from force6 import *
from functools import lru_cache

def config():
    d=read(SRC/'checks/calibration.json');p=read(SRC/'PROTOCOL.json')
    assert p['grids'][W]==p['grids'][SP] and p['sources'][W]==p['sources'][SP]==MAIN
    assert {W,SP}==set(p['repulsion']) and p['training']==False
    L,M=d['alpha']['L'],d['alpha']['M']
    assert [round(x,5) for x in [L,M,d['cap']]]==[.12724,.38172,.97855]
    return dict(version='v6-6a',training_steps=0,official_access=False,proposer='R1_CD_Reg',temperature=.85,top_p=.9,
        dev_only=True,slots=90,pockets=30,seeds=SEEDS,random_streams=old(E,'CONFIG.json')['random_streams'],
        panel=pathkey(E/'TASKS.jsonl'),condition='Proposer-Real',precision='FP32 deterministic',device=7,requested=3,device_reason='3 busy before CUDA initialization, identical idle A100 7 verified',
        grids=p['grids'],limits=p['caps'],W1_trajectory=W,W1_same_as=SP,
        alpha=d['alpha'],cap=d['cap'],atom_cap=2*d['cap'],bondi=BONDI,default_heavy=1.70,
        protein_set='all elemental heavy atoms including physical CA. Preserve masked subset for legacy checks',
        arms=dict(zip(ARMS,[[.85,0,0],[.85,0,L],[.85,0,M],[.90,0,M],[.85,L,M]])),arm_columns=['c','protein_main','protein_W1'],
        main_steps=list(range(5,17)),main_rule='explicit k=5..16 confirmed. t5=0.35215974',suffix_steps=list(range(8,17)),
        protect_passed=True,both_fail=['no protein clash','fewer summed clashes including hard overlaps','larger min_nonbond_A'],
        sign_cases='two distinct successful MAIN terminals with min<2.2 and largest margin to second contact. k8, M, c=.85',
        se3_seed=66003,zero_slots=[0,4,8,12,16,20],bootstrap=dict(seed=642011,repeats=2000,unit='pocket',paired=True),
        selection='pool full passes per arm. require successes >= Base and mean Min <= Base, minimize mean Score, ties by Min then arm order. Base eligible',
        deco_gates=dict(D0='>=1.50',D1='>=2.20',D2='>=0.75 Bondi sum'),vina=dict(version='1.2.5',meeko='0.7.1',seed=642014,box='span + 12, min 24',steps=200,dock_exhaustiveness=8,cpu=1),
        cases='3 largest Score improvements, paired complete molecules, distinct pockets, tie by slot')
def sample(j):
    d=j['output'];i=d['stable_id'];b=z.saved(inputfile(j))
    assert tuple(b['keys'])==tuple(sol.keys[k] for k in j['bag'])
    z.c.archive=srcdir(j);z.c.sample.cache_clear();z.rows.clear()
    z.rows[i]=dict(id=i,complex=i,parent=-1,mono=0,panel='dev',stratum=z.strata(len(j['bag'])),input_sha=d['input_sha'])
    s=z.sample(i);a=align(s,b)
    pk=getpk(j['pocket'])
    assert torch.equal(b['element'],pk['element']) and torch.equal(s.pk.xyz,pk['graph']['pos'])
    return s,a
@lru_cache(30)
def getpk(h):return pockets.get(h)
def pose_at(s,row,path):
    if not row or not row['complete']:return None
    v=z.saved(path/(row['arm']+'.pt'))
    assert row['terminal']==z.hash_t(v['T'],v['R']) and v['protocol']==z.version
    assert torch.equal(z.validate(s,v['T'],v['R'])[0],v['core_A'])
    assert v['output']==z.assess.signature(json.loads(row['output']))
    z.check(s,v['output'])
    return v
def previous(j,k):return Chem.Mol((DEV/j['files'][k]['path']).read_bytes())
def points(m):return m.GetConformer().GetPositions()
def frame(j):return getpk(j['pocket'])['frame']
def metrics(x,m,s):
    assert elements(m)[:len(s.rl)]==elements(s.mol)
    return soft(x,s.pk.xyz,radii(elements(m)),s.rp)
def diag(jobs):
    from scipy.stats import pearsonr,spearmanr
    scores={(v['slot'],v['kind']):v for v in old(E,'scoring/details.json') if v['method']=='Proposer-Real'}
    records=[];alignment=[];candidates=[]
    for j in jobs:
        s,a=sample(j);o=j['output'];slot=j['slot']
        main=pose_at(s,o['raw'],srcdir(j));ref=pose_at(s,o['suffix'],srcdir(j))
        assert o['adopt']==int(rescore.choose(o['raw'],o['suffix']))
        assert o['raw']['init']==o['prior_sha'] and o['raw']['steps']==17
        alignment.append(dict(slot=slot,**a))
        if o['raw']['success']:
            d=(main['core_A'][:,None]-s.pk.xyz[None]).norm(dim=-1)
            first,second=d.flatten().topk(2,largest=False).values.tolist()
            if first<2.2:candidates.append((second-first,slot))
        if not o['success']:continue
        pose=ref if o['adopt'] else main
        for k,c in [('bare','bare_contacts'),('full','final_contacts')]:
            m=previous(j,k);sc=scores[slot,k]
            assert sc['status']=='OK' and sc['pocket']==j['pocket']
            a=frame(j)
            x=((torch.tensor(points(m))-a['origin'].double())@a['axes'].double()).float()
            err=float((x[:len(s.f)]-pose['core_A']).abs().max())
            assert err<1.e-5,err
            g=metrics(x,m,s);assert abs(g['min_protein_A']-o[c]['min_protein'])<1.e-5
            records.append(dict(slot=slot,pocket=j['pocket'],seed=j['seed'],kind=k,return_error_A=err,**g,
                Score=sc['before'][0],Min=sc['after'][0],gap=sc['before'][0]-sc['after'][0]))
    summary={}
    for k in ['bare','full']:
        rows=[r for r in records if r['kind']==k];assert len(rows)==76
        data=lambda f:np.array([r[f] for r in rows])
        summary[k]={}
        for f in ('min_protein_A','pairs75','E75','pairs85','E85','pairs90','E90'):
            x=data(f)
            row=dict(mean=x.mean(),sum=x.sum(),n_positive=int((x>0).sum()),q=np.quantile(x,[0,.05,.25,.5,.75,.95,1.]).tolist())
            for t in ('Score','gap'):
                row[t]=dict(Pearson=float(pearsonr(x,data(t))[0]),Spearman=float(spearmanr(x,data(t))[0])) if np.ptp(x)>0 else None
            summary[k][f]=row
    chosen=[];seen=set()
    for gap,slot in sorted(candidates,key=lambda q:(-q[0],q[1])):
        if jobs[slot//4]['pocket'] in seen:continue
        chosen.append(slot);seen.add(jobs[slot//4]['pocket'])
        if len(chosen)==2:break
    assert len(chosen)==2
    write('STAGE0_DIAGNOSIS.json',dict(source=pathkey(E),n=76,slots=90,all_heavy=True,alignment=alignment,
        mapping='pk.xyz=graph.pos, x[:,0]=element. s.p is entity 4 & mask. entity 5 is the CA carbon. ligand layout Z=RDKit Z',
        quantiles=[0,.05,.25,.50,.75,.95,1],summary=summary,records=records,sign_slots=chosen))
    return chosen
def zero(j):
    orig=j['output'];b=z.saved(inputfile(j));folder=BIG/'zero'/str(j['slot'])
    out,m,f=engine.run(b['keys'],{k:b[k] for k in ['graph','element']},j['seed'],j['pocket'],folder)
    assert out['seeds']==orig['seeds'] and out['prior_sha']==orig['prior_sha']
    assert all(out[k]==orig[k] for k in ['trigger','selected','adopt','success','strict'])
    err={}
    for tag in [MAIN,orig['selected']]:
        oldp=z.saved(srcdir(j)/(tag+'.pt'));q=z.saved(folder/(tag+'.pt'))
        assert oldp['output']==q['output']
        err[tag]=float((oldp['core_A']-q['core_A']).abs().max())
    if m is not None:err['bare_world']=float(np.abs(points(to_world(m,frame(j)))-points(previous(j,'bare'))).max())
    assert max(err.values())<1.e-6,err
    return dict(slot=j['slot'],diff=err)
def linked(row,v):
    def read_main(arm,i,sd):
        assert arm==MAIN and i==row['id'] and sd==row['seed']
        return dict(row=row),v
    return patch.object(z,'linked',read_main)
def sign(j,gen):
    s,_=sample(j);r=j['output']['raw'];v=pose_at(s,r,srcdir(j))
    z.activate(W)
    with linked(r,v):t=z.init_task(s.i,j['seed'],W)
    t.fresh=True
    val,=z.predict([t],8);z.refresh(t,val,8,False);assert not t.error
    x=v['core_A'];p=s.pk.xyz
    nearest=(x[:,None]-p[None]).norm(dim=-1).flatten()
    idx=int(nearest.argmin());assert float(nearest[idx])<2.2
    rec=dict(slot=j['slot'],nearest_before=float(nearest.min()),pair=list(map(int,divmod(idx,len(p)))))
    for tag,alpha in [('control',0.),('protein',cfg['alpha']['M'])]:
        extra.policy=lambda k:(alpha,.85)
        (T,U),=z.instrument([t],8,{})
        t.pending=None
        nx=z.validate(s,T,U)[0]
        dist=(nx[:,None]-p[None]).norm(dim=-1).flatten()
        rec[tag]=dict(minimum=float(dist.min()),pair_distance=float(dist[idx]),**t.rep)
    centers=z.SCALE*v['T'][s.f]
    force=lambda x,p,cn:field(x,p,s.rl,s.rp,cn,cfg['alpha']['M'],cfg['cap'],.85)[0]
    base=force(x,p,centers);errors=[]
    for _ in range(3):
        Q=torch.linalg.qr(torch.randn(3,3,generator=gen))[0];Q[:,0]*=torch.linalg.det(Q).sign()
        trans=torch.randn(3,generator=gen)*3
        after=force(x@Q+trans,p@Q+trans,centers@Q+trans)
        errors.append(float((after-base@Q).abs().max()))
    rec['se3_errors']=errors
    return rec
def leak():
    functions=(trigger,choose_prot)
    allowed={'complete','eligible','success','pocket_clashes','nonbond_clashes','hard_overlaps','min_nonbond_A'}
    class Restricted(dict):
        def __getitem__(self,k):
            assert k in allowed
            return super().__getitem__(k)
    docs=[]
    for fn in functions:
        src=inspect.getsource(fn)
        calls=[n.func.id if isinstance(n.func,ast.Name) else '' for n in ast.walk(ast.parse(src)) if isinstance(n,ast.Call)]
        assert set(calls)<=set('bool sum key int float'.split())
        assert not any(k in src.lower() for k in ('vina','native','official','reference','score','open('))
        docs.append(dict(name=fn.__name__,sha256=hashlib.sha256(src.encode()).hexdigest(),calls=calls))
    raw=Restricted({k:0 for k in allowed});raw.update(eligible=1,complete=1)
    for a in (0,1):
        for b in (0,1):
            raw['success']=a;other=Restricted(raw);other['success']=b
            assert trigger(raw,1) and trigger(raw,0)==(not a)
            assert choose_prot(raw,other,1,0)[0]==bool(b)
            assert choose_prot(raw,other,1,2)[0]==bool(b and not a)
    return dict(access=sorted(allowed),geometry_only=True,functions=docs)
def tests(jobs,chosen):
    tests=dict(passed=False,zero=[],sign=[])
    try:
        tests['no_leak']=leak()
        for j in jobs[:6]:
            tests['zero'].append(zero(j));print('zero',tests['zero'][-1],flush=True)
        gen=torch.Generator().manual_seed(cfg['se3_seed'])
        with patch.object(z.basepath.move,'heads',engine.hybrid):
            for slot in chosen:
                rec=sign(jobs[slot//4],gen);tests['sign'].append(rec)
                yes,no=rec['protein'],rec['control']
                assert yes['prot_dummy_force']==0. and yes['prot_dummy']>0
                assert yes['minimum']>no['minimum'] and yes['pair_distance']>no['pair_distance'],rec
                assert max(rec['se3_errors'])<1.e-5,rec
        tests['passed']=True
    finally:write('UNIT_TESTS.json',tests)

def finish(self,z,s,pose,q,stream,out):
    # Unchanged validation and decoration tail of the locked development Engine.run.
    from backend4 import geom,stereo
    x=pose['core_A'];sel=pose['output']
    assert torch.equal(z.validate(s,pose['T'],pose['R'])[0],x)
    assert sel==z.assess.signature(json.loads(q['output']))
    z.check(s,sel)
    mol=z.assess.compose(s,sel,x).GetMol()
    xy=x.numpy()
    prot=s.pk.xyz.numpy()
    links=[s.atoms[e].tolist() for e in sel]
    out.update(links=links,frag=s.f.tolist(),bare_contacts=geom(mol,xy,prot,len(xy),links))
    if not q['connected'] or not q['valid']:return out,None,None
    if Chem.SanitizeMol(mol,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE:
        out['failure'].append('bare_sanitize');return out,None,None
    bare,out['bare_stereo']=stereo(mol,xy)
    out['valid_bare']=1
    try:
        deco,md,xd=self.decorate(s,sel,mol,xy,stream)
    except ValueError as ex:
        if str(ex) not in ('Degenerate attachment direction','coincident neighbor'):raise
        out.update(status='fail_decoration')
        out['failure'].append(str(ex));return out,bare,None
    contacts=geom(md,xd,prot,len(xy),links)
    assert contacts['new_protein']==contacts['new_intra']==contacts['added_angles_lt85']==0
    out.update(deco=deco,final_contacts=contacts,added=deco['attached'])
    if not deco['valid']:
        out.update(status='fail_decoration')
        out['failure'].append('invalid_decoration');return out,bare,None
    decorated,out['final_stereo']=stereo(md,xd)
    out['valid_final']=int(Chem.MolFromSmiles(Chem.MolToSmiles(decorated)) is not None and len(Chem.GetMolFrags(decorated))==1)
    if not out['valid_final']:out['failure'].append('invalid_final')
    if contacts['protein']:out['failure'].append('absolute_protein_clash')
    if contacts['intra']:out['failure'].append('absolute_intra_clash')
    ok=int(out['valid_final'] and q['success'] and not (contacts['protein'] or contacts['intra']))
    out.update(success=ok,strict=int(ok and out['added']>0),all_angles_sensitivity=int(ok and not contacts['angles_lt85']),
        status='success' if ok else ('fail_assembly' if not q['success'] else 'fail_final'))
    return out,bare,decorated if out['valid_final'] else None

def replay_phase(folder,j,name,alpha,c):
    extra.policy=lambda k:(alpha if name==W or 5<=k<=16 else 0.,c)
    i,sd=j['output']['stable_id'],j['seed']
    torch.cuda.synchronize();st=time.monotonic()
    try:
        sim,=z.simulate([(i,sd)],name,False)
    except FloatingPointError as ex:
        if not (len(ex.args)==1 and isinstance(ex.args[0],tuple) and ex.args[0][0]=='guard'):raise
        sim=dict(row=dict(arm=name,complete=0,success=0,eligible=0,status='severe_motion_guard',guard=list(ex.args[0])),steps=[])
    torch.cuda.synchronize();elapsed=time.monotonic()-st
    row=sim['row']
    if row['complete']:
        assert row['steps']==(17 if name==MAIN else 9)
        assert [v['k'] for v in sim['steps'] if 'prot_alpha' in v]==list(range(5 if name==MAIN else 8,17))
        assert all(a['alpha']==(0. if name==MAIN else cfg['alpha']['L']) for a in sim['steps'])
        z.loc(name,i,sd).with_suffix('.pt').replace(folder/(name+'.pt'))
    z.dump(folder/(name+'.json'),sim)
    return row,pose_at(z.sample(i),row,folder),elapsed,sim['steps']
def physical(s,v):
    if v is None:return {}
    sel=v['output'];x=v['core_A']
    ids=torch.tensor([int(s.off[e])+int(k) for e,k in sel.items()],dtype=torch.long)
    tips=z.c.pose(s,v['T'],v['R'],17).tips
    d,l,ca,cb=z.params(s,ids,x,tips)
    a,b=s.atoms[s.col[ids]].T
    cos=torch.cat([ca[s.rank[s.f[a]]>=2],cb[s.rank[s.f[b]]>=2]])
    return dict(errors=(d-l).abs().tolist(),cosine=cos.tolist())
def serialize(m,path,fr):
    path.write_bytes(to_world(m,fr).ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble)))
    return dict(path=str(path.relative_to(BIG)),sha256=sha(path))
def repstats(steps):
    fields=['prot_max','prot_dummy_force','dT_bound_A','dR_bound_rad']
    return dict(steps=len(steps),protein_steps=sum('prot_alpha' in q for q in steps),
        active=sum(q.get('prot_active',0) for q in steps),atom_cap=sum(q.get('prot_atom_cap',0) for q in steps),
        scaled=sum(q['factor']<1 for q in steps),**{k:max((s.get(k,0) for s in steps),default=0) for k in fields})
def run_arm(j,s,arm):
    start=time.perf_counter()
    h=j['pocket'];slot=j['slot'];o=j['output']
    path=BIG/arm/str(slot);path.mkdir(parents=True)
    c,ma,wa=cfg['arms'][arm];ek='E'+str(round(100*c))
    gr=lambda pose:soft(pose['core_A'],s.pk.xyz,s.rl,s.rp) if pose else {}
    steps=[];credit=0.
    if ma:
        raw,v,rt,tr=replay_phase(path,j,MAIN,ma,c)
        steps+=tr
    else:
        raw=o['raw'];v=pose_at(s,raw,srcdir(j));rt=o['raw_s'];credit+=rt
        steps+=read(srcdir(j)/(MAIN+'.json'))['steps']
    if raw['complete']:assert raw['init']==o['prior_sha']
    g0=gr(v);ref=u=None;wt=0.
    if arm=='Base':
        ref=o['suffix'];u=pose_at(s,ref,srcdir(j));need=o['trigger']
        wt=o['w1_s'];credit+=wt
        if ref:steps+=read(srcdir(j)/(SP+'.json'))['steps']
        assert bool(need)==bool(raw['eligible'] and not raw['success'])
    else:
        need=trigger(raw,g0.get(ek))
        if need:
            with linked(raw,v):ref,u,wt,tr=replay_phase(path,j,W,wa,c)
            steps+=tr
            if u:assert ref['init']==raw['terminal']
    g1=gr(u);oldrule=rescore.choose(raw,ref)
    if arm=='Base':adopt,why=oldrule,'original'
    else:adopt,why=choose_prot(raw,ref,g0.get(ek),g1.get(ek))
    q,pose=(ref,u) if adopt else (raw,v)
    assert not raw['success'] or q['success']
    out=dict(adopt=int(adopt),trigger=int(need),selected=q['arm'],raw=raw,suffix=ref,connected=int(q.get('connected',0)),
        physical=int(q.get('physical',0)),bare_success=int(q['success']),valid_bare=0,valid_final=0,success=0,strict=0,
        added=0,failure=[],status='fail_assembly',raw_s=rt,w1_s=wt)
    for tag in ('short','long','bad_direction','n_targets_bad','hard_overlaps','nonbond_clashes','pocket_clashes','escaped','excess'):
        if q.get(tag):out['failure'].append(tag)
    if not q['complete']:out['failure'].append(q['status'])
    if q['complete'] and not q['connected']:out['failure'].append('disconnected')
    if q['complete'] and not q['valid']:out['failure'].append('invalid_bare')
    def capture(p,obs,pocket,probs,gated):
        assert gated and np.array_equal(pocket,s.pk.xyz.numpy())
        torch.save(dict(p={k:p[k] for k in ('mol','keep','atom','active','port_occupied')},sample={k:obs[k] for k in ('xyz','tips')},
            probs=probs,prot_z=s.prot_z,pocket=pocket),path/'placement.pt')
        return original(p,obs,pocket,probs,gated)
    deco_start=time.perf_counter()
    bare=full=None
    if pose:
        with patch.object(engine,'place',capture):
            out,bare,full=finish(engine,z,s,pose,q,o['seeds']['deco'],out)
    torch.cuda.synchronize();deco_s=time.perf_counter()-deco_start
    elapsed=time.perf_counter()-start
    files={};gs={}
    for k,m in [('bare',bare),('full',full)]:
        if m is None:continue
        files[k]=serialize(m,path/(k+'.rdmol'),frame(j))
        gs[k]=metrics(torch.tensor(points(m),dtype=torch.float32),m,s)
        if arm=='Base':assert np.array_equal(points(to_world(m,frame(j))),points(previous(j,k)))
    if arm=='Base':
        assert all(out[k]==o[k] for k in ('adopt','success','strict','added','bare_success','valid_bare','valid_final'))
        assert set(files)==set(j['files'])
    return dict(arm=arm,slot=slot,pocket=h,seed=j['seed'],bag=j['bag'],prior_sha=o['prior_sha'],input_sha=o['input_sha'],streams=o['seeds'],
        output=out,files=files,geometry=gs,links=physical(s,pose),raw_geom=g0,refined_geom=g1,force=repstats(steps),
        choice=why,legacy_choice=int(oldrule),deco_s=deco_s,elapsed_s=elapsed,shared_s=credit,standalone_s=rt+wt+deco_s)
@torch.no_grad()
def run():
    global cfg,z,rescore,pockets,sol,extra,engine,original,to_world
    device()
    state('0','核验开发集快照、冻结资产与运行边界')
    pins=lock();write('INPUT_LOCK.json',pins);write('HISTORY_BEFORE.json',protected())
    cfg=config();write('CONFIG.json',cfg)
    jobs=get_tasks()
    runtime()
    import gpu4
    # Bind exactly one pre-verified idle A100 (the initial device became busy).
    src=inspect.getsource(gpu4.gpu).replace("=='3'","=='7'").replace("'3',","'7',").replace('GPU 3','GPU 7')
    src=src.replace("read(ARM/'DEVICE.json')['uuid']","read('DEVICE.json')['uuid']")
    ns=dict(vars(gpu4))
    exec(compile(src,'v6-6a/isolated-device','exec'),ns)
    assert hashlib.sha256(read('DEVICE.json')['uuid'].encode()).hexdigest()=='ea54ea9366da24b0e9df859dcdc817edc0aabb0d31414319512dd28bb0f90cc4'
    dev=ns['gpu']('v6-6a')
    print('GPU 7',read('DEVICE.json')['uuid'],read('DEVICE.json')['bus'],os.getpid(),flush=True)
    sol=solver()
    from backend4 import Engine,Pockets,to_world
    import probe as z,rescore,dual
    assert z.O==BIG/'engine' and z.version==sha(SRC/'PROTOCOL.json')
    z.activate(MAIN);z.c.layouts=z.c.m2=sol.layouts;z.c.refs=sol.bank.refs
    pockets=Pockets(final=True)
    state('0','逐槽核验几何、元素、历史轨迹与 76 对通过分子的软重叠')
    chosen=diag(jobs)
    engine=Engine(sol,z,rescore,dev)
    original=engine.place
    assert engine.identity==old(E,'FROZEN_AFTER.json')['before']
    dual.combine=extra=mount(dual)
    state('0','执行零回归、符号、等变与无泄漏四项门控',sign_slots=chosen)
    tests(jobs,chosen)
    assert read('UNIT_TESTS.json')['passed']
    state('1','四项门控通过，启动五组配对消融')
    with patch.object(z.basepath.move,'heads',engine.hybrid),(R/'STAGE1.jsonl').open('x') as f:
        for i,j in enumerate(jobs):
            s,_=sample(j)
            for arm in ARMS:
                row=run_arm(j,s,arm)
                emit(f,row)
            if (i+1)%5==0 or not i:state('1',f'已完成 {i+1}/90 个五臂配对槽')
    assert engine.fingers()==engine.identity and pins==lock()
    assert not (torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32 or torch.backends.cudnn.benchmark)
    write('FROZEN_AFTER.json',dict(before=engine.identity,after=engine.fingers(),steps_trained=0,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
    state('1','五组共 450 槽已落盘，冻结权重复核通过，结束 GPU 进程')
if __name__=='__main__':stop('0/1',run)
