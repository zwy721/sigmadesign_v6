"""A3 + D0 with a fresh main trajectory for every arm. No inherited timing."""
from base7 import *
import ast, copy, inspect
import numpy as np
import torch
from unittest.mock import patch
from rdkit import Chem
locked(OLD,'code/force6.py')
from force6 import align,field,mount,soft,trigger,choose_prot,elements,radii
from functools import lru_cache
import linker, reader
MAIN='M2_OPEN_BASE'
W='M2_OPEN_W1_UNCOND'

def solver():
    import witness4,vocab4,backend4,protein4
    def aread(n):
        return historical(A,str(Path(n).relative_to(A)) if Path(n).is_absolute() else n)
    for mod in (witness4,vocab4,protein4):
        mod.R=A
        mod.read=aread
    backend4.read=aread
    return witness4.Solver()

def srcdir(j):return DEV/'denovo'/f"slot_{j['slot']:03d}"
def inputfile(j):return srcdir(j)/'inputs'/f"{j['output']['stable_id']}.pt"

def panel():
    protocol=historical(E,'EVAL_PROTOCOL.json')
    require(protocol['recipe']=='R1_CD_Reg' and protocol['temperature']==.85,'proposal drift')
    jobs=[x for x in lines(locked(E,'TASKS.jsonl')) if x['method']=='Proposer-Real']
    refs=historical(A,'TEST_REFERENCES.json')
    require(len(jobs)==90 and len(refs)==30,'panel')
    for i,j in enumerate(jobs):
        require(j['slot']==i*4 and j['seed']==PANEL[i%3] and j['pocket']==refs[i//3]['pocket']==j['conditioning_id']==j['backend_target'] and j['accepted'],'slot alignment')
    return jobs

def init(dev):
    global z,rescore,sol,engine,pockets,to_world,cfg,extra,base,heads
    cfg=historical(OLD,'CONFIG.json')
    require(historical(OLD,'STAGE1_SELECTION.json')['winner']==BACK and cfg['arms'][BACK]==[.9,0,cfg['alpha']['M']],'backend lock')
    p=historical(A,'BACKEND_LOCK.json')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'checks').mkdir(exist_ok=True)
    for n in ['CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','INPUT_MANIFEST.csv','PROTOCOL.json','checks/calibration.json']:
        if not (OUT/n).exists():shutil.copyfile(SRC/n,OUT/n)
        require(sha(OUT/n)==sha(SRC/n),'dev runtime '+n)
    require(sha(OUT/'PROTOCOL.json')==p['scoped_protocol_sha'] and sha(OUT/'checks/calibration.json')==p['calibration_sha'],'dev calibration')
    require((OUT/'INPUT_MANIFEST.csv').read_text().strip()=='id','nonempty runtime manifest')
    sol=solver()
    from backend4 import Engine,Pockets,to_world,fragment
    import probe as z,rescore,dual
    require(z.O==OUT and z.version==p['scoped_protocol_sha'] and not z.rows,'runtime binding')
    z.activate(MAIN)
    engine=Engine(sol,z,rescore,dev)
    require(engine.identity==historical(OLD,'FROZEN_AFTER.json')['before'],'frozen model identity')
    heads=fragment(PK/'code/eval_pk.py','split_head',dict(np=np,torch=torch,linker=linker))
    dual.combine=extra=mount(dual)
    pockets=Pockets(final=True)
    base={v['slot']:v for v in lines(locked(OLD,'STAGE1.jsonl')) if v['arm']==BACK}
    require(len(base)==90,'A3 baseline size')
    # Import individual pinned, side-effect-free dev functions. Never call historical entry points.
    source=locked(OLD,'code/gpu6.py')
    tree=ast.parse(source.read_text())
    names={'sample','getpk','points','frame','metrics','linked','physical','serialize','finish','pose_at'}
    funcs=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name in names]
    require(len(funcs)==len(names),'dev functions')
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(source),'exec'),globals())
    return engine

def check_frozen():
    for m in engine.net.values():
        require(all(not x.training for x in m.modules()) and all(p.grad is None and not p.requires_grad for p in m.parameters()),'frozen gradients/mode')
    require(not any([torch.is_autocast_enabled(),torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,torch.backends.cudnn.benchmark]) and torch.are_deterministic_algorithms_enabled(),'precision')
def fingerprint(stage):
    check_frozen()
    after=engine.fingers()
    require(after==engine.identity,'frozen weights changed')
    write('FROZEN_AFTER.json',dict(stage=stage,before=engine.identity,after=after,grads_none=True,peak_mib=torch.cuda.max_memory_allocated()/2**20))

def sign_test():
    x=torch.tensor([[1.7,0.,0.]])
    p=torch.zeros_like(x)
    r=torch.tensor([1.70])
    f,_=field(x,p,r,r,x,cfg['alpha']['M'],cfg['cap'],.90)
    require(float((f*(x-p)).sum())>0 and (x+f-p).norm()>(x-p).norm(),'protein force sign')
    return f.tolist()

def rejected_motion(exc,i,sd,name):
    # The upstream sampler serializes even a finite sample-level rejection as
    # STOP.json. Consume only a matching trajectory's named geometry rejection.
    import math
    if len(exc.args)!=1 or not isinstance(exc.args[0],tuple) or len(exc.args[0])!=5:
        raise exc
    kind,idx,seed_id,k,alarms=exc.args[0]
    allowed={'persistent_outward','centroid_step_A','atom_step_A','max_radius_A','atom_radius_A'}
    if (kind,idx,seed_id)!=('guard',i,sd) or not alarms or not set(alarms)<=allowed:raise exc
    marker=OUT/'STOP.json'
    msg=read(marker)
    path=Path(msg['path'])
    require(path.parent==OUT/'incidents' and msg['step']==k and msg['jobs']==[[i,sd]],'guard snapshot')
    file=path/'failure.pt'
    rec=torch.load(file,weights_only=True,map_location='cpu')
    task,=rec['jobs']
    require((task['i'],task['seed'],task['mode'],task['k'])==(i,sd,name,k),'guard mismatch')
    def finite(x):
        if isinstance(x,torch.Tensor):return bool(torch.isfinite(x).all())
        if isinstance(x,float):return math.isfinite(x)
        if isinstance(x,(tuple,list)):return all(map(finite,x))
        if isinstance(x,dict):return all(map(finite,x.values()))
        return True
    require(finite(rec),'nonfinite snapshot')
    require(task['trace'][-1]['k']==k and task['next_pose'] is not None,'missing guard evidence')
    diag=dict(k=k,alarm=alarms,finite=True,sha256=sha(file),archive=str(path.relative_to(BIG)))
    write(path/'REJECTED.json',diag)
    marker.replace(path/'STOP.json')
    return diag,task

def phase(path,j,s,name):
    alpha=cfg['arms'][BACK][2] if name==W else 0.
    extra.policy=lambda k:(alpha,.90)
    i=j['output']['stable_id']
    torch.cuda.synchronize()
    st=time.perf_counter()
    try:
        result,=z.simulate([(i,j['seed'])],name,False)
    except FloatingPointError as ex:
        diag,_=rejected_motion(ex,i,j['seed'],name)
        result=dict(row=dict(arm=name,complete=0,success=0,eligible=0,status='severe_motion_guard',guard=diag),steps=[])
    torch.cuda.synchronize()
    dt=time.perf_counter()-st
    row=result['row']
    if row['complete']:
        ks=list(range(8 if name==W else 0,17))
        require(row['steps']==len(ks) and [v['k'] for v in result['steps']]==ks,'trajectory length')
        for a in result['steps']:
            require(a['alpha']==(cfg['alpha']['L'] if name==W else 0.) and a.get('prot_alpha',0.)==alpha,'force schedule')
            if name==W:require(a['prot_c']==.90 and a['prot_dummy_force']==0.,'A3 force')
            require(a['reverse']==j['output']['seeds']['reverse'][a['k']] and a['native_frame']==j['output']['seeds']['native_frame'][a['k']],'seed')
        z.loc(name,i,j['seed']).with_suffix('.pt').replace(path/(name+'.pt'))
    z.dump(path/(name+'.json'),result)
    return row,pose_at(s,row,path),dt

@torch.no_grad()
def run_slot(j,arm,net,folder):
    path=folder/arm/str(j['slot'])
    path.mkdir(exist_ok=True,parents=True)
    o=j['output']
    require(sha(inputfile(j))==o['input_sha'],'prior input')
    s,_=sample(j)
    require(z.hash_t(*z.prior(s.i,j['seed'],False))==o['prior_sha'],'prior mismatch')
    def geom(v):return soft(v['core_A'],s.pk.xyz,s.rl,s.rp) if v else {}
    torch.cuda.synchronize()
    start=time.perf_counter()
    with patch.object(z.basepath.move,'heads',heads(z,engine.edge,net)):
        raw,v,rt=phase(path,j,s,MAIN)
        if raw['complete']:require(raw['init']==o['prior_sha'],'prior')
        g0=geom(v)
        need=trigger(raw,g0.get('E90'))
        ref=u=None
        wt=0.
        if need:
            with linked(raw,v):ref,u,wt=phase(path,j,s,W)
            if u:require(ref['init']==raw['terminal'],'suffix')
    g1=geom(u)
    adopt,why=choose_prot(raw,ref,g0.get('E90'),g1.get('E90'))
    q,pose=(ref,u) if adopt else (raw,v)
    require(not raw['success'] or q['success'],'protected success')
    bad=[tag for tag in ('short','long','bad_direction','n_targets_bad','hard_overlaps','nonbond_clashes','pocket_clashes','escaped','excess') if q.get(tag)]
    if not q['complete']:bad.append(q['status'])
    elif not q['connected']:bad.append('disconnected')
    if q['complete'] and not q['valid']:bad.append('invalid_bare')
    out=dict(adopt=int(adopt),trigger=int(need),selected=q['arm'],raw=raw,suffix=ref,connected=int(q.get('connected',0)),
        physical=int(q.get('physical',0)),bare_success=int(q['success']),valid_bare=0,valid_final=0,success=0,strict=0,
        added=0,failure=bad,status='fail_assembly',raw_s=rt,w1_s=wt)
    bare=full=None
    before=time.perf_counter()
    if pose:out,bare,full=finish(engine,z,s,pose,q,o['seeds']['deco'],out)
    torch.cuda.synchronize()
    deco=time.perf_counter()-before
    elapsed=time.perf_counter()-start
    files={};gs={}
    for tag,m in [('bare',bare),('full',full)]:
        if m is None:continue
        files[tag]=serialize(m,path/(tag+'.rdmol'),frame(j))
        gs[tag]=metrics(torch.tensor(points(m),dtype=torch.float32),m,s)
    row=dict(arm=arm,slot=j['slot'],pocket=j['pocket'],seed=j['seed'],bag=j['bag'],prior_sha=o['prior_sha'],input_sha=o['input_sha'],
        streams=o['seeds'],output=out,files=files,geometry=gs,links=physical(s,pose),raw_geom=g0,refined_geom=g1,
        choice=why,deco_s=deco,elapsed_s=elapsed,standalone_s=rt+wt+deco)
    if arm==ARMS[0]:
        old=base[j['slot']]
        require(all(row[k]==old[k] for k in ['slot','seed','pocket','bag','prior_sha','input_sha','streams']),'A3 inputs')
        require(all(out[k]==old['output'][k] for k in ['trigger','adopt','success','strict','selected','failure']),'A3 outcomes')
        require(set(files)==set(old['files']),'A3 file coverage')
        errors={}
        for tag,file in files.items():
            prev=old['files'][tag]
            src=OLD/'tmp/work'/prev['path']
            require(sha(src)==prev['sha256'],'archived reference')
            errors[tag]=float(np.abs(points(Chem.Mol(src.read_bytes()))-points(Chem.Mol((BIG/file['path']).read_bytes()))).max())
        require(max(errors.values(),default=0.)<1.e-6,'A3 coordinate regression '+str(errors))
        row['A3_max_abs_A']=errors
    return row
