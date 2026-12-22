"""Mode 1 adapted from P3 blind.py. All test graph, historical output and SigmaDock reads require the decision lock."""
from p3core import *
from runtime import verify_ownership
from unittest.mock import patch
from types import SimpleNamespace
import statistics, gc
import evaluate

def sm_plan():
    check(safe.PHASE=='blind' and LOCK.exists(),'blind not locked')
    h=next(line.split()[0] for line in (H/'ARTIFACTS.sha256').read_text().splitlines()
           if line.split()[-1]=='DOCKING_ROWS.jsonl')
    fixed(H/'DOCKING_ROWS.jsonl',h)
    rows=list(map(json.loads,(H/'DOCKING_ROWS.jsonl').read_text().splitlines()))
    jobs=[{k:r[k] for k in ('slot','seed','pocket')} for r in rows if r['arm']=='U1']
    check(len(jobs)==90 and {(j['pocket'],j['seed']) for j in jobs}==
          set(itertools.product([r['pocket'] for r in roster()['test_dev']],SM_SEEDS)),'SM pairing')
    return jobs,{(r['arm'],r['slot']):r for r in rows}

def sm_eval(net,src,arm,grid,plan):
    jobs,ref=plan
    # Avoid the P0/U1 module name collision. Keep U1 benchmark_a, including its exact world writer.
    import importlib
    old=sys.modules.pop('geometry')
    sys.path.insert(0,str(H/'code'))
    try:
        sampler=importlib.import_module('sampler')
    finally:
        sys.modules['geometry']=old
        sys.path.pop(0)
    def grid_spec(arm_name):
        check(arm_name=='M2_OPEN_BASE','schedule')
        return grid
    # The P2 frozen grid suffices; no historical generation engine is needed here.
    # Upstream fragment_has_torsions_mol keeps a process-global SMILES cache.
    # U1 ran its benchmark in a fresh process. Scope this cache to the 90-slot
    # evaluation, even on resume, and pin each exact input before inference.
    from sigmadock.chem import fragmentation
    layout_dir=W/'sm_layouts'
    layout_dir.mkdir(exist_ok=True)
    build_pose=src.pose
    retained={}
    with patch.object(fragmentation,'_frag_torsion_cache',{}):
        for j in jobs:
            seed_everything(j['seed'])
            r=next(x for x in src.rows['test_dev'] if x['pocket']==j['pocket'])
            ex=build_pose(r,False)
            pair=(j['pocket'],j['seed'])
            f={name:hashlib.sha256(getattr(ex.graph,name).numpy().tobytes()).hexdigest()
               for name in ('frag_idx_map','frag_counter','edge_index','edge_attr','ref_pos','node_entity','x')}
            pin(layout_dir/(str(j['slot'])+'.json'),dict(pocket=pair[0],seed=pair[1],fragments=int(ex.nfrag),inputs=f))
            retained[pair]=ex
    def frozen_pose(row,training):
        check(not training,'noncanonical blind pose')
        return retained[row['pocket'],torch.initial_seed()]
    check(len(retained)==90,'all SM graph keys')
    with patch.object(src,'pose',frozen_pose),patch.object(sampler,'runtime',lambda: (SimpleNamespace(spec=grid_spec),None)):
        rows=evaluate.benchmark_a(net,src,jobs,arm)
    out=[]
    for r in rows:
        if arm=='U1':
            b=ref[arm,r['slot']]
            check(abs(r['RMSD']-b['RMSD'])<1e-4 and r['geometry']['pairs75']==b['geometry']['pairs75']
                  and r['hit']==b['hit'],'SM sealed Mode 1 '+arm+' '+str(r['slot']))
        g=r['geometry']
        out.append(dict(arm=arm,id=r['pocket'],seed=r['seed'],slot=r['slot'],rmsd=r['RMSD'],
                   hit2=r['hit'],hit4=int(r['RMSD']<4),soft=int(g['pairs75']>0),pairs75=g['pairs75'],E85=g['E85']))
    if arm=='U1':
        rms=statistics.median(r['rmsd'] for r in out)
        compare=dict(median=rms,hit2=sum(q['hit2'] for q in out),soft=sum(q['soft'] for q in out),
            max_rmsd_delta=max(abs(r['RMSD']-ref[arm,r['slot']]['RMSD']) for r in rows),
            world_sha_matches=sum(r['file']['sha256']==ref[arm,r['slot']]['file']['sha256'] for r in rows))
        write(W/(arm+'_parity.json'),compare)
        if arm=='U1':check(compare['hit2']==70 and round(rms,3)==1.219 and compare['soft']==3,'U1 panel gates')
        status('SM_PARITY',arm=arm,**compare)
    return out


from joint_p4 import precision
from rdkit import Chem
PANELS=['LNR_4_6','LNR_7_9','CPSea_short']
ARMS=['U1','SigmaDock','P3_EMA','P4_EMA']
def blind_graphs():
    import audit_p3 as a
    audit=read('SPLIT_AUDIT.json')
    fixed(W/'blind/records.json',audit['blind_digest'])
    records=read(W/'blind/records.json')
    result={}
    for key,r in records.items():
        fixed(Path(r['entry'][2]),r['sha256'])
        p=W/'blind'/(key+'.pt')
        if not p.is_file():
            meta=a.build(r)
            check('drop' not in meta,'blind graph '+key+str(meta))
            a.graph_path(r).replace(p)
        x=torch.load(p,map_location='cpu',weights_only=False)
        check(x.key==key and x.aa==r['aa'] and (key[:2]!='CP' or x.ix['ring_cuts']),'blind identity')
        result[key]=x
    pin(W/'blind/graphs.json',{k:sha(W/'blind'/(k+'.pt')) for k in result})
    return result

def control(arm,dev):
    if arm=='P4_EMA':return network(dev,WEIGHT)
    if arm=='U1':return network(dev)
    if arm=='SigmaDock':net=evaluate.original(dev)
    else:
        check(arm=='P3_EMA' and safe.PHASE=='blind','control weights')
        fixed(P3MODEL,read(archived('DECISION_LOCK.json'))['sha256'])
        net=UnifiedModel.load(P3MODEL,dev)
    net.denoiser.diffuser._so3_diffuser.set_device(dev)
    return net

def measure_world(r,y,x):
    geom=metrics(y,x.xyz,x.ix)
    dt=abs((omega(y,x.ix['omega'])-omega(x.xyz,x.ix['omega'])+180)%360-180)
    expected=dict(rmsd=geom['rmsd_A'],fold=kabsch(y,x.xyz),flips=geom['flips'],CN=geom['CN_MAE_A'],
                  omega=geom['omega_plane_deg'],drift=float(dt.mean()),cut=geom['all_cuts_max_err_A'],
                  closure=geom['closure_max_err_A'],ring=geom['ring_cuts_max_err_A'])
    check(all(r[k]==v or abs(r[k]-v)<1.e-7 for k,v in expected.items()),'world geometry')
    delta=y.mean(0)-x.xyz.mean(0)
    centered=float(np.sqrt(np.mean(((y-x.xyz-delta)**2).sum(1))))
    center=float(np.linalg.norm(delta))
    check(abs(centered**2+center**2-r['rmsd']**2)<1e-7 and centered+1e-6>=r['fold'],'component decomposition')
    return dict(r,centroid=center,centered=centered,rotation2=max(0.,centered**2-r['fold']**2))

@torch.no_grad()
def replay(dev):
    start=time.time()
    lock=open_blind()
    precision(False)
    safe.test_boundary()
    cfg=read('CONFIG.json');sets=read(W/'sets.json')
    grid=cfg['grid']
    check(grid==read(archived('CONFIG.json'))['grid'],'grid')
    rows=read(archived('EVAL_P3.json'))['rows']
    ref={(q['arm'],q['id'],q['seed']):q for q in rows}
    archive=read(P3W/'completed.json')
    check(archive['decision']==sha(archived('DECISION_LOCK.json')),'sealed P3')
    keys=[k for tag in PANELS for k in sets[tag]]
    status('BLIND',peptides=len(keys),slots=len(ARMS)*(len(keys)*3+90))
    graphs=blind_graphs()
    out=W/'replay';out.mkdir(exist_ok=True)
    pin(out/'pin.json',dict(decision=sha(LOCK),peptides=keys,arms=ARMS))
    plan=sm_plan()
    seed_everything(20261221)
    src=source(True)
    counts=Counter()
    for arm in ARMS:
        status('MODEL',arm=arm)
        net=control(arm,dev)
        check(not net.training and not any(p.requires_grad for p in net.parameters()),'frozen model')
        if arm in ['U1','P4_EMA']:
            sm=sm_eval(net,src,arm,grid,plan)
            counts['fresh_sm']+=len(sm)
            if arm=='U1':
                check(read(W/'U1_parity.json')['world_sha_matches']==90,'U1 coordinates')
        else:
            p=P3W/'replay'/(arm+'_sm.json')
            fixed(p,archive['files'][p.name])
            sm=read(p)
            counts['archived_sm']+=len(sm)
        for q in sm:
            if arm!='P4_EMA':check(dict(q,panel=SM)==ref[arm,q['id'],q['seed']],'SM baseline')
        write(out/(arm+'_sm.json'),sm)
        for i,key in enumerate(keys):
            x=graphs[key]
            for seed in PEP_SEEDS:
                p=out/f'{arm}_{key}_{seed}.json'
                record=ref.get((arm,key,seed))
                if record is not None:
                    q=P3W/'replay'/p.name
                    fixed(q,archive['files'][q.name])
                    data=read(q)
                    check(dict(data['row'],arm=arm,panel=record['panel'])==record,'archived row')
                    r,y=data['row'],np.asarray(data['world'])
                    counts['archived_peptide']+=1
                elif p.exists():
                    data=read(p)
                    r,y=data['row'],np.asarray(data['world'])
                    counts['resumed_peptide']+=1
                else:
                    r,y=peptide(net,x,seed,grid)
                    counts['fresh_peptide']+=1
                check(r['id']==key and r['seed']==seed and np.isfinite(y).all(),'nonfinite or mismatched slot')
                rec=measure_world(r,y,x)
                write(p,dict(arm=arm,row=rec,world=y.tolist(),archive=record is not None))
            if (i+1)%10==0 or i+1==len(keys):
                verify_ownership();status('REPLAY',arm=arm,done=3*(i+1),total=3*len(keys))
        del net
        gc.collect();torch.cuda.empty_cache()
    verify_ownership()
    fixed(U1,SHA);fixed(WEIGHT,lock['sha256'])
    files={p.name:sha(p) for p in sorted(out.glob('*.json'))}
    check(len(files)==1+4*(1+3*len(keys)),'replay count')
    write(W/'completed.json',dict(files=files,decision=sha(LOCK),counts=dict(counts),start=start,end=time.time()))
    status('EVAL_DONE',counts=dict(counts))
