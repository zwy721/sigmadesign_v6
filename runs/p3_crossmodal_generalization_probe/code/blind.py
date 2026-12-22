"""Three paired controls. All test graph, historical output and SigmaDock reads require the decision lock."""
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
        if arm!='P3_EMA':
            b=ref[arm,r['slot']]
            check(abs(r['RMSD']-b['RMSD'])<1e-4 and r['geometry']['pairs75']==b['geometry']['pairs75']
                  and r['hit']==b['hit'],'SM sealed Mode 1 '+arm+' '+str(r['slot']))
        g=r['geometry']
        out.append(dict(arm=arm,id=r['pocket'],seed=r['seed'],slot=r['slot'],rmsd=r['RMSD'],
                   hit2=r['hit'],hit4=int(r['RMSD']<4),soft=int(g['pairs75']>0),pairs75=g['pairs75'],E85=g['E85']))
    if arm!='P3_EMA':
        rms=statistics.median(r['rmsd'] for r in out)
        compare=dict(median=rms,hit2=sum(q['hit2'] for q in out),soft=sum(q['soft'] for q in out),
            max_rmsd_delta=max(abs(r['RMSD']-ref[arm,r['slot']]['RMSD']) for r in rows),
            world_sha_matches=sum(r['file']['sha256']==ref[arm,r['slot']]['file']['sha256'] for r in rows))
        write(W/(arm+'_parity.json'),compare)
        if arm=='U1':check(compare['hit2']==70 and round(rms,3)==1.219 and compare['soft']==3,'U1 panel gates')
        status('SM_PARITY',arm=arm,**compare)
    return out

@torch.no_grad()
def run(dev):
    lock=open_blind()
    safe.test_boundary()
    cfg=read('CONFIG.json')
    plan=sm_plan()
    seed_everything(20261221)
    src=source(True)
    gs=Graphs(dev)
    keys=list(dict.fromkeys(k for panel in TESTS for k in gs.sets[panel]))
    status('BLIND',peptides=len(keys),total_slots=len(MODELS)*(len(keys)*3+90))
    out=W/'replay'
    out.mkdir(exist_ok=True)
    pin(out/'pin.json',dict(decision=sha(LOCK),groups=TESTS,arms=MODELS,peptides=keys))
    for arm in MODELS:
        status('MODEL',arm=arm)
        if arm=='SigmaDock':
            net=evaluate.original(dev)
            net.denoiser.diffuser._so3_diffuser.set_device(dev)
        else:net=network(dev,U1 if arm=='U1' else WEIGHT)
        check(not net.training and not any(t.requires_grad for t in net.parameters()),'frozen replay')
        sm=sm_eval(net,src,arm,cfg['grid'],plan)
        write(out/(arm+'_sm.json'),sm)
        done=0
        for k in keys:
            for seed in PEP_SEEDS:
                p=out/f'{arm}_{k}_{seed}.json'
                if not p.exists():
                    rec,y=peptide(net,gs.get(k),seed,cfg['grid'])
                    write(p,dict(arm=arm,row=rec,world=y.tolist()))
                data=read(p)
                check(data['arm']==arm and data['row']['id']==k and data['row']['seed']==seed and
                      np.isfinite(data['world']).all(),'slot')
                done+=1
            if done%30==0 or done==len(keys)*3:
                verify_ownership()
                status('BLIND_PROGRESS',arm=arm,done=done,total=len(keys)*3)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    verify_ownership()
    fixed(WEIGHT,lock['sha256'])
    fixed(U1,SHA)
    files={p.name:sha(p) for p in sorted(out.glob('*.json'))}
    check(len(files)==len(MODELS)*(len(keys)*3+1)+1,'slot manifest')
    write(W/'completed.json',dict(files=files,decision=sha(LOCK)))
    status('EVAL_DONE',n=len(files))
