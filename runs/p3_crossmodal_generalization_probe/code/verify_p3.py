"""CPU postflight on the actual run. Recount splits, optimizer updates and paired replays."""
from p3core import *
import ast,math,statistics
from xml.etree import ElementTree as ET
from rdkit import Chem

def check_splits(a):
    for root in (H,O,I,P2):
        mf=root/'ARTIFACTS.sha256'
        fixed(mf,a['source_hashes'][root.name])
        for line in mf.read_text().splitlines():
            h,p=line.split()
            if p.startswith('code/') or p in ('SPLIT_AUDIT.json','CONFIG.json'):fixed(root/p,h)
    fixed(U1,SHA);fixed(CKPT,SIGMA_SHA)
    fixed(W/'graphs.json',a['graph_digest'])
    fixed(W/'sets.json',a['set_digest'])
    g=read(W/'graphs.json');sets=read(W/'sets.json')
    check(a['passed'] and not a['official_access'] and a['device']=='CPU','CPU audit')
    for block in (a['train_intersection_raw'],a['validation_intersection'],a['sm']['overlap']):
        check(not any(any(v.values()) for v in block.values()),'split intersections')
    raw=read(W/'audit_details.json')
    train=[r for r in raw if r['part']=='train' and 'graph' in r]
    rest=[r for r in raw if r['part']!='train']
    check(len(raw)==4467 and [r['id'] for r in train]==sets['train'],'raw records')
    for key in ('pdb','pocket','sequence','shape','parent_sequence'):
        check(not {r[key] for r in train}.intersection(r[key] for r in rest),'residual overlap '+key)
    for r in train:
        v=g[r['id']]
        check(4<=v['aa']<=12 and not v['rings'] and v['path'].startswith('train/'),'training graph')
    check({k:len(v) for k,v in sets.items()}==a['group_counts'] and digest(sets['train'])==a['train_id_digest'],'rosters')
    check(len(sets[VAL])==24 and len(sets[PEP])+24==a['pep']['valid']['admitted'],'PepBench')
    check(sets[NC]==['3ask','3v7d','5gr9'] and len(sets[LN])==a['pep'][LN]['admitted'],'LNR')
    check(all(4<=g[k]['aa']<=12 for tag in (VAL,PEP,NC,LN) for k in sets[tag]),'length')
    p,h=sets[CP],sets[HIST]
    check(len(p)==len(h)==20 and all(5<=g[k]['aa']<=14 and g[k]['rings'] for k in p)
          and h[:10]==[f'CP{i:02d}' for i in range(1,11)] and g['CP07']['aa']==15
          and set(h)-set(p)=={'CP07'} and len(set(p+h))==21,'CPSea cohorts')
    return sets

def check_fit(cfg,lock):
    state=torch.load(W/'progress.pt',map_location='cpu',weights_only=False)
    h=np.array(state['history'])
    check(state['config']==sha(R/'CONFIG.json') and state['step']==6000 and h.shape==(6000,7),'training history')
    check(np.isfinite(h).all() and min(h[:,-1])>0,'nonfinite or empty gradients')
    check(np.array_equal(h[:,0],np.arange(1,6001)),'step order')
    x=h[:,0]
    rate=np.where(x<=500,2e-5*x/500,2e-6+9e-6*(1+np.cos(np.pi*(x-500)/5500)))
    check(np.max(np.abs(rate-h[:,1]))<1e-15,'learning rates')
    params=state['opt']['state']
    check(len(params)==len(state['ema'])==948 and all(int(s['step'])==6000 for s in params.values()),'optimizer')
    check(all(torch.isfinite(p).all() for p in state['ema']),'nonfinite final EMA')
    curves=list(map(json.loads,MONITOR.read_text().splitlines()))
    check(curves==state['curves'] and len(curves)==7 and curves[0]['estimator']=='U1','validation history')
    for r in curves[1:]:
        fixed(W/('ema_%d.pt'%r['step']),r['sha256'])
        check(r['estimator']=='EMA' and all(r['sm_ratios'][k]==r['sm'][k]/curves[0]['sm'][k] for k in r['sm']),'ratios')
    good=[r for r in curves[1:] if r['sm_ratios']['pose']<=1.05 and r['sm_ratios']['trajectory']<=1.05]
    check([r['step'] for r in good]==lock['eligible'] and lock['diagnostic_only']==(not good),'eligibility')
    if good:check(min(good,key=lambda q:q['pep']['median'])==lock['selected'],'decision')
    cal=cfg['calibration']
    pairs=cal['pairs']
    ratio=cal['alpha']*math.sqrt(sum(r['cov']**2 for r in pairs)/sum(r['native']**2 for r in pairs))
    check(len(pairs)==8 and len({k for r in pairs for k in r['id']})==16 and abs(ratio-.25)<1e-9,'calibration')
    del state,params
    ckpt=torch.load(WEIGHT,map_location='cpu',weights_only=False)
    orig=torch.load(U1,map_location='cpu',weights_only=False)['model']
    check(ckpt['step']==lock['selected']['step'] and ckpt['config']==lock['config'] and
          sha(WEIGHT)==lock['selected']['sha256'],'selected EMA')
    counts={}
    for head in ['linker','editor','bag','deco']:
        keys=[k for k in orig if k.startswith(head+'_head.')]
        check(keys and all(torch.equal(orig[k],ckpt['model'][k]) for k in keys),head)
        counts[head]=len(keys)
    check(sum(counts.values())==lock['head_state_equal'],'head count')
    return dict(steps=len(h),validation_steps=[r['step'] for r in curves],optimizer_tensors=948,
                microbatches_per_step=4,examples_per_modality=4*len(h),max_grad_before_clip=float(h[:,-1].max()),
                lr_first_peak_final=h[[0,499,-1],1].tolist(),finite=True,calibrated_ratio=ratio,frozen_state_tensors=counts,
                selected=lock['selected']['step'],diagnostic_only=lock['diagnostic_only'],checkpoint_sha256=sha(WEIGHT))

def check_eval(a,sets,lock):
    doc=read('EVAL_P3.json')
    rows=doc['rows']
    check(doc['decision']==sha(LOCK)==read(W/'completed.json')['decision'],'sealed evaluation')
    ids={k for t in TESTS for k in sets[t]}
    pockets=[r['pocket'] for r in roster()['test_dev']]
    expected=set(itertools.product(MODELS,ids,PEP_SEEDS))|set(itertools.product(MODELS,pockets,SM_SEEDS))
    observed={(r['arm'],r['id'],r['seed']) for r in rows}
    check(observed==expected and len(rows)==doc['slots']==len(expected),'unique paired slots')
    check(all((r['rmsd']<2)==r['hit2'] and (r['rmsd']<4)==r['hit4'] and
              r['soft']==(r['pairs75']>0) for r in rows),'thresholds')
    check(all(r['ring_pass']==(r['ring']<.2) for r in rows if r['id'] in set(sets[CP]+sets[HIST])),'ring threshold')
    u=doc['parity']['U1']
    check(u['hit2']==70 and round(u['median'],3)==1.219 and u['soft']==3 and
          max(q['max_rmsd_delta'] for q in doc['parity'].values())<1e-4,'historical Mode 1')
    check(doc['CPSea_primary']==sets[CP] and doc['CPSea_diagnostic']==sets[HIST],'CPSea order')
    check(a['eval_cases']==[sets[t][0] for t in (PEP,LN,CP)]==[Path(q['path']).stem for q in doc['cases']],'case order')
    for case in doc['cases']:
        path=R/case['path']
        fixed(path,case['sha256'])
        mols=list(Chem.SDMolSupplier(str(path),sanitize=False,removeHs=False))
        check(len(mols)==2 and [m.GetProp('model') for m in mols]==['U1','P3_EMA'] and case['max_A']<1e-4,'SDF')
        for m,step in zip(mols,[0,lock['selected']['step']],strict=True):
            check(int(m.GetProp('step'))==step and int(m.GetProp('seed'))==PEP_SEEDS[0],'case properties')
    with (R/'PAIRED_CI.csv').open() as f:ci=list(csv.DictReader(f))
    by={(r['panel'],r['reference'],r['metric']):r for r in ci}
    check(len(by)==len(ci),'duplicate CI')
    for row in ci:
        tag,k,ctrl=row['panel'],row['metric'],row['reference']
        q=doc['summary'][tag]
        check(int(row['clusters'])==q[ctrl]['n'] and int(row['slots'])==q[ctrl]['slots'] and
              int(row['n_boot'])==2000 and int(row['seed'])==642011 and float(row['low'])<=float(row['high']),'CI definition')
        check(math.isclose(q['P3_EMA'][k]-q[ctrl][k],float(row['estimate']),abs_tol=1.e-12),'contrast')
    # Independently regenerate headline intervals with whole-cluster row matrices.
    for tag in TESTS+[SM]:
        order=sets[tag] if tag!=SM else sorted(pockets)
        seeds=PEP_SEEDS if tag!=SM else SM_SEEDS
        draws=np.random.default_rng(642011).integers(0,len(order),(2000,len(order)))
        lookup={(r['arm'],r['id'],r['seed']):r for r in rows}
        for k in ['median','hit2','soft']+(['ring_pass'] if tag in (CP,HIST) else []):
            x='rmsd' if k=='median' else k
            dist={}
            for model in MODELS:
                data=np.array([[lookup[model,v,sd][x] for sd in seeds] for v in order])
                dist[model]=(np.median if k=='median' else np.mean)(data[draws],axis=(1,2))
            for base in ['U1','SigmaDock']:
                r=by[tag,base,k]
                low,high=np.percentile(dist['P3_EMA']-dist[base],[2.5,97.5])
                check(max(abs(float(r['low'])-low),abs(float(r['high'])-high))<1e-10,'paired CI reproduction')
    return dict(slots=len(rows),unique_peptide_complexes=len(ids),pockets=len(pockets),complete_pairing=True,
                bootstrap_rows=len(ci),bootstrap_samples=2000,headline_intervals_recomputed=True,
                parity=doc['parity'],cases=doc['cases'])

def main():
    check(not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    lock=open_blind()
    test_boundary()
    a=read('SPLIT_AUDIT.json');cfg=read('CONFIG.json')
    sets=check_splits(a)
    fit=check_fit(cfg,lock)
    result=check_eval(a,sets,lock)
    device=read('DEVICE.json')
    check(read('SM_GRAPH_AUDIT.json')['decision']==sha(LOCK),'cache scope')
    layout={p.stem:read(p) for p in sorted((W/'sm_layouts').glob('*.json'))}
    check(len(layout)==90 and all(len(g['inputs'])==7 for g in layout.values()),'pinned SM graphs')
    result['mode1_input_digest']=digest(layout)
    result['mode1_graphs']=len(layout)
    check(device['fp32_check'] and device['deterministic'] and not device['tf32'] and not device['amp'],'FP32')
    gpu=LOCKS/('gpu_%s.lock'%device['physical'])
    if gpu.exists():check(read(gpu).get('pid')!=device['pid'],'GPU lock not released')
    tasks=[json.loads(x) for x in (R/'logs/gpu.log').read_text().splitlines() if x.startswith('{"stage":')]
    stages=[x['stage'] for x in tasks]
    check(stages.index('LOCKED')<stages.index('BLIND')<stages.index('EVAL_DONE')<stages.index('RELEASED'),'stage order')
    check(ET.parse(R/'CURVES_P3.svg').getroot().tag.endswith('svg'),'curve format')
    report=(R/'REPORT_P3_CROSSMODAL_ZH.md').read_text()
    check('四项验收' in report and '历史副表' in report and 'CP07' in report,'report')
    recoveries=[]
    fixes={'NameError: name \'random\'':'Imported random, then restarted calibration before any optimizer step.',
           'safety.Stop: SM sealed Mode 1':'Separated the process-global torsion cache and replayed all slots. See SM_GRAPH_AUDIT.json.',
           'KeyError: \'isolated_rigid_max_A\'':'Deferred the CPU cache witness until the U1 trajectory archive was complete.',
           'safety.Stop: trailing spaces':'Normalized RDKit property line endings and rechecked topology and coordinates.'}
    for path in sorted(W.glob('failure_*.json')):
        rec=read(path)
        detail=rec['trace'].strip().splitlines()[-1]
        recovery=dict(phase=rec['phase'],step=rec['step'],error=rec['error'],detail=detail)
        for start,action in fixes.items():
            if detail.startswith(start):recovery['resolution']=action
        recoveries.append(recovery)
    check(all(q['world_sha_matches']==90 and q['max_rmsd_delta']==0 for q in result['parity'].values()),'exact controls')
    write('VALIDATION.json',dict(passed=True,split_gate=True,official_access=False,training=fit,evaluation=result,
          stage_order=True,peak_GiB=max(x['peak_GiB'] for x in tasks if x['stage']=='TRAIN'),
          device_released=True,engineering_recoveries=recoveries))
    names=['.gitignore','CONFIG.json','SPLIT_AUDIT.json','DEVICE.json','DECISION_LOCK.json','VAL_CURVES.jsonl',
           'EVAL_P3.json','PAIRED_CI.csv','CURVES_P3.svg','REPORT_P3_CROSSMODAL_ZH.md','VALIDATION.json']
    names.append('SM_GRAPH_AUDIT.json')
    if (R/'TRAIN_DEVICE.json').exists():names.append('TRAIN_DEVICE.json')
    names.extend(q['path'] for q in result['cases'])
    names.extend(str(p.relative_to(R)) for p in (R/'code').iterdir() if p.suffix in ('.py','.sh'))
    for name in names:
        p=R/name
        check(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(R) and 0<p.stat().st_size<1000000,'file '+name)
        if p.suffix=='.py':ast.parse(p.read_text())
        if p.suffix in ['.json','.jsonl']:
            if p.suffix=='.json':json.dumps(read(p),allow_nan=False)
            else:json.dumps(list(map(json.loads,p.read_text().splitlines())),allow_nan=False)
        check(not any(s.rstrip()!=s for s in p.read_text().splitlines()),'trailing spaces '+name)
    write('ARTIFACTS.sha256',''.join(sha(R/name)+'  '+name+'\n' for name in sorted(names)))
    status('VERIFIED',artifacts=len(names),steps=fit['steps'],slots=result['slots'])
if __name__=='__main__':guard(main)
