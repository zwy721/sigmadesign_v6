import os,sys,json,hashlib,time,random,subprocess,shutil,traceback
from pathlib import Path
from collections import Counter
from importlib.metadata import version
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

R=Path(os.environ['R'])
W=R/'.work'
D=R.parent
DATA=Path('/data2/zhouwanyao/geom_crossdocked_20261022/raw/posebusters_8278563/posebusters_benchmark_set')
U=D/'u1_unified_smallmol'
UP=Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock'
MODELS=['SigmaDock_orig','M2.5_M2.6_Unified','M2_SMOnly_Ctrl','U1']
IDS=sorted(p.name for p in DATA.iterdir() if p.is_dir())
TEST=[IDS[round(i*427/9)] for i in range(10)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(p)
def paths(k):
    return [DATA/k/(k+s) for s in ('_ligands.sdf','_protein.pdb')]
def weights():
    return [(Path(os.environ['SIGMADOCK_CHECKPOINT']),read(U/'CONFIG.json')['ema_sha256']),
        (D/'m25_surgical_polish/.work/best_m25_unified.pt','d0d4b74c18d4e72a443ed847b9a1d2f4555c6ba5633a8f8c26b1f1aa64f01d03'),
        (D/'m2_smonly_ctrl/.work/best_smonly_ctrl.pt','1f29f43a2c100af9a0d5069392d6238ece5fe643531696313c2ce2ed5394ea18'),
        (U/'best_unified.pt',read(U/'DECISION_LOCK.json')['weights']['best_unified.pt'])]
def seed(s):
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
def graph(k,s):
    import torch
    from sigmadock.data import SigmaDataset
    from sigmadock.chem.ligalign import ConformerOptimizer
    from sigmadock.chem.parsing import get_coordinates
    from torch_geometric.data import Batch
    loc=W/'inputs'/k/str(s)
    loc.mkdir(parents=True,exist_ok=True)
    if (loc/'meta.json').exists():return
    seed(0)
    lig,pdb=paths(k)
    ds=SigmaDataset([(str(lig),str(pdb),None)],pocket_com_noise=.25,pocket_distance_cutoff=5.,
        pocket_distance_noise=.5,prot_coordinate_distance_noise=.02,fragmentation_strategy='canonical',
        alignment_tries=0,pb_check=False,get_mol_info=True,force_retry=False,skip_bounds_check=True,seed=s)
    pocket,native,center,_=ds.parse_complex(lig,pdb)
    seed(s)
    truth=native.GetConformer().GetPositions()
    with Chem.SDWriter(str(loc/'ref.sdf')) as writer:writer.write(native)
    topology=Chem.Mol(native)
    topology.RemoveAllConformers()
    topology.ClearComputedProps()
    for a in topology.GetAtoms():
        for prop in a.GetPropNames(includePrivate=True):a.ClearProp(prop)
    Chem.SanitizeMol(topology)
    Chem.AssignStereochemistry(topology,cleanIt=True,force=True)
    assert topology.GetNumConformers()==0
    mol=ConformerOptimizer(topology,seed=s)._generate_conformer()
    assert Chem.MolToSmiles(mol)==Chem.MolToSmiles(topology)
    n=mol.GetNumAtoms()
    assert n==mol.GetNumHeavyAtoms()
    initial=mol.GetConformer().GetPositions()
    delta=float(np.sqrt(np.mean(np.sum((truth-initial)**2,axis=1))))
    assert delta>0.1
    ds.parse_complex=lambda **kw:(pocket,mol,center,None)
    data=ds[0]
    if data is None:raise ValueError('SigmaDataset graph or fragmentation failed')
    nf=int(data.mol_info['num_fragments'])
    data.mol_info=None
    real=(data.frag_idx_map!=-1)&(data.node_entity<=1)
    assert real.sum()==n and np.max(abs(data.ref_pos[real].numpy()-initial))<1e-4
    batch=Batch.from_data_list([data])
    torch.save(batch,loc/'graph.pt')
    (loc/'lig.bin').write_bytes(mol.ToBinary())
    dump(loc/'meta.json',dict(n=n,fragments=nf,rotors=rdMolDescriptors.CalcNumRotatableBonds(mol),
          initial_rmsd=delta,center=center.tolist(),graph=sha(loc/'graph.pt'),reference=sha(loc/'ref.sdf'),
          pocket_atoms=pocket.GetNumAtoms(),input_sha=[sha(p) for p in paths(k)]))
def init(device):
    import torch
    from sigmadesign.joint.native import read_native_checkpoint,native_model_state
    from sigmadock.net.model import EquiformerV2
    from sigmadock.diff.denoiser import SigmaDockDenoiser
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.device_count()==1
    seed(0)
    doc=read_native_checkpoint(weights()[0][0])
    hp=doc['hyper_parameters']
    bb=EquiformerV2(**hp['equiformer_config'])
    bb.load_state_dict(native_model_state(doc,ema=True),strict=True)
    assert len(list(bb.parameters()))==948
    net=SigmaDockDenoiser(bb,**dict(hp['denoiser_config'],cache_path=os.environ['SIGMADOCK_CACHE']))
    net.eval().requires_grad_(False).to(device)
    net.diffuser._so3_diffuser.set_device(device)
    states=[{k:v.detach().cpu().clone() for k,v in bb.state_dict().items()}]
    for p,h in weights()[1:]:
        doc=torch.load(p,map_location='cpu',weights_only=False)
        st={k.removeprefix('denoiser.model.'):v for k,v in doc['model'].items() if k.startswith('denoiser.model.')}
        bb.load_state_dict(st,strict=True)
        states.append(st)
    assert all(len(st)==len(states[0]) for st in states)
    return net,states
def path(k,s,m,g):
    return W/str(g)/m/k/str(s)
def infer(net,k,s,m,g):
    import torch
    from sigmadock.config import HPARAMS
    from sigmadock.diff.sampling import sampler
    p=path(k,s,m,g)
    if (p/'pred.json').exists():return
    p.mkdir(parents=True,exist_ok=True)
    loc=W/'inputs'/k/str(s)
    meta=read(loc/'meta.json')
    assert sha(loc/'graph.pt')==meta['graph']
    batch=torch.load(loc/'graph.pt',map_location='cpu',weights_only=False).to('cuda')
    seed(s)
    start=time.perf_counter()
    with torch.no_grad():
        _,traj,_=sampler(net,batch,num_steps=g+1,discretization='edm' if g==40 else 'power',
            rho=3.,t_min=.005 if g==40 else .001,noise_scale=0. if g==40 else .1,noise_decay=2.,use_true_scores=False)
    xyz=traj[:,batch.node_entity[batch.frag_idx_map!=-1]<=1]*HPARAMS.general.dimensional_scale+batch.pocket_com
    assert xyz.shape==(g+1,meta['n'],3) and torch.isfinite(xyz).all()
    xyz=xyz.cpu().numpy()
    mol=Chem.Mol((loc/'lig.bin').read_bytes())
    conf=mol.GetConformer()
    for j,pt in enumerate(xyz[-1]):conf.SetAtomPosition(j,pt.tolist())
    with Chem.SDWriter(str(p/'pred.sdf')) as writer:writer.write(mol)
    back=Chem.SDMolSupplier(str(p/'pred.sdf'),sanitize=False,removeHs=False)[0]
    err=float(abs(back.GetConformer().GetPositions()-xyz[-1]).max())
    assert err<.0001
    dump(p/'pred.json',dict(seconds=time.perf_counter()-start,sha=sha(p/'pred.sdf'),error=err,
        prior_sha=hashlib.sha256(xyz[0].tobytes()).hexdigest(),prior_center=xyz[0].mean(0).tolist(),
        graph=meta['graph'],model=m,grid=g,id=k,sample=s))
def pb(k,s,m,g):
    from posebusters import PoseBusters
    p=path(k,s,m,g)
    if (p/'pb.json').exists():return read(p/'pb.json')
    loc=W/'inputs'/k/str(s)
    assert sha(p/'pred.sdf')==read(p/'pred.json')['sha']
    assert sha(loc/'ref.sdf')==read(loc/'meta.json')['reference']
    pb=PoseBusters(config='redock')
    cols=[]
    for mod in pb.config['modules']:
        if mod['function']=='energy_ratio':mod['parameters']['num_threads']=1
        cols.extend(mod['rename_outputs'][t].lower().replace(' ','_') for t in mod.get('chosen_binary_test_output',[]))
    pb._initialize_modules()
    df=pb.bust(p/'pred.sdf',loc/'ref.sdf',paths(k)[1],full_report=True)
    assert len(df)==1 and list(df.columns[:len(cols)])==cols and cols[-1]=='rmsd_≤_2å'
    row=df.iloc[0]
    checks={c:None if row[c]!=row[c] else bool(row[c]) for c in cols}
    rms=float(row.rmsd)
    assert np.isfinite(rms) and checks[cols[-1]]==(rms<=2)
    result=dict(**read(p/'pred.json'),rmsd=rms,checks=checks,valid=all(checks[c] for c in cols[:-1]),
                hit=rms<2,combined=rms<2 and all(checks[c] for c in cols[:-1]),
                bool_columns=[c for c in df if isinstance(row[c],(np.bool_,bool))])
    dump(p/'pb.json',result)
    return result
def devices():
    params=['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits']
    rows=[l.split(', ') for l in subprocess.check_output(params,text=True).splitlines()]
    good=[r for r in rows if int(r[2])>30000 and int(r[3])<=10]
    assert good
    return sorted(good,key=lambda r:-int(r[2]))[:3]
def run_workers(task,spec,gpus):
    procs=[]
    for rank,(idx,uuid,*_) in enumerate(gpus):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid)
        log=(W/f'{task}_{rank}.log').open('a')
        procs.append(subprocess.Popen([sys.executable,'-Bu',__file__,task,str(rank),str(len(gpus)),str(idx)],env=env,stdout=log,stderr=subprocess.STDOUT))
    codes=[p.wait() for p in procs]
    assert not any(codes),codes
def worker(task,rank,count,idx):
    import torch
    print('GPU',idx,os.environ['CUDA_VISIBLE_DEVICES'])
    net,states=init('cuda')
    if task=='probe':
        for k in TEST[rank::count]:
            for m,st in zip(MODELS[:2],states):
                net.model.load_state_dict(st,strict=True)
                for g in (40,17):infer(net,k,0,m,g)
    else:run_full(net,states,rank,count,int(idx))
def preflight():
    assert len(IDS)==428 and version('posebusters')=='0.6.5'
    assert all(sha(p)==h for p,h in weights())
    gpu=devices()
    print('selected',gpu,TEST)
    if not (W/'igso').exists():shutil.copytree(Path(os.environ['V6'])/'tmp/igso_cache',W/'igso')
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(10) as pool:
        list(pool.map(graph,TEST,[0]*10))
    if not all((path(k,0,m,g)/'pred.json').exists() for k in TEST for m in MODELS[:2] for g in (40,17)):
        run_workers('probe',TEST,gpu)
    jobs=[(k,0,m,g) for k in TEST for m in MODELS[:2] for g in (40,17)]
    with ProcessPoolExecutor(20) as pool:
        results=list(pool.map(score,jobs))
    stats={}
    for m in MODELS[:2]:
        for g in (40,17):
            a=[r for r in results if r['model']==m and r['grid']==g]
            stats[m+str(g)]=dict(hits=sum(r['hit'] for r in a),median=float(np.median([r['rmsd'] for r in a])),
                seconds=float(np.mean([r['seconds'] for r in a])),within3=sum(r['rmsd']<3 for r in a))
    for k in TEST:
        assert len({r['prior_sha'] for r in results if r['id']==k})==1
    report=dict(passed=False,models=dict(zip(MODELS,[h for p,h in weights()])),data=str(DATA),count=len(IDS),
        files=sum(1 for p in DATA.glob('*/*') if p.is_file()),devices=gpu,version=version('posebusters'),
        rdkit=version('rdkit'),stats=stats,rows=results,inputs={k:read(W/'inputs'/k/'0/meta.json') for k in TEST},
        config=read_config(),training=0)
    out=R/'PREFLIGHT_PB428.json'
    dump(out,report)
    print(stats)
    assert stats[MODELS[0]+'40']['within3']>=6
    assert all(r['checks'][c] is True for r in results for c in ['molecular_formula','molecular_bonds','tetrahedral_chirality','double_bond_stereochemistry'])
    report['passed']=True
    report['budget_minutes_3models_N5']=428*5*3*stats[MODELS[0]+'40']['seconds']/len(gpu)/60
    report['plan']='40 steps, all N1 then orig and unified N5'
    dump(out,report)
def read_config():
    return dict(upstream=sha(UP/'conf/sampling/base.yaml'),grid='40 Euler updates EDM t_min=.005 rho=3 noise=0',alternative='17 power t_min=.001 rho=3 noise=.1 decay=2')
def score(job):return pb(*job)
def joblist(phase):
    return [(k,s,m,40) for k in IDS for s in ([0] if phase==1 else range(1,5)) for m in (MODELS if phase==1 else MODELS[:2])]

def error(p,stage,exc):
    dump(p,dict(stage=stage,reason=type(exc).__name__+': '+str(exc)[:260]))
    print('FAILED',p,stage,repr(exc))

def prep(arg):
    k,s=arg
    loc=W/'inputs'/k/str(s)
    if (loc/'failed.json').exists():return
    try:
        graph(k,s)
        info=read(loc/'meta.json')
        if s:assert info['reference']==read(W/'inputs'/k/'0/meta.json')['reference']
    except Exception as exc:
        error(loc/'failed.json','input',exc)

def rank_score(job):
    k,s,m,g=job
    p=path(*job)
    if (p/'rank.json').exists():return
    from scipy.spatial.distance import cdist
    mol=Chem.MolFromMolFile(str(p/'pred.sdf'),sanitize=False)
    prot=Chem.MolFromPDBFile(str(paths(k)[1]),sanitize=False,proximityBonding=False)
    xyz=mol.GetConformer().GetPositions()
    atoms=[a.GetIdx() for a in prot.GetAtoms() if a.GetAtomicNum()>1 and a.GetPDBResidueInfo().GetResidueName().strip() not in ('HOH','WAT')]
    prot_xyz=prot.GetConformer().GetPositions()[atoms]
    near=cdist(xyz,prot_xyz).min(1)
    # Reward surface contact, penalize penetration. No reference ligand or PB outcome.
    score=float(np.mean(np.exp(-((near-3.7)/1.2)**2)-4*np.maximum(0,2.7-near)**2))
    dump(p/'rank.json',dict(score=score,sha=sha(p/'pred.sdf')))

def evaluate(job):
    p=path(*job)
    if (p/'failed.json').exists():return
    try:
        rank_score(job)
        pb(*job)
    except Exception as exc:
        error(p/'failed.json','audit',exc)

def run_full(net,states,rank,count,phase):
    import torch
    for i,(k,s,m,g) in enumerate(joblist(phase)[rank::count]):
        p=path(k,s,m,g)
        loc=W/'inputs'/k/str(s)
        if (loc/'failed.json').exists() or (p/'failed.json').exists():continue
        try:
            net.model.load_state_dict(states[MODELS.index(m)],strict=True)
            infer(net,k,s,m,g)
        except Exception as exc:
            if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
            error(p/'failed.json','inference',exc)
        if i%10==0:print('progress',i,k,s,m)

def full():
    from concurrent.futures import ProcessPoolExecutor
    import fcntl
    lock=(W/'full.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q=read(R/'PREFLIGHT_PB428.json')
    assert q['passed'] and all(sha(p)==h for p,h in weights())
    gpu=devices()
    print('GPU selection',gpu)
    dump(W/'devices.json',gpu)
    for phase in (1,2):
        jobs=joblist(phase)
        keys=list(dict.fromkeys((k,s) for k,s,m,g in jobs))
        with ProcessPoolExecutor(16) as pool:list(pool.map(prep,keys))
        print('Prepared',phase)
        procs=[]
        for rank in range(5*len(gpu)):
            idx,uuid,*_=gpu[rank%len(gpu)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid)
            log=(W/f'gpu_{phase}_{rank}.log').open('a')
            procs.append(subprocess.Popen([sys.executable,'-Bu',__file__,'worker',str(rank),str(5*len(gpu)),str(phase)],env=env,stdout=log,stderr=subprocess.STDOUT))
        pending=set(jobs)
        with ProcessPoolExecutor(24) as pool:
            futures=[]
            while pending:
                for job in list(pending):
                    k,s,m,g=job
                    p=path(*job)
                    if (W/'inputs'/k/str(s)/'failed.json').exists() or (p/'failed.json').exists():pending.remove(job)
                    elif (p/'pred.json').exists():
                        futures.append(pool.submit(evaluate,job))
                        pending.remove(job)
                if all(p.poll()!=None for p in procs):
                    assert all(p.returncode==0 for p in procs) and not pending
                time.sleep(1)
            assert not any(p.wait() for p in procs)
            for f in futures:f.result()
        print('Finished',phase)
    report()

def report():
    from summarize import finish
    finish()

if __name__=='__main__':
    if sys.argv[1]=='preflight':preflight()
    elif sys.argv[1] in ('probe','worker'):worker(sys.argv[1],*map(int,sys.argv[2:]))
    elif sys.argv[1]=='full':full()
    elif sys.argv[1]=='report':report()
