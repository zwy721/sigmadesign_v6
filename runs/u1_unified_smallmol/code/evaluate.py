"""GPU evaluation. Predeclare arms before touching the 30 development structures."""
import safety as safe
from safety import R, Z, TMP, REF, V6, CKPT, check, read, write, fixed, sha, status
from runtime import exclusive, setup, verify_ownership
from pathlib import Path
import os, json, gc, itertools, shutil
S=Path(os.environ['S'])
SEEDS=[14317,28109,46703]
FILES={'U1':'best_unified.pt','Frozen':'stage1_frozen_best.pt'}
OUT=TMP/'evaluation'

def plan():
    check(not (R/'STOP.json').exists() and read('UNIT_TESTS.json')['passed'],'missing Gate-0')
    selection=read('DECISION_LOCK.json')
    check(set(selection['weights'])==set(FILES.values()),'selection')
    for name in FILES.values():fixed(R/name,selection['weights'][name])
    audit=read('SPLIT_AUDIT.json')
    check(not any(any(d.values()) for d in audit['overlap'].values()),'CD leakage')
    roster=safe.roster()['test_dev']
    fixed(S/'TASKS.jsonl','a6fcc23e317c3b93c7eade042317b27201e89cc7f6f5c3841d3a6981cc4ee3ef')
    fixed(Z/'TASKS.jsonl','9e62c54990cf3a85182c049858246cbc7897731a7f63c8d54518c7d10fce47ad')
    def rows(d):
        return [json.loads(line) for line in (d/'TASKS.jsonl').read_text().splitlines()]
    original={r['slot']:r for r in rows(S) if r['arm']=='D0'}
    jobs=[]
    for x in rows(Z):
        key=x['slot']
        v=original[key]
        check(x['base']['bag']==v['bag'] and (x['seed'],x['pocket'])==(v['seed'],v['pocket']),'pairing drift')
        jobs.append(dict(slot=key,pocket=v['pocket'],seed=v['seed'],bag=v['bag']))
    check(len(jobs)==len(original)==90 and len(set(x['slot'] for x in jobs))==90 and
          {(x['pocket'],x['seed']) for x in jobs}==set(itertools.product([x['pocket'] for x in roster],SEEDS)),'panel leak')
    cfg=dict(split='test_dev',seeds=SEEDS,pockets=30,slots=90,
             lock=sha(R/'DECISION_LOCK.json'),plan=safe.digest(jobs),
             mode1='paired native reverse, unaligned heavy-atom RMSD, same cubic 17-step grid and noise as generation',
             baseline='SigmaDock EMA only (A)',ablation='Frozen: separate stage1_frozen_best.pt (A,B)',
             generators=['B: paired bags','C: isolated pocket, U1.bag_head only'],
             grid='v6-6a M2_OPEN_BASE',nfe='17 native updates. Each connection refresh uses its own real-only graph. One backbone pass per graph.',
             forces=['NN: no hand forces','A3: v6-6a 0.90 M, suffix only'],
             editor='per-checkpoint val_select F1 threshold, margin > 0, one proposal, 11+9, v7-2 rollback',
             thresholds={k:v['threshold'] for k,v in selection['best'].items()},proposal=dict(temp=.85,top_p=.9,attempts=8,budget=25000),
             deco=['D0','D2'],primary='A3_D2',vina=dict(version='1.2.5',seed=642014,Min=200,exhaustiveness=8),
             bootstrap=dict(unit='pocket',n=2000,seed=642011),official_access=False)
    if (R/'EVAL_CONFIG.json').exists():
        check(read('EVAL_CONFIG.json')==cfg,'evaluation policy changed')
    else:write('EVAL_CONFIG.json',cfg)
    if not (R/'TRAIN_DEVICE.json').exists():shutil.copyfile(R/'DEVICE.json',R/'TRAIN_DEVICE.json')
    OUT.mkdir(parents=True,exist_ok=True)
    return jobs,selection

def original(dev):
    # Standalone Mode-1 control, never used by B or C.
    from sigmadock.net.model import EquiformerV2
    from sigmadock.diff.denoiser import SigmaDockDenoiser
    from sigmadesign.joint.native import native_model_state,read_native_checkpoint
    import torch
    fixed(CKPT,read('CONFIG.json')['ema_sha256'])
    doc=read_native_checkpoint(CKPT)
    hp=doc['hyper_parameters']
    m=EquiformerV2(**hp['equiformer_config'])
    m.load_state_dict(native_model_state(doc,ema=True),strict=True)
    container=torch.nn.Module()
    container.denoiser=SigmaDockDenoiser(m,**dict(hp['denoiser_config'],cache_path=os.environ['SIGMADOCK_CACHE']))
    return container.to(dev).eval().requires_grad_(False)

def benchmark_a(net,src,jobs,arm):
    import torch
    from objectives import seed_everything
    from sampler import store_mol,record,runtime,MAIN
    from train import trajectory
    from sigmadesign6.physical import conformer
    import force6
    net.denoiser.diffuser._so3_diffuser.set_device(next(net.parameters()).device)
    grid=runtime()[0].spec(MAIN)
    roster={x['pocket']:x for x in src.rows['test_dev']}
    rows=[]
    for j in jobs:
        h,sd=j['pocket'],j['seed']
        folder=OUT/'A'/arm/str(j['slot'])
        path=folder/'result.json'
        if not path.is_file():
            folder.mkdir(parents=True,exist_ok=True)
            seed_everything(sd)
            ex=src.pose(roster[h],False)
            pk=src.pocket(h)
            seed_everything(sd)
            a,=trajectory(net,[ex],grid=grid)
            xyz=ex.frame.world(a).float()
            ref=torch.from_numpy(ex.mol.GetConformer().GetPositions())
            rmsd=float((xyz.double()-ref).square().sum(-1).mean().sqrt())
            check(torch.isfinite(xyz).all() and torch.allclose(ex.frame.world(ex.graph.ref_pos[ex.P:ex.P+ex.N]).double(),ref,atol=1e-5,rtol=0),'Mode 1 coordinates')
            m=conformer(ex.mol,xyz.numpy())
            g=force6.soft(xyz,pk['graph']['pos'],ex.rl,ex.rp)
            f=store_mol(m,pk,folder/'pose.rdmol')
            record(path,dict(arm=arm,pocket=h,seed=sd,slot=j['slot'],RMSD=rmsd,hit=int(rmsd<2.),geometry=g,file=f))
        row=read(path)
        check((row['pocket'],row['seed'])==(h,sd),'Mode 1 pairing')
        fixed(TMP/row['file']['path'],row['file']['sha256'])
        rows.append(row)
        if len(rows)%10==0:
            verify_ownership()
            status('EVAL_A',arm=arm,n=len(rows))
    return rows

def benchmark_bc(engine,jobs,arm,panel):
    from sampler import record
    rows=[]
    for i,j in enumerate(jobs,1):
        slot,sd,h=j['slot'],j['seed'],j['pocket']
        folder=OUT/panel/arm/str(slot)
        folder.mkdir(exist_ok=True,parents=True)
        if panel=='C':
            pp=folder/'proposal.json'
            if not pp.exists():record(pp,engine.propose(h,sd))
            chosen=read(pp)
            bag=chosen['bag']
        else:
            bag=j['bag']
            chosen=None
        for mode in ('NN','A3'):
            path=folder/(mode+'.json')
            if not path.exists():
                if bag is not None:
                    doc=engine.branch(h,sd,bag,folder,mode=='A3')
                else:
                    failure=dict(output=dict(status='no_feasible_proposal',success=0,strict=0,added=0,
                                     failure=['proposal']),geometry={},files={},tried=False,edited=False,before_pass=0)
                    doc=dict(audit={},results={k:failure for k in ('D0','D2')})
                record(path,dict(doc,slot=slot,pocket=h,seed=sd))
            doc=read(path)
            check((doc['pocket'],doc['seed'],doc['slot'])==(h,sd,slot),'generation pairing')
            for d,x in doc['results'].items():
                check(not x['before_pass'] or x['output']['success'],'post-edit regression')
                if x['output']['success']:
                    f=x['files']['full']
                    fixed(TMP/f['path'],f['sha256'])
                rows.append(dict(panel=panel,arm=arm,slot=slot,seed=sd,pocket=h,mode=mode,gate=d,
                                 initial_bag=bag,attempts=len(chosen['attempts']) if chosen else 0,**x))
        if i%5==0 or i==1:
            verify_ownership()
            status('EVAL_'+panel,arm=arm,n=i)
    return rows

def evaluate(dev,jobs,selection):
    import torch
    from dataset import Source
    from sampler import Sampler
    from unified_model import UnifiedModel
    from objectives import seed_everything
    seed_everything(20261221)
    src=Source(test=True)
    a=[]
    bc=[]
    with torch.no_grad():
        if all((OUT/'A/SigmaDock'/str(j['slot'])/'result.json').is_file() for j in jobs):
            a.extend(read(OUT/'A/SigmaDock'/str(j['slot'])/'result.json') for j in jobs)
        else:
            status('EVAL_A',arm='SigmaDock',n=0)
            native=original(dev)
            a.extend(benchmark_a(native,src,jobs,'SigmaDock'))
            del native
            gc.collect()
            torch.cuda.empty_cache()
        # Permanently disable upstream model access after the original comparator.
        os.environ['U1_INFERENCE']='1'
        for arm,name in FILES.items():
            os.environ['U1_MODEL']=name
            fixed(R/name,selection['weights'][name])
            net=UnifiedModel.load(R/name,dev)
            status('EVAL_A',arm=arm,n=0)
            a.extend(benchmark_a(net,src,jobs,arm))
            threshold=selection['best']['joint' if arm=='U1' else 'frozen']['threshold']
            engine=Sampler(src,net,threshold)
            if arm=='U1':
                # The C path receives no B bags, no identity labels and no native coordinates.
                empty=[{k:j[k] for k in ('slot','pocket','seed')} for j in jobs]
                bc.extend(benchmark_bc(engine,empty,arm,'C'))
            bc.extend(benchmark_bc(engine,jobs,arm,'B'))
            engine.z.c.d=None
            del engine,net
            gc.collect()
            torch.cuda.empty_cache()
            fixed(R/name,selection['weights'][name])
    check(len(a)==270 and len(bc)==1080,'incomplete panels')
    for j in jobs:
        same={r['file']['sha256'] for r in a if r['slot']==j['slot'] and r['arm']!='U1'}
        check(len(same)==1,'frozen and original Mode 1 mismatch')
    for p,rows in [('DOCKING_ROWS.jsonl',a),('TASKS.jsonl',bc)]:
        write(p,''.join(json.dumps(x,allow_nan=False,ensure_ascii=False)+'\n' for x in rows))
    write('GENERATION_LOCK.json',{k:sha(R/k) for k in ['DECISION_LOCK.json','EVAL_CONFIG.json','DOCKING_ROWS.jsonl','TASKS.jsonl']})
    verify_ownership()
    status('GENERATED',A=len(a),BC=len(bc))

if __name__=='__main__':
    try:
        check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU preparation')
        status('EVAL_PREFLIGHT')
        jobs,selection=plan()
        with exclusive() as info:
            dev=setup(info)
            status('EVAL_A',n=0)
            evaluate(dev,jobs,selection)
    except Exception as ex:
        from recovery import incident
        incident(ex)
        raise

