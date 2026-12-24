"""Fixed evaluation shards. Only best_m25_unified.pt can be opened as a model."""
from blind_data import *
from generate_m2 import generate,world,draw
from model_m2 import load_model,finite
from pep_data import ALPHA,ids,edit_input,jitter
from objectives import seed_everything
from p3core import peptide
from device_m2 import refresh as verify_ownership
from cone import autoreg
from sigmadock.chem import fragmentation
from unittest.mock import patch
from torch.nn import functional as F
import importlib

def sampler_module():
    old=sys.modules.pop('geometry')
    sys.path.insert(0,str(H/'code'))
    try:return importlib.import_module('sampler')
    finally:
        sys.modules['geometry']=old
        sys.path.pop(0)

def sm_slots(net,decision,part):
    import evaluate
    # Only this worker uses the U1 evaluation module. Its legacy periodic device
    # callback assumes a single exclusive process. Bind to this shard instead.
    def shared():
        info=read(W/f'shard{part}.device.json')
        check(info['physical']==5+part and os.environ['CUDA_VISIBLE_DEVICES']==str(5+part),'shard pin')
        check(info['uuid']=='GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-'),'UUID drift')
        verify_ownership()
    evaluate.verify_ownership=shared
    sm=sampler_module()
    from empty_sites import decorate
    sm.Sampler.decorate=decorate
    src=Source(test=True)
    order=jobs()
    grid=read('CONFIG.json')['grid']
    # Rebuild every layout in the archived U1 order even when earlier slots were already saved.
    keep={}
    roster={r['pocket']:r for r in src.rows['test_dev']}
    with patch.object(fragmentation,'_frag_torsion_cache',{}):
        for j in order:
            seed_everything(j['seed'])
            keep[j['pocket'],j['seed']]=src.pose(roster[j['pocket']],False)
    order=order[part::3]
    check(len(order)==30,'SM shard')
    def get(row,training):
        check(not training,'canonical only')
        return keep[row['pocket'],torch.initial_seed()]
    with patch.object(src,'pose',get),patch.object(sm,'runtime',lambda:(NS(spec=lambda name:grid),None)):
        a=evaluate.benchmark_a(net,src,order,'M25')
    write(W/f'sm_A_{part}.json',a)
    # Reproduce the U1 mechanics search order without P0's homonymous probe/device modules.
    paths=sys.path[:]
    sys.path[:]=[p for p in paths if p not in {str(Path(os.environ[t])/'code') for t in ['O','P1','P2','P3']}]
    try:
        engine=sm.Sampler(src,net,decision['winner']['sm']['threshold'])
    finally:
        sys.path[:]=paths
    c=evaluate.benchmark_bc(engine,order,'M25','C')
    write(W/f'sm_C_{part}.json',[x for x in c if x['gate']=='D2'])
    # Exact same peptide receptor features for the cross-modal view. No native ligand input.
    group=panels()['LNR'][:10]
    graft={k:pep_case(k).p for k in group}
    prior=src.pocket
    src.pocket=lambda k:graft[k] if k in graft else prior(k)
    src.allow.update(group)
    rows=[]
    for i,(k,sd) in enumerate(list(itertools.product(group,PEP_SEEDS))[part::3]):
        path=W/'evaluation'/'cross_SM'/k/str(sd)
        path.mkdir(parents=True,exist_ok=True)
        if not (path/'final.json').exists():
            pr=engine.propose(k,sd)
            if pr['bag'] is None:
                r=dict(output=dict(success=0,strict=0,status='no_proposal'),geometry={},files={})
            else:r=engine.branch(k,sd,pr['bag'],path,True)['results']['D2']
            sm.record(path/'final.json',dict(r,pocket=k,seed=sd,proposal=pr))
        rows.append(read(path/'final.json'))
        if i%3==2:status('CROSS_SM',done=i+1)
    write(W/f'cross_SM_{part}.json',rows)

def inverse(net,case):
    x=case.x
    rng=np.random.default_rng(PEP_SEEDS[0])
    seed_everything(PEP_SEEDS[0])
    z,_,targets=edit_input(x,1,rng,True)
    check(z.N==5*x.aa+1 and z.seq=='A'*x.aa,'all-residue Ala masking')
    stub=z
    _,logits,positions=autoreg(net,stub,trace=True)
    finite(logits)
    greedy=logits.argmax(1).tolist()
    ys=torch.tensor(targets,device=logits.device)
    ce=F.cross_entropy(logits,ys,reduction='none')
    raw_ce=F.cross_entropy(logits*net.temperature,ys,reduction='none')
    sampled=[];judged=[]
    for seed in PEP_SEEDS:
        seed_everything(seed)
        rng=np.random.default_rng(seed)
        sampled.append(''.join(ALPHA[j] for j in autoreg(net,stub,lambda row,_:draw(row,.7,rng))[0]))
        for mode in (2,0):
            z,flag,_=edit_input(x,mode,rng)
            jitter(net,[z])
            c,_=net.editing([z])
            finite(c)
            judged.extend(dict(seed=seed,mode=mode,y=y,risk=r) for y,r in zip(flag,c.softmax(1)[:,1].tolist()))
    return dict(id=case.k,seq=x.seq,greedy=''.join(ALPHA[j] for j in greedy),sampled=sampled,nll=ce.tolist(),uncalibrated=raw_ce.tolist(),positions=positions,
                mutations=judged)

def pep_slots(net,decision,part):
    plan=panels()
    grid=read('CONFIG.json')['grid']
    threshold=decision['winner']['pep']['threshold']
    rows=[]
    for group,keys in plan.items():
        for k in keys[part::3]:
            x=load_pep(k)
            d=W/'bench'/k
            d.mkdir(exist_ok=True,parents=True)
            for seed in PEP_SEEDS:
                path=d/f'dock_{seed}.json'
                if not path.exists():
                    row,y=peptide(net,x,seed,grid)
                    center=float(np.linalg.norm((y-x.xyz).mean(axis=0)))
                    r2=row['rmsd']**2-center**2-row['fold']**2
                    check(r2>=-1e-5,'invalid orientation component')
                    write(path,dict(row=dict(row,arm='M25',centroid=center,rotation2=max(0.,r2)),world=y.tolist()))
                rows.append(read(path)['row'])
            if group!='CPSea':
                c=pep_case(k)
                if not (d/'inverse.json').exists():write(d/'inverse.json',inverse(net,c))
                make(c,d,PEP_SEEDS,[x.aa]*3,grid,net,threshold)
            status('PEP',part=part,group=group,id=k,slots=len(rows))
            verify_ownership()
    write(W/f'dock_{part}.json',rows)
    src=Source(test=True)
    boxes,_=score.pockets()
    sm_order=list(dict.fromkeys(j['pocket'] for j in jobs()))[:10]
    for k in sm_order[(part+1)%3::3]:
        c=cross_sm(src,k,boxes)
        d=W/'bench'/k
        d.mkdir(exist_ok=True,parents=True)
        make(c,d,SM_SEEDS,[4,5,6],grid,net,threshold)
        status('CROSS_PEP',part=part,pocket=k)
        verify_ownership()

def make(c,d,seeds,lengths,grid,net,threshold):
    g,fr=g_for_pep(c)
    for seed,L in zip(seeds,lengths,strict=True):
        out=d/f'generated_{seed}.json'
        if not out.exists():
            data=[]
            for pipe,mode,r,z,q in generate(net,g,L,seed,grid,threshold):
                ref=journal_mol(d/f'{pipe}_{mode}_{seed}.rdmol',world(z,q,fr))
                data.append(dict(id=c.k,seed=seed,length=L,pipe=pipe,mode=mode,file=ref,**r))
            check(len(data)==4,'generation arms')
            write(out,data)
        for r in read(out):
            check(r['seed']==seed and r['id']==c.k and len(r['seq'])==L,'slot scope')
            fixed(W/r['file']['path'],r['file']['sha256'])

def run(dev,task):
    decision=locked()
    check(torch.are_deterministic_algorithms_enabled() and not torch.backends.cuda.matmul.allow_tf32,'eval precision')
    seed_everything(642061)
    net=load_model(dev,True)
    with torch.no_grad():
        part=int(task[-1])
        if (W/f'cross_SM_{part}.json').is_file():
            # Last SM journal is only emitted after A, C and cross-SM complete.
            for name,count in [('sm_A',30),('sm_C',60),('cross_SM',10)]:
                rows=read(W/f'{name}_{part}.json')
                check(len(rows)==count,'SM journal length')
                for row in rows:
                    if name=='sm_A' or row['output']['success']:
                        ref=row['file'] if name=='sm_A' else row['files']['full']
                        fixed(W/ref['path'],ref['sha256'])
            status('SM_JOURNAL_VERIFIED',part=part)
        else:
            prev=sys.modules.pop('native',None)
            try:
                sm_slots(net,decision,part)
            finally:
                if prev is not None:sys.modules['native']=prev
        pep_slots(net,decision,part)
    verify_ownership()
    write(W/(task+'.done'),dict(checkpoint=decision['sha256'],task=task))
    status('EVALUATED',task=task)
