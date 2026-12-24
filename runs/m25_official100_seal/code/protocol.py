"""CPU: verify the preceding seals and project protein-only data into the blind run."""
from safety import *
import shutil
SEEDS=[14317,28109,46703,51971,63241,74507,85819,97127,108433,119747]
ARMS=[f'{p}_M25_{m}_D2' for p in 'BC' for m in ('NN','A3')]
def lines(p):
    with open(p) as f:
        for s in f:yield json.loads(s)
def box_check(pks):
    import numpy as np,torch
    boxes=read(checked(Q,'VINA_INPUTS.json'))['boxes']
    check(len(boxes)==len(pks)==100 and read(checked(F,'CONFIG.json'))['vina']['NA']==24,'receptor roster')
    receipts={}
    for i in range(100):
        b=boxes[str(i)]
        h=b['protein']['input_sha']
        check(h in pks,'box pocket mismatch')
        pk=pks[h]
        g=pk['graph']
        check(set(pk)=={'graph','element','frame'} and set(g['node_entity'].tolist())<={4,5}
              and (pk['element']>1).all() and torch.equal(pk['element'].float(),g['x'][:,0]),'nonprotein input')
        frame=pk['frame']
        raw=g['pos'].double()@frame['axes'].double().T+frame['origin'].double()
        mask=(pk['element']>1)&g['mask']&(g['node_entity']==4)
        xyz=raw.float().numpy()[mask.numpy()]
        check(np.isfinite(xyz).all() and b['center']==((xyz.max(0)+xyz.min(0))*.5).tolist()
              and b['size']==np.maximum(np.float32(24),np.ptp(xyz,axis=0)+12.).tolist(),'box drift '+str(i))
        p=EXT/f'scoring/P{i:03}/receptor.pdbqt'
        if i==24:check(b['receptor_sha'] is None and not p.exists(),'ID24 NA drift')
        else:fixed(p,b['receptor_sha'])
        receipts[str(i)]={k:b[k] for k in ('center','size','receptor_sha')}|{'pocket':h}
    return receipts
def npz(h):return TMP/'protein'/(h+'.npz')
def unpack(h):
    import numpy as np,torch
    with np.load(npz(h),allow_pickle=False) as z:
        g={k[2:]:torch.from_numpy(z[k]) for k in z.files if k.startswith('g_')}
        g['esm_embeddings']=None
        return dict(element=torch.from_numpy(z['element']),graph=g,
                    frame={k:torch.from_numpy(z[k]) for k in ['origin','axes']})
def proteins():
    cfg=read('CONFIG.json')
    pks={}
    for h,v in cfg['protein_npz'].items():
        fixed(npz(h),v)
        pks[h]=unpack(h)
    return pks
def project(pks):
    import numpy as np,torch
    (TMP/'protein').mkdir(exist_ok=True)
    data={}
    for h,pk in pks.items():
        g=pk['graph']
        check(g.get('esm_embeddings') is None,'non-static embedding')
        p=npz(h)
        if not p.exists():
            tmp=p.with_suffix('.part')
            with tmp.open('wb') as f:
                np.savez(f,element=pk['element'].numpy(),origin=pk['frame']['origin'].numpy(),
                         axes=pk['frame']['axes'].numpy(),**{'g_'+k:v.numpy() for k,v in g.items() if v is not None})
            tmp.replace(p)
        v=unpack(h)
        check(torch.equal(v['element'],pk['element']) and
              all(torch.equal(g[k],v['graph'][k]) for k in g if g[k] is not None) and
              all(torch.equal(v['frame'][k],pk['frame'][k]) for k in v['frame']),'protein projection')
        data[h]=sha(p)
    return data
def audit_pairs(ps,assets):
    for d in (Q,J):
        fixed(checked(d,'TASKS.jsonl'),assets['$V6/runs/'+d.name+'/TASKS.jsonl'])
    fixed(J/'TASKS.jsonl',read(checked(J,'DECISION_LOCK.json'))['tasks'])
    index=read(checked(F,'DECISION_LOCK.json'))['index']
    old={(r['arm'],r['slot']):r for r in lines(Q/'TASKS.jsonl')}
    base={r['slot']:r for r in lines(checked(L,'R1_CD_Reg/TASKS.jsonl'))}
    ed={r['slot']:r for r in lines(J/'TASKS.jsonl')}
    check(len(old)==3000 and len(base)==len(ed)==1000,'slot count')
    jobs=[]
    for s in range(1000):
        i,sd=divmod(s,10)
        h=ps[i]['pocket']
        k=(s,i,h,SEEDS[sd])
        l,j=base[s],ed[s]
        a,b,c=[old[m,s] for m in ('Base','A3_D0','A3_D2')]
        for x in (l,a,b,c,j):
            check((x['slot'],x['id'],x['pocket'],x['seed'])==k,'historical slot drift')
        bag=l['bag']
        check(bag==a['bag']==b['bag']==c['bag']==j['base']['bag'] and 2<=len(bag)<=10,'R1 bag drift')
        for label in ('input_sha','prior_sha'):
            check(l['output'][label]==a['output'][label]==b[label]==c[label]==j[label],'R1 '+label)
        check(all(x['output']['raw']['init']==j['prior_sha'] for x in (l,a,b,c)),'prior drift')
        accepted=j['use']['V7_Edit_Active']
        aa=('a'+str(s)) if b['output']['success'] else None
        check(index['A3'][s]==aa and index['Active'][s]==('e'+str(s) if accepted else aa)
              and j['base']['files']==b['files'],'v7-final decision mapping')
        jobs.append(dict(slot=s,id=i,pocket=h,seed=k[-1],bag=bag,prior=j['prior_sha'],
                         stable_id=l['output']['stable_id'],input_sha=j['input_sha']))
    pin(TMP/'bags.json',jobs)
    return digest(jobs)
def prepare():
    check(not PANEL and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU preparation only')
    verify_code()
    hooks=hook_test()
    dec=read(checked(M25,'DECISION_LOCK.json'))
    prior=read(checked(SOURCE,'CONFIG.json'))
    configs=[read(checked(d,'CONFIG.json')) for d in (Q,J,F)]
    panels=configs[-1]['panels']
    check(all(c['panels']==panels and c['seeds']==SEEDS for c in configs) and
          [len(set(panels[k])) for k in ('all','missing23','strict')]==[100,23,37],'panel mismatch')
    slots=read(checked(L,'SLOTS.json'))
    ps=slots['pockets']
    info=read(checked(L,'OFFICIAL100_POCKETS_AUDIT.json'))
    check(len(ps)==len(info['records'])==len(set(v['pocket'] for v in ps))==100 and slots['seeds']==SEEDS
          and all(v['id']==i and v['pocket']==info['records'][i]['pocket'] for i,v in enumerate(ps)),'roster mismatch')
    assets=read(checked(F,'UNIT_TESTS.json'))['assets']
    ph=info['cache_sha']
    check(ph==assets['$CACHE_ROOT/'+L.name+'/proteins.pt'],'protein SHA provenance')
    fixed(EXT/'proteins.pt',ph)
    bh=audit_pairs(ps,assets)
    import torch
    pks=torch.load(EXT/'proteins.pt',weights_only=True,map_location='cpu')
    boxes=box_check(pks)
    check(all(boxes[str(i)]['pocket']==p['pocket'] for i,p in enumerate(ps)),'receptor ID drift')
    protein_npz=project(pks)
    pin(TMP/'boxes.json',boxes)
    for key,val in IGSO.items():
        src=CACHE71/'igso_cache'/IG/key
        dst=TMP/'igso'/IG/key
        fixed(src,val)
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copyfile(src,dst)
        fixed(dst,val)
    alpha=read(S/'CONFIG.json')['alpha']['M']
    check(alpha==configs[0]['alpha']['M']==.3817202299833298,'A3 M coefficient')
    a,b=set(panels['missing23']),set(panels['strict'])
    reps=[min(set(range(100))-a-b),min(a-b),min(b-a)]
    plan=dict(training=0,tuning=0,selection=0,checkpoint=str(MODEL.relative_to(V6)),sha256=MODEL_SHA,
          threshold=dec['winner']['sm']['threshold'],editor='11+9; k=6; frozen margin, feasibility and rollback',grid='M2_OPEN_BASE',
          steps=17,A3=dict(tier='M',alpha=alpha,bondi=.9,suffix_only=True),
          proposal=dict(T=.85,top_p=.90,attempts=8,budget=25000),NN='no manual forces even on rewind',
          panels=panels,seeds=SEEDS,arms=ARMS,slots_per_arm=1000,precision='FP32 deterministic; TF32 off',
          diagnostic='D0 vs D2, no D0 scoring',representatives=reps,
          pockets=ps,protein_cache=ph,protein_npz=protein_npz,boxes_sha=digest(boxes),B_pair_digest=bh,
          vina=dict(version='1.2.5',meeko='0.7.1',seed=642014,Min=200,exhaustiveness=8,spacing=.375,cpu=1,NA=[24]),
          bootstrap=dict(n=2000,seed=642011,unit='paired pocket; all 10 slots',CI=.95),
          cases='first common successful slot per ordinary, missing23-only, strict-only stratum; no Vina',
          hooks=hooks,archive_pins={d.name:h for d,h in ROOTS.items()})
    changes={'checkpoint','sha256','threshold','arms','hooks','archive_pins'}
    check(prior['threshold']==.75 and prior['arms']==[x.replace('_M25_', '_U1_') for x in ARMS],'U1 reference arms')
    compare={k:digest(v) for k,v in prior.items() if k not in changes}
    check(set(plan)==set(prior) and all(plan[k]==prior[k] and digest(plan[k])==v for k,v in compare.items()),'U1 protocol parity')
    pin('CONFIG.json',plan)
    pin('AUDIT.json',dict(training=0,tuning=0,selection=0,checkpoint=MODEL_SHA,
        u1_config=sha(SOURCE/'CONFIG.json'),decision=sha(M25/'DECISION_LOCK.json'),identical=compare,
        declared_changes=sorted(changes),threshold=plan['threshold'],prior_threshold=prior['threshold'],
        protein_cache=ph,protein_npz=protein_npz,B_pair_digest=bh,boxes_sha=digest(boxes),
        boxes={k:dict(sha=digest(v),receptor=v['receptor_sha']) for k,v in boxes.items()},
        hooks=hooks,reference_ligand_reads=0,other_weights=0,NA=[24],passed=True))
    status('INPUTS_VERIFIED',slots=1000,boxes=100,pdbqt=99,NA=[24],representatives=reps)
if __name__=='__main__':guard(prepare,'prepare')
