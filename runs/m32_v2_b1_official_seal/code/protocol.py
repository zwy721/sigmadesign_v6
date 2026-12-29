"""CPU: verify the preceding seals and project protein-only data into the blind run."""
from safety import *
import shutil
SEEDS=[14317,28109,46703,51971,63241,74507,85819,97127,108433,119747]
ARMS=[f'{p}_B1_{m}_D2' for p in 'BC' for m in ('NN','A3')]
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
def prepare():
    check(not PANEL and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU preparation only')
    verify_code()
    hooks=hook_test()
    prior=read(checked(PRIOR,'CONFIG.json'))
    check(prior['seeds']==SEEDS and prior['threshold']==.79 and [len(prior['panels'][k]) for k in ('all','missing23','strict')]==[100,23,37],'CD protocol')
    jobs=read(PRIOR/'.work/bags.json')
    bh=digest(jobs)
    check(len(jobs)==1000 and bh==prior['B_pair_digest'],'R1')
    for s,x in enumerate(jobs):
        check((x['id'],x['slot'],x['pocket'],x['seed'])==(s//10,s,prior['pockets'][s//10]['pocket'],SEEDS[s%10]),'pairs')
    pin(TMP/'bags.json',jobs)
    ph=prior['protein_cache']
    fixed(EXT/'proteins.pt',ph)
    ps=prior['pockets']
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
        if not dst.exists():
            part=dst.with_suffix('.part')
            shutil.copyfile(src,part)
            part.replace(dst)
        fixed(dst,val)
    alpha=read(S/'CONFIG.json')['alpha']['M']
    check(alpha==prior['A3']['alpha']==.3817202299833298,'M tier')
    check(prior['protein_npz']==protein_npz and digest(boxes)==prior['boxes_sha'],'protein or boxes mismatch')
    plan=dict(prior,checkpoint=str(MODEL.relative_to(V6)),sha256=MODEL_SHA,arms=ARMS,hooks=hooks,
        archive_pins={d.name:h for d,h in ROOTS.items()},pb308=read('PB_PROTOCOL.json'))
    changes={'checkpoint','sha256','arms','hooks','archive_pins','pb308'}
    check(all(plan[k]==prior[k] for k in prior if k not in changes),'protocol mismatch')
    pin('CONFIG.json',plan)
    pin('AUDIT.json',dict(training=0,tuning=0,selection=0,checkpoint=MODEL_SHA,
        m25_config=sha(PRIOR/'CONFIG.json'),decision=sha(M29/'DECISION_LOCK.json'),
        identical=sorted(set(prior)-changes),protocol_sha=sha(R/'PB_PROTOCOL.json'),
        protein_cache=ph,protein_npz=protein_npz,B_pair_digest=bh,boxes_sha=digest(boxes),
        boxes={k:dict(sha=digest(v),receptor=v['receptor_sha']) for k,v in boxes.items()},
        hooks=hooks,reference_ligand_reads_CD100=0,other_weights_CD100=0,NA=[24],passed=True))
    status('INPUTS_VERIFIED',slots=1000,boxes=100,pdbqt=99,NA=[24],representatives=plan['representatives'])
if __name__=='__main__':guard(prepare,'prepare')
