"""Replay just Bplus_NoInter. Use P2's original training loop, input digests and RNG.
Verify eight endpoints before capturing the four 18-state trajectories."""
from safety import *
from device_p2 import exclusive,setup,verify_ownership
from unittest.mock import patch
import shutil
P2=Path(os.environ['P2'])
CASES=[TRAIN[j] for j in (1,4,6,7)]
ARM='Bplus_NoInter'

def inputs():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU entry')
    fixed(P2/'ARTIFACTS.sha256','b7ba839e2bf12fe2ac10b4697db34f230d6942a39f76f03d56b1c9a28809043e')
    for line in (P2/'ARTIFACTS.sha256').read_text().splitlines():
        h,f=line.split()
        fixed(P2/f,h)
    # The unmodified P2 writer hashes this local mirror when closing the run.
    shutil.copyfile(P2/"CONFIG.json",R/"CONFIG.json")
    cfg=read(P2/'CONFIG.json')
    fixed(P2/'.work/graphs.pt',cfg['graph_sha'])
    check(verify_inputs()==cfg['inputs'] and cfg['train']==TRAIN and cfg['steps']==1200 and cfg['ema']==.99,'P2 inputs')
    check([cfg['seeds'][k][0] for k in CASES]==[642026,642037,642041,642042],'case seeds')
    refs=read(P2/'OVERFIT_P2.json')['arms'][ARM]
    for r in refs['steps']['1200']['rows'][::3]:
        fixed(slot(r['id']),r['slot_sha'])
    shutil.copytree(K/'v7_1b_deco_v2_probe/igso_cache',W/'igso',dirs_exist_ok=True)
    return cfg,refs
def slot(k):return P2/'.work'/f'{ARM}_1200_{k}_0.json'

def run(dev,cfg,refs):
    import numpy as np,torch,run_p2,native
    from geometry import metrics
    from covalent import precalc
    data=torch.load(P2/'.work/graphs.pt',map_location='cpu',weights_only=False)
    for ex in data.values():
        for m in ('Bplus','C'):
            x=ex[m]
            x.constants=precalc(x,dev)
    def end(net,data,cfg,mode,arm,step,allseeds):
        net.eval()
        # There is no early stopping. P2 resets every optimization-step RNG independently.
        if step!=1200:return []
        check(mode=='Bplus' and arm==ARM and not net.backbone.ligand_ligand_interactions,'arm')
        d=net.denoiser
        def replay(k,collect):
            x=data[k][mode]
            native.seed_everything(cfg['seeds'][k][0])
            raw=[]
            transform=d._apply_transformations
            def tap(*args,**kw):
                z=transform(*args,**kw)
                if collect:raw.append(z[x.P:x.P+x.N].detach().clone())
                return z
            with patch.object(d,'_apply_transformations',tap):
                last=native.trajectory(net,[x],cfg['grid'])[0]
            final=(last.double()@x.axes.T+x.origin).numpy()
            if collect:
                check(len(raw)==18,'17 steps')
                stack=torch.stack([(v*native.SCALE).cpu()+x.graph.pocket_com for v in raw])
                world=np.stack([(v.double()@x.axes.T+x.origin).numpy() for v in stack])
                check(np.isfinite(world).all() and np.array_equal(final,world[-1]),'recorded endpoint')
                return world
            return final
        checks={}
        for k,ref in zip(TRAIN,refs['steps']['1200']['rows'][::3],strict=True):
            check(ref['id']==k and ref['seed']==cfg['seeds'][k][0],'reference index')
            x=data[k][mode]
            pred=replay(k,False)
            tar=np.array(read(slot(k))['world'])
            err=float(np.linalg.norm(pred-tar,axis=1).max())
            r=metrics(pred,x.xyz,x.ix)
            delta=abs(r['rmsd_A']-ref['rmsd_A'])
            checks[k]=dict(rmsd_A=r['rmsd_A'],ref_rmsd_A=ref['rmsd_A'],delta_rmsd_A=delta,
                max_atom_error_A=err,seed=ref['seed'],reference_sha256=ref['slot_sha'])
            write(W/'endpoints.json',checks)
            status('P2_PARITY',id=k,err=err,rmsd_delta=delta)
            check(max(delta,err)<1e-4,'P2 endpoint '+k)
            verify_ownership()
        for k in CASES:
            y=replay(k,True)
            err=float(np.linalg.norm(y[-1]-np.array(read(slot(k))['world']),axis=1).max())
            check(err<1e-4,'P2 recorded coordinates')
            checks[k].update(captured=True,n_frames=len(y),captured_max_A=err)
            np.save(W/(k+'.npy'),y,allow_pickle=False)
            status('CAPTURED',id=k,frames=len(y),max_A=err)
        write(W/'pep_check.json',checks)
        return list(checks.values())
    with patch.object(run_p2,'evaluate',end):
        run_p2.train_arm(dev,data,cfg,ARM)
    result=read(W/(ARM+'.json'))
    order=hashlib.sha256(json.dumps([v[1:3] for v in result['history']]).encode()).hexdigest()
    check(order==refs['batch_order_sha'] and len(result['history'])==1200,'P2 batch stream')
    drift=max(abs(x['objective']-y['objective']) for x,y in zip(result['monitor'],refs['monitor'],strict=True))
    write(W/'trained.json',dict(steps=1200,order_sha256=order,monitor_max_delta=drift,ema=.99,arm=ARM,weights_saved=False))
if __name__=='__main__':
    import device_p2
    device_p2.RECORD='.work/device_pep.json'
    cfg,refs=inputs()
    if not (W/'trained.json').exists():
        with exclusive() as card:run(setup(card),cfg,refs)
        status('RELEASED',physical=card['physical'])
    fixed(U1,HASHES[U1])
