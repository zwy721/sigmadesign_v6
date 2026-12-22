"""No update. Isolate differentiation flags from edge effects in P1's frozen step-0 reference."""
from safety import *
import device_p2 as scheduler

def compare(dev,info,cfg):
    from stats_p2 import slot
    from interfrag import load
    from native import seed_everything,trajectory,finite
    import numpy as np,torch
    data=torch.load(W/'graphs.pt',map_location='cpu',weights_only=False)
    original=read(I/'OVERFIT_P1.json')['step0']['C']
    net=load(dev,False).eval()
    records=[]
    def err(u,v):return float(np.abs(u-v).max())
    for k,archived in zip(TRAIN,original,strict=True):
        seed=cfg['seeds'][k][0]
        check(k==archived['id'] and seed==archived['seed'],'paired seed')
        source=read(I/'.work'/f'C_initial_0_{k}_0.json')
        check(all(archived[t]==v for t,v in source['row'].items()),'P1 history')
        old=np.asarray(source['world'])
        on=np.asarray(read(slot('C_Inter',0,k,0))['world'])
        x=data[k]['C']
        def off(flag):
            net.backbone.requires_grad_(flag)
            seed_everything(seed)
            y=trajectory(net,[x],cfg['grid'])[0]
            finite(y)
            return (y.double()@x.axes.T+x.origin).numpy()
        active=off(True)
        frozen=off(False)
        def rmsd(z):return float(np.sqrt(np.square(z-x.xyz).sum(1).mean()))
        row=dict(id=k,seed=seed,on_vs_off_same_flags=err(on,active),off_flags_only=err(active,frozen),
                 frozen_vs_P1=err(frozen,old),on_vs_P1=err(on,old),
                 same_flags_RMSD_delta_A=rmsd(on)-rmsd(active),flags_RMSD_delta_A=rmsd(active)-rmsd(frozen),
                 frozen_RMSD_delta_A=rmsd(frozen)-rmsd(old),archived_sha=sha(I/'.work'/f'C_initial_0_{k}_0.json'))
        records.append(row)
        scheduler.verify_ownership()
        status('RECHECK',id=k,edge=row['on_vs_off_same_flags'],flag=row['off_flags_only'],archive=row['frozen_vs_P1'])
    peaks={k:max(abs(r[k]) for r in records) for k in records[0] if k not in ('id','seed','archived_sha')}
    write('INITIAL_RECHECK.json',dict(comparisons=records,max_abs=peaks,mode='C',A3=False,training=0,optimizer_steps=0,
          uuid=info['uuid'],grid=cfg['grid'],units='Angstrom, max component unless RMSD',eval=True,torch_no_grad=True))
    status('RECHECK_DONE',**peaks)
if __name__=='__main__':
    cfg=read('CONFIG.json')
    gate=read('INTERFRAG_GATE.json')
    check(not scheduler.SECOND and not os.environ['CUDA_VISIBLE_DEVICES'],'single GPU')
    check(gate['passed'] and cfg['inputs']==verify_inputs(),'preflight')
    fixed(R/'CONFIG.json',gate['config_sha'])
    fixed(W/'graphs.pt',cfg['graph_sha'])
    check(all(read(W/f'{a}.json')['config']==gate['config_sha'] for a in ARMS),'incomplete')
    scheduler.RECORD='DEVICE_VERIFY.json'
    with scheduler.exclusive() as d:compare(scheduler.setup(d),d,cfg)
    fixed(U1,HASHES[U1])
    status('RELEASED',physical=d['physical'])
