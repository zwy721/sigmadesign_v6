"""The shared decision lock must be present before any blind graph or reference result is opened."""
import safety as safe
from safety import *
CONTROLS=['P4_EMA','P3_EMA','U1']

def build_blind():
    import torch
    import audit5 as u
    safe.test_boundary()
    audit=read('SPLIT_AUDIT.json')
    fixed(W/'blind/records.json',audit['blind_digest'])
    rows=read(W/'blind/records.json')
    result={}
    for k,r in rows.items():
        fixed(Path(r['entry'][2]),r['sha256'])
        path=W/'blind'/(k+'.pt')
        if not path.exists():
            g=u.a.build(r)
            check('drop' not in g,'blind graph '+k+str(g))
            x=u.annotate(r,torch.load(u.a.graph_path(r),map_location='cpu',weights_only=False))
            tmp=path.with_suffix('.part')
            torch.save(x,tmp);tmp.replace(path)
        result[k]=sha(path)
    pin(W/'blind/meta.json',result)
    (W/'replay').mkdir(exist_ok=True)
    pin(W/'replay/lock.json',dict(decision=sha(LOCK),inputs=sha(W/'blind/meta.json')))
    status('BLIND_READY',complexes=len(rows))

def historical():
    # Hash-gated public metrics, and original high precision world coordinates from the corresponding runs.
    ref={}
    for root,checkfile,label in [(P3,archived,'EVAL_P3.json'),(P4,archive4,'EVAL_P4.json')]:
        archive=read(root/'.work/completed.json')
        check(archive['decision']==sha(checkfile('DECISION_LOCK.json')),'historical decision')
        for row in read(checkfile(label))['rows']:
            key=row['arm'],row['id'],row['seed']
            if key[0] not in CONTROLS or 'aa' not in row:continue
            f=root/'.work/replay'/f'{key[0]}_{key[1]}_{key[2]}.json'
            fixed(f,archive['files'][f.name])
            if key in ref:check(abs(ref[key][0]['rmsd']-row['rmsd'])<1.e-6,'historical disagreement')
            ref[key]=row,f
    return ref

def replay(dev,arm):
    import gc
    import torch,numpy as np
    from batch5 import precision,init,network,peptide,UnifiedModel,kabsch
    from device5 import verify
    start=time.time()
    dec=read(LOCK)
    data=read(W/'blind/meta.json')
    check(read(W/'replay/lock.json')==dict(decision=sha(LOCK),inputs=sha(W/'blind/meta.json')),'blind context')
    grid=read('CONFIG.json')['grid']
    audit=read('SPLIT_AUDIT.json')
    control=CONTROLS[ARMS.index(arm)]
    prior=historical()
    precision(False)
    out=W/'replay'
    counts=dict(fresh=0,archive=0,resumed=0)
    files={}
    def run(net,label,keys,seeds,grid,short=False):
        net.eval().requires_grad_(False)
        for i,k in enumerate(keys):
            src=W/'blind'/(k+'.pt')
            fixed(src,data[k])
            x=torch.load(src,map_location='cpu',weights_only=False)
            for seed in seeds:
                dest=out/f'{label}_{k}_{seed}.json'
                match=prior.get((label,k,seed))
                if dest.exists():
                    obj=read(dest)
                    check(obj['decision']==sha(LOCK),'replay context')
                    row=obj['row'];y=np.asarray(obj['world']);counts['resumed']+=1
                elif match:
                    old=read(match[1]);row=old['row'];y=np.asarray(old['world'])
                    check(abs(row['rmsd']-match[0]['rmsd'])<1.e-6,'baseline mismatch')
                    counts['archive']+=1
                else:
                    row,y=peptide(net,x,seed,grid)
                    counts['fresh']+=1
                check(row['id']==k and row['seed']==seed and x.key==k and x.aa==row['aa'],'slot identity')
                check(np.isfinite(y).all(),'nonfinite world coords')
                delta=y-x.xyz
                center=float(np.linalg.norm(delta.mean(0)))
                centered=float(np.sqrt(np.mean(((delta-delta.mean(0))**2).sum(1))))
                check(abs(center**2+centered**2-row['rmsd']**2)<1.e-6 and
                      abs(kabsch(y,x.xyz)-row['fold'])<1.e-6 and centered>=row['fold']-1.e-6,'world metrics')
                row=dict(row,arm=label,centroid=center,centered=centered,rotation2=max(0.,centered**2-row['fold']**2))
                if not dest.exists():
                    write(dest,dict(row=row,world=y.tolist(),decision=sha(LOCK),archived=bool(match)))
                files[dest.name]=sha(dest)
            if (i+1)%10==0 or i+1==len(keys):
                verify();status('REPLAY',model=label,done=i+1,total=len(keys))
    record=dec['arms'][arm]
    file=W/record['file']
    fixed(file,record['sha256'])
    net=init(dev,arm)
    state=torch.load(file,map_location='cpu',weights_only=False)
    check(state['arm']==arm and state['config']==dec['config'],'checkpoint context')
    net.load_state_dict(state['model'],strict=True);del state
    run(net,arm,data.keys(),PEP_SEEDS,grid)
    if arm==dec['winner']:
        extended=dict(time=torch.linspace(1.,.001,33).pow(3).tolist(),
                      noise=(.1*torch.linspace(1.,0.,33).square()).tolist())
        write(work()/'grid32.json',extended)
        run(net,arm+'_32',audit['panels']['LNR_test'],PEP_SEEDS[:1],extended,True)
    del net
    gc.collect();torch.cuda.empty_cache()
    if control=='U1':net=network(dev)
    else:
        root,manifest=(P4MODEL,archive4) if control=='P4_EMA' else (P3MODEL,archived)
        fixed(root,read(manifest('DECISION_LOCK.json'))['sha256'])
        net=UnifiedModel.load(root,dev)
        net.denoiser.diffuser._so3_diffuser.set_device(dev)
    run(net,control,data.keys(),PEP_SEEDS,grid)
    check(len(files)==6*len(data)+48*(arm==dec['winner']),'panel coverage')
    write(work()/'done.json',dict(arm=arm,decision=sha(LOCK),files=files,counts=counts,start=start,end=time.time()))
