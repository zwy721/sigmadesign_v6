"""No optimization before the exact, symmetry, backpropagation and memory gates."""
import copy, os, dataclasses
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from safety import R, CKPT, TMP, read, write, check, status, sha
from unified_model import UnifiedModel, soft_ports
from dataset import Source, protein, probes
from objectives import (finite,seed_everything,noisy,norm,gradient_report,pose,linker_task,
                        editor_task,deco_task,bag_task)
from runtime import verify_ownership

SEED=20261221
TOL=1.e-4

def serial(v):
    if dataclasses.is_dataclass(v): return serial(dataclasses.asdict(v))
    if isinstance(v,dict): return {str(k):serial(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return list(map(serial,v))
    if torch.is_tensor(v): return v.tolist()
    if isinstance(v,(str,int,float,bool)) or v is None: return v
    return str(v)

def config(net):
    p=os.path.join(os.environ['SIGMADESIGN_ROOT'],'upstream/SigmaDock/src/sigmadock')
    return dict(ema_sha256=sha(CKPT),hp=serial(net.hp),
        original_ligand_ligand_interactions=net.backbone.ligand_ligand_interactions,
        backbone_parameters=net.backbone.num_params,
        parameters={k:sum(p.numel() for p in m.parameters()) for k,m in net.named_children()},
        upstream={k:sha(os.path.join(p,k)) for k in ('diff/denoiser.py','diff/criterion.py','net/model.py','trainer.py')},
        score_loss='mean_mol sum_frag (2 ||sT-sT*||^2 / scaling_T^2 + 0.5 ||sR-sR*||_F^2 / scaling_R^2) / nfrag',
        criterion='native SigmaDockDenoiser.compute_losses and scaled_fragmented_loss. criterion.scale_rotational_score is unused upstream.',
        precision='FP32, deterministic, TF32 off',seed=SEED,stage1_steps=4000,stage2_steps=12000,
        validation_interval=2000,lr_warmup=500,ema_decay=.999,lr_stage1=.0003,
        lr_stage2=[.00002,.00015],lr_floor=.000001,clip=1.,weight_decay=.0001,batch=16,
        stage2_weights=[1.,.6,.5,.4,.3],bag_backbone='detach',bag_drop=.10,bag_noise_A=.04,
        linker_labels='observed T_t,R_t only, joint port RMS tip to opposite site, softmax tau=0.35 A',
        se3='3 train complexes x 3 independent SE(3) transforms, direct FP32 outputs, no pose alignment, matched random edge frames',
        clash='t<=0.25, 0.90 Bondi inter and hop>=3 intra, squared overlap per heavy atom',
        selection='both fixed val pose ratios <=1.05, then minimize mean relative CE of linker, critic/editor, deco',
        phase='preflight')

def delta(a,b):
    finite(a,b)
    return float((a-b).abs().max())

@torch.no_grad()
def parity(net,base,obs):
    graph,t=net.inputs(obs)
    ref=[]
    def record(_,args):
        ref.append(args[0].embedding[:,0,:].clone())
    handle=base.force_block.register_forward_pre_hook(record)
    try:
        seed_everything(SEED)
        raw=base(graph.clone(),t)
    finally:
        handle.remove()
    seed_everything(SEED)
    f,h=net(graph.clone(),t,return_both=True)
    return dict(forces=delta(f,raw),scalars=delta(h,ref[0]),nodes=len(f),
                bitwise=bool(torch.equal(f.view(torch.int32),raw.view(torch.int32)) and
                             torch.equal(h.view(torch.int32),ref[0].view(torch.int32))))

def rigid_obs(o,q,t):
    v=copy.copy(o)
    v.graph=o.graph.clone()
    def xyz(x):return (x.double()@q+t).float()
    v.graph.ref_pos=xyz(o.graph.ref_pos)
    for k in ('core_pos','pocket_pos','tips','tip'):
        if hasattr(o,k):
            setattr(v,k,xyz(getattr(o,k)))
    if hasattr(o,'probe'):
        v.probe,_=probes(v,v.raw)
    return v

@torch.no_grad()
def heads(net,src,case,q,t):
    link,editor,deco=case
    li=rigid_obs(link,q,t)
    d=rigid_obs(deco,q,t)
    e=copy.copy(editor)
    e.g=dict(e.g,pos=(editor.g['pos'].double()@q+t).float())
    e.center=e.g['pos'][e.g['node_entity']==4].mean(0).numpy()
    e.T=(editor.T@q.numpy()+t.numpy()).astype('f')
    e.rot=(q.numpy().T@editor.rot).astype('f')
    oi,e=src.editor_features(e)
    pg=protein(e.g)
    seed_everything(SEED+31)
    (f,),hidden=net.encode([li])
    (edge,port),=net.linker_head([li],hidden)
    _,hs=net.encode([oi,d,pg])
    c,x=net.editor_head([hs[0]],[e])
    de=net.deco_head([hs[1]],[d])
    bag=net.bag_head([hs[2]],[e.bag])
    return dict(forces=f,link_edges=edge,link_ports=torch.cat(port),critic=c,editor=x,deco=de,bag=bag)

@torch.no_grad()
def symmetry(net,src,tests):
    rng=np.random.default_rng(SEED)
    cases=[]
    for row in src.rows['train'][:3]:
        x=src.record(row)
        rt=noisy(net,x,.05)
        l,edges=src.linker(x,*rt)
        _,v=src.editor(x,*rt,0,rng)
        cases.append((l,v,src.deco(row)))
    tests['case_ids']=[r['id'] for r in src.rows['train'][:3]]
    tests['se3']=[]
    tests['tolerance']=TOL
    for idx,case in enumerate(cases):
        ref=heads(net,src,case,torch.eye(3,dtype=torch.float64),torch.zeros(3,dtype=torch.float64))
        for j in range(3):
            q=torch.from_numpy(Rotation.random(random_state=rng).as_matrix())
            t=torch.from_numpy(rng.normal(size=3)*3)
            got=heads(net,src,case,q,t)
            expected=ref['forces']@q.to(ref['forces'])
            err={k:delta(got[k],expected if k=='forces' else v) for k,v in ref.items()}
            P=len(case[0].pocket_pos)
            err['ligand_forces']=delta(got['forces'][P:],expected[P:])
            tests['se3'].append(dict(case=idx,transform=j,rotation=q.tolist(),translation=t.tolist(),max_abs=err))
            check(max(err.values())<TOL,'SE(3) error over limit '+str(err))

def stress(net,src,tests,micro):
    seed_everything(SEED+17)
    rng=np.random.default_rng(SEED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net.train().requires_grad_(True)
    net.zero_grad(set_to_none=True)
    p=list(net.backbone.parameters())
    largest=src.largest[:micro]
    examples=[src.pose(r) for r in largest]
    anch,clash=pose(net,examples,np.linspace(.08,.24,micro))
    a=norm(torch.autograd.grad(anch,p,allow_unused=True,retain_graph=True))
    b=norm(torch.autograd.grad(clash,p,allow_unused=True,retain_graph=True))
    check(min(a,b)>0,'cannot calibrate Bondi gradients')
    coeff=.10*a/b
    ratio=coeff*b/a
    check(.05<=ratio<=.20,'Bondi gradient ratio')
    tests['calibration']=dict(native=a,bondi=b,weight=coeff,gradient_ratio=ratio)
    (anch+coeff*clash).backward()
    cd=[src.record(r) for r in largest]
    for loss in (lambda:linker_task(net,src,cd,rng),
                 lambda:linker_task(net,src,[src.geom_record(rng)],rng),
                 lambda:editor_task(net,src,largest,[1,2,0,1][:micro],rng,'train'),
                 lambda:deco_task(net,src,largest,rng),lambda:bag_task(net,src,largest,rng)):
        v=loss()
        finite(v)
        v.backward()
    tests['gradients']=gradient_report(net)
    torch.cuda.synchronize()
    tests['stress']=dict(micro=micro,N=[int(r['n']) for r in largest],
                         native_fragment_counts=[x.nfrag for x in examples],
                         peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                         peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    check(max(tests['stress']['N'])==10 and tests['stress']['peak_reserved_GiB']<70,'peak memory gate')
    net.zero_grad(set_to_none=True)
    verify_ownership()

def gate(dev,audit):
    out=dict(passed=False,split=audit,step0=None,se3=None,gradients=None,stress=None)
    write('UNIT_TESTS.json',out)
    status('GATE0')
    seed_everything(SEED)
    try:
        src=Source()
        net,base=UnifiedModel.initial(src.arr)
        net.eval().to(dev)
        net.denoiser.diffuser._so3_diffuser.set_device(dev)
        base.to(dev)
        cfg=config(net)
        write('CONFIG.json',cfg)
        obs=[]
        for row in src.rows['train'][:3]:
            x=src.record(row)
            obs.append(src.linker(x,*noisy(net,x,.1))[0])
        out['step0']=parity(net,base,obs)
        check(out['step0']['bitwise'] and out['step0']['forces']==out['step0']['scalars']==0.,'step-0 mismatch')
        del base
        write('UNIT_TESTS.json',out)
        status('SYMMETRY',step0=out['step0'])
        symmetry(net,src,out)
        status('GRADIENT_MEMORY')
        micro=read(TMP/'micro.json') if (TMP/'micro.json').exists() else 4
        stress(net,src,out,micro)
        cfg.update(bondi_weight=out['calibration']['weight'],micro=micro,phase='passed')
        write('CONFIG.json',cfg)
        out['passed']=True
        return net,src,cfg
    finally:
        write('UNIT_TESTS.json',out)
