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
PARITY_LIMITS=dict(parameter_max_abs=0.,output_max_abs=1.e-5,cosine_min=.999999)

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
        step0_limits=PARITY_LIMITS,phase='preflight')

def delta(a,b):
    finite(a,b)
    return float((a-b).abs().max())

@torch.no_grad()
def parity(net,base,obs,report):
    import hashlib
    graph,t=net.inputs(obs)
    values=dict(net.backbone.named_parameters())
    refs=dict(base.named_parameters())
    check(values.keys()==refs.keys(),'backbone parameter schema mismatch')
    def exact(a,b):
        return a.dtype==b.dtype and a.shape==b.shape and torch.equal(
            a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8))
    differing=[k for k in refs if not exact(values[k],refs[k])]
    unmatched=[k for k,v in base.named_buffers() if not exact(v,dict(net.backbone.named_buffers())[k])]
    out=dict(nodes=len(graph.x),train_ids=[0,1,2],t=t.tolist(),limits=PARITY_LIMITS,
             parameter_tensors=len(refs),parameter_count=sum(v.numel() for v in refs.values()),
             differing_parameters=differing,parameters_bitwise=not differing,unmatched_buffers=unmatched,
             parameter_max_abs=max((delta(values[k],refs[k]) for k in differing),default=0.))
    report['step0']=out
    check(not differing and out['parameter_max_abs']==0.,'EMA parameter mismatch')
    check(not unmatched,'EMA buffer mismatch')
    def digest_graph(b):
        h=hashlib.sha256()
        for k in ('x','pos_t','pos_0','edge_index','edge_entity','edge_attr','node_entity','mask','batch'):
            h.update(b[k].cpu().contiguous().numpy().tobytes())
        h.update(t.cpu().numpy().tobytes())
        return h.hexdigest()
    out['input_sha256']=digest_graph(graph)
    def run(model,frozen):
        model.eval().requires_grad_(not frozen)
        backbone=base if model is base else model.backbone
        acts={}
        def tap(key):
            def hook(_,args,y):
                v=y if torch.is_tensor(y) else y.embedding
                acts[key]=v.detach().clone()
            return hook
        hooks=[m.register_forward_hook(tap(k)) for k,m in
              [('edge_degree',backbone.edge_degree_embedding),*[(f'block_{j}',b) for j,b in enumerate(backbone.blocks)],
               ('norm',backbone.norm)]]
        def scalar(_,args):acts['scalar']=args[0].embedding[:,0,:].clone()
        hooks.append(backbone.force_block.register_forward_pre_hook(scalar))
        try:
            seed_everything(SEED)
            b=graph.clone()
            check(digest_graph(b)==out['input_sha256'],'parity input mismatch')
            if model is base:
                f=base(b,t)
                h=acts['scalar']
            else:
                f,h=net(b,t,return_both=True)
                check(exact(h,acts['scalar']),'scalar tap differs from force input')
            finite(f,h)
            return f,h,acts
        finally:
            for hook in hooks:hook.remove()
    def compare(pair,ref):
        result={}
        for name,a,b in zip(('forces','scalars'),pair[:2],ref[:2]):
            u=a.flatten().double()
            v=b.flatten().double()
            cos=torch.dot(u,v)/(u.norm()*v.norm())
            finite(cos)
            result[name]=dict(max_abs=delta(a,b),cosine=float(cos),bitwise=exact(a,b))
        result['layer_max_abs']={k:delta(v,ref[2][k]) for k,v in pair[2].items()}
        return result
    frozen_ref=run(base,True)
    frozen=run(net,True)
    out['eval_frozen_no_grad']=compare(frozen,frozen_ref)
    del frozen
    out['original_repeat']=compare(run(base,True),frozen_ref)
    out['eval_trainable_no_grad']=compare(run(net,False),frozen_ref)
    out['frozen_repeat']=compare(run(net,True),frozen_ref)
    net.requires_grad_(True)
    names=('forces','scalars')
    out['forces'],out['scalars']=[out['eval_trainable_no_grad'][k]['max_abs'] for k in names]
    out['bitwise']=all(out['eval_trainable_no_grad'][k]['bitwise'] for k in names)
    out['passed']=all(out[k][n]['max_abs']<=PARITY_LIMITS['output_max_abs']
                      and out[k][n]['cosine']>=PARITY_LIMITS['cosine_min']
                      for k in ('eval_frozen_no_grad','eval_trainable_no_grad','frozen_repeat') for n in names)
    drift=lambda mode:any(not out[mode][k]['bitwise'] for k in names)
    if drift('original_repeat'):
        note='The frozen reference itself varies across identical forwards. Parameter drift excluded. Operator cause unresolved.'
    elif drift('eval_frozen_no_grad') or drift('frozen_repeat'):
        note='FP32 residual also observed under matched freezing. Cannot attribute it exclusively to requires_grad.'
    elif drift('eval_trainable_no_grad'):
        note='Residual only with trainable parameters in this comparison. Compatible with dispatch dependence.'
    else:
        note='No discrepancy reproduced under the paired controls. Prior residual cause not isolated.'
    out['interpretation']=note
    check(out['passed'],'step-0 FP32 equivalence failed')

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
        parity(net,base,obs,out)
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
