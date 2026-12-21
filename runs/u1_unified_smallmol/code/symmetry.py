"""Test the deployed coordinate path and the geometry of each head independently."""
import copy
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from frames import map_obs
from safety import check,write
from dataset import protein, arm, place, NS
from objectives import noisy, finite, seed_everything

PROD=1e-4
INDEPENDENT=1e-5

def diff(a,b):
    finite(a,b)
    return (a-b).abs().max().item()

def transformed(src,case,q,t):
    def move(x):
        return x.double()@q+t
    link,empty,v,deco=case
    e=copy.copy(v)
    e.g=dict(v.g,pos=move(v.g['pos']))
    e.rot=q.numpy().T@v.rot
    e.T=v.T@q.numpy()+t.numpy()
    editor,e=src.editor_features(e)
    obs=[map_obs(link,move),map_obs(empty,move),editor,map_obs(deco,move),protein(e.g)]
    return obs,e

def outputs(net,obs,h,e):
    out={}
    for i,prefix in ((0,'link'),(1,'ligand_only')):
        (edge,ports),=net.linker_head([obs[i]],[h[i]])
        out[prefix+'_edges']=edge
        out[prefix+'_ports']=torch.cat(ports)
    out['critic'],out['editor']=net.editor_head([h[2]],[e])
    out['editor_geometry']=e.geo
    out['deco_probes']=obs[3].probe
    out['deco']=net.deco_head([h[3]],[obs[3]])
    out['bag']=net.bag_head([h[4]],[e.bag])
    return out

def production(net,obs,e):
    # Keep the pocket-only graph in its own forward, as in training and sampling.
    local=[];forces=[];h=[]
    for o in obs:
        (lo,),(f,),(v,)=net.production([o])
        local.append(lo)
        forces.append(f)
        h.append(v)
    return outputs(net,local,h,e),forces,h

def independent(net,obs,e,h):
    # No canonical basis, reference coordinates, or encoder on this path.
    # The distance decoder receives raw rotated FP32 core, pocket and tip arrays.
    # The editor geometry and probes have already been recomputed in world space.
    obs=list(obs)
    for i in (0,1):
        obs[i]=map_obs(obs[i],lambda x:x.float())
    return outputs(net,obs,h,e)

@torch.no_grad()
def raw_reference(net,base,o):
    graph,t=net.inputs([map_obs(o,lambda x:x.float())])
    with torch.random.fork_rng(devices=[t.device.index]):
        torch.cuda.manual_seed(20261252)
        return base(graph,t)

@torch.no_grad()
def symmetry(net,base,src,tests,seed):
    seed_everything(seed)
    rng=np.random.default_rng(seed)
    cases=[]
    for row in src.rows['train'][:3]:
        x=src.record(row)
        rt=noisy(net,x,.05)
        link,_=src.linker(x,*rt)
        g=arm.empty_protein()
        empty=place(link.layout,NS(graph=g,xyz=g['pos']),*rt)
        _,v=src.editor(x,*rt,0,rng)
        cases.append((link,empty,v,src.deco(row)))
    tests['case_ids']=[r['id'] for r in src.rows['train'][:3]]
    tests['se3']=[]
    tests['tolerance']={'production_exclusive':PROD,'fixed_scalars_exclusive':INDEPENDENT}
    tests['scope']={'frame':'entity 4 protein only, ligand-only fallback uses current atoms and tips',
                    'world_forces':'F_local @ axes.T', 'synced_stream':20261252,
                    'new_heads':'fixed scalars, no canonicalization, world probes and local health recomputed',
                    'precision':'FP64 coordinate transforms and geometry preparation, FP32 model, TF32 off'}
    for idx,case in enumerate(cases):
        inputs,e=transformed(src,case,torch.eye(3,dtype=torch.float64),torch.zeros(3,dtype=torch.float64))
        ref,f0,h0=production(net,inputs,e)
        fixed=independent(net,inputs,e,h0)
        for j in range(3):
            q=torch.from_numpy(Rotation.random(random_state=rng).as_matrix())
            t=torch.from_numpy(rng.normal(size=3)*3)
            obs,edit=transformed(src,case,q,t)
            rec=dict(case=idx,transform=j,rotation=q.tolist(),translation=t.tolist())
            tests['se3'].append(rec)
            if idx==j==0:
                ref_raw,rot_raw=[raw_reference(net,base,o) for o in (inputs[0],obs[0])]
                p=len(inputs[0].pocket_pos)
                tests['raw_frozen_background_only']=dict(
                    forces=diff(rot_raw,ref_raw@q.to(ref_raw)),
                    ligand_forces=diff(rot_raw[p:],ref_raw[p:]@q.to(ref_raw)))
            got,forces,_=production(net,obs,edit)
            prod={k:diff(got[k],v) for k,v in ref.items()}
            for name,a,b in zip(('forces','ligand_only_forces','editor_forces','deco_forces','pocket_forces'),forces,f0):
                prod[name]=diff(a,b@q.to(b))
            rec['production']=prod
            check(max(prod.values())<PROD,'production SE(3) error '+str(prod))
            unframed=independent(net,obs,edit,h0)
            ind={k:diff(unframed[k],v) for k,v in fixed.items()}
            rec['fixed_scalars']=ind
            check(max(ind.values())<INDEPENDENT,'decoder SE(3) error '+str(ind))
        write('UNIT_TESTS.json',tests)
    tests['se3_max']={name:{k:max(row[name][k] for row in tests['se3']) for k in tests['se3'][0][name]}
                      for name in ('production','fixed_scalars')}
    check(len(tests['se3'])==9,'SE(3) coverage')
