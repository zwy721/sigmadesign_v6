"""No-training controls on three test_dev inputs and three non-blind short training examples."""
import safety as safe
from support import *
from v3 import base,hashes,receptor,metadata,rollout
from pep_data import bplus,pocket,scaffold,edit_input,ids,protein
from gate_m2 import inputs_equal,tree_delta
from frames import map_obs
from scipy.spatial.transform import Rotation
from dataset import Source,arm,place,NS
import runpy
observe=runpy.run_path(str(H/"code/geometry.py"))["observe"]
from objectives import noisy
import symmetry as sym

@torch.no_grad()
def parity(net,dev):
    safe.PHASE='gate'
    seed_everything(SEED25)
    ref=base(dev)
    frozen=hashes(ref)
    check(frozen==hashes(net),'frozen module mismatch')
    rng=np.random.default_rng(SEED25)
    # Only unlabelled core/graph fixtures for numerical parity. Never query decoration labels or outcomes.
    rows=roster()['test_dev'][:3]
    src=Source()
    src.allow={r['pocket'] for r in rows}
    src.test=True
    checks=[]
    for r in rows:
        pk=src.pocket(r['pocket'])
        x=src.record(r)
        rt=noisy(net,x,.05)
        link,_=src.linker(x,*rt)
        g=arm.empty_protein()
        empty=place(link.layout,NS(graph=g,xyz=g['pos']),*rt)
        _,v=src.editor(x,*rt,0,rng)
        m=src.pose(r,False).mol
        frag=sum(([i]*len(src.q[src.ids[k]]) for i,k in enumerate(x['keys'])),[])
        _,_,deco=observe(m,x['xyz'],frag,set(),pk)
        obs,e=sym.transformed(src,(link,empty,v,deco),torch.eye(3,dtype=torch.double),torch.zeros(3,dtype=torch.double))
        pred,f,h=sym.production(net,obs,e)
        old,f0,h0=sym.production(ref,obs,e)
        delta=dict(forces=tree_delta(f,f0),scalars=tree_delta(h,h0),**{k:sym.diff(b,old[k]) for k,b in pred.items()})
        check(max(delta.values())==0.,'small molecule parity '+str(delta))
        checks.append(dict(id=r['id'],errors=delta))
    safe.PHASE='train'
    return checks,frozen

@torch.no_grad()
def gates(net,lib,dev):
    precision(False)
    net.eval()
    check(safe.test_boundary()>0,'guard')
    sm,hash0=parity(net,dev)
    head=net.pep_editor_head
    rng=np.random.default_rng(2602)
    x=lib.load(lib.val[0])
    inputs=[];fields=[]
    for a in 'GWF':
        stub=bplus(pocket(x),a*x.aa,scaffold(x))
        z,_,_=edit_input(stub,1,np.random.default_rng(25),True)
        z.rec=receptor(metadata(x.key),head.esm)
        inputs.append(z.graph.to_dict())
        local,_,h=net.production([z])
        state=head.encode(h[0],local[0])
        g=state.graphs[0]
        fields.append((g.node,g.edge,g.sep,g.typ,g.src,g.dst,state.h.cpu().numpy(),state.e.cpu().numpy(),
                    head.decode(state,[20]*z.aa)[1].cpu().numpy()))
    check(all(inputs_equal(inputs[0],a) for a in inputs),'graph identity leak')
    check(all(np.array_equal(a,b) for field in fields[1:] for a,b in zip(field,fields[0])),'GWF leak')
    def predict(obs):
        local,ff,h=net.production([obs])
        state=head.encode(h[0],local[0])
        g=state.graphs[0]
        pred=dict(nodes=torch.tensor(g.node),distances=torch.tensor(g.edge[:,:25]),frames=torch.tensor(g.edge[:,25:40]),
            side=torch.tensor(g.edge[:,40:]),enc=state.h,edges=state.e)
        pred['critic'],pred['ar']=head.decode(state,obs.truth,obs.rank)
        for o in ['NC','confidence']:
            pred[o]=rollout(head,state,obs.aa,order=o,temperature=net.temperature)[1]
        return state,pred,ff
    out=[];deltas=[]
    for n in [4,5,6]:
        key=next(k for k in lib.bins[0] if lib.meta[k]['aa']==n)
        z,_,aa=edit_input(lib.load(key),1,rng,True)
        z.rec=receptor(metadata(key),head.esm)
        z.truth=aa
        z.rank=rng.permutation(n)
        state,pred,f=predict(z)
        for i in range(n):
            mod=np.where(z.rank>=z.rank[i],(np.asarray(aa)+rng.integers(1,20,n))%20,aa)
            ch=head.decode(state,mod,z.rank)[1]
            deltas.append(sym.diff(ch[i],pred['ar'][i]))
        for _ in range(3):
            q=torch.tensor(Rotation.random(random_state=rng).as_matrix())
            t=torch.tensor(rng.normal(size=3)*6)
            _,u,ff=predict(map_obs(z,lambda p:p.double()@q+t))
            errors={k:sym.diff(a,u[k]) for k,a in pred.items()}
            force=tree_delta(ff,[b@q.to(b) for b in f])
            check(max(errors.values())<1.e-5 and force<1.e-4,'SE3 '+str((force,errors)))
            out.append(dict(key=key,force=force,errors=errors))
    check(max(deltas)==0.,'decoder future leak')
    return dict(frozen=digest(hash0),frozen_diff=0.,test_dev=sm,SE3=out,stub=dict(identities='GWF',max_diff=0.),
                future=dict(sites=len(deltas),max_diff=max(deltas))),hash0
