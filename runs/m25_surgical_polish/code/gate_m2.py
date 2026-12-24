"""All checks use the deployed feature path. No optimizer steps."""
from pep_data import *
from model_m2 import load_model,UnifiedModel,features,autoreg
from objectives import noisy
from objectives import seed_everything
BASE_SEED=642251
from dataset import arm,place
from frames import map_obs
from scipy.spatial.transform import Rotation
from train import trajectory
from concurrent.futures import ThreadPoolExecutor
import symmetry as sym

def tree_delta(a,b):
    if isinstance(a,(tuple,list)):
        return max(tree_delta(u,v) for u,v in zip(a,b,strict=True))
    return sym.diff(a,b)

def inputs_equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(inputs_equal(a[k],b[k]) for k in a)
    return a==b

@torch.no_grad()
def masked(lib,net):
    fields=[]
    x=lib.load(lib.val[0])
    graphs=[];noisy_graphs=[]
    for aa in 'GWF':
        q=bplus(pocket(x),aa*x.aa,scaffold(x))
        v=edit_input(q,1,np.random.default_rng(45),True)[0]
        check(v.seq=='A'*x.aa,'mask')
        graphs.append(v.graph.to_dict())
        a=v.graph.clone()
        a.ref_pos[:v.P+v.N]+=torch.from_numpy(np.random.default_rng(17).normal(0,.3,(v.P+v.N,3))).to(a.ref_pos)
        noisy_graphs.append(a.to_dict())
        local,_,h=net.production([v])
        fields.append((*net.pep_editor_head.inputs(h[0],local[0]),*net.pep_editor_head(h,local)))
    check(all(inputs_equal(graphs[0],g) for g in graphs[1:]),'stub identity leak')
    check(all(torch.equal(u,v) for row in fields[1:] for u,v in zip(row,fields[0])),'feature leakage')
    check(all(inputs_equal(noisy_graphs[0],g) for g in noisy_graphs[1:]),'post-noise stub leak')
    check(features(local[0])[0].shape==(x.aa,89),'cone dimensions')
    return dict(noisy_equal=True,cone_width=89,cone_cross_AR_max=0.,residues=['Gly','Trp','Phe'],atoms=len(graphs[0]['x']),equal=True,fields=sorted(graphs[0]))

@torch.no_grad()
def parity(dev,net,data):
    seed_everything(BASE_SEED)
    src,lib=data.src,data.lib
    ref=load_model(dev)
    rng=np.random.default_rng(BASE_SEED)
    out=[]
    def rotations():
        for _ in range(3):
            yield torch.from_numpy(Rotation.random(random_state=rng).as_matrix()),torch.from_numpy(rng.normal(size=3)*5)
    for row in src.rows['train'][:3]:
        x=src.record(row)
        rt=noisy(net,x,.05)
        link,_=src.linker(x,*rt)
        g=arm.empty_protein()
        empty=place(link.layout,NS(graph=g,xyz=g['pos']),*rt)
        _,v=src.editor(x,*rt,0,rng)
        case=(link,empty,v,src.deco(row))
        obs,e=sym.transformed(src,case,torch.eye(3,dtype=torch.float64),torch.zeros(3,dtype=torch.float64))
        pred,f,h=sym.production(net,obs,e)
        base,bf,bh=sym.production(ref,obs,e)
        init=dict(forces=tree_delta(f,bf),scalars=tree_delta(h,bh),**{k:sym.diff(t,base[k]) for k,t in pred.items()})
        check(max(v for k,v in init.items() if k!='bag')==0.,'frozen FP32 mismatch')
        record=dict(id=row['id'],kind='SM',step0=init,se3=[])
        for q,t in rotations():
            u,c=sym.transformed(src,case,q,t)
            new,ff,_=sym.production(net,u,c)
            record['se3'].append(dict(force=tree_delta(ff,[b@q.to(b) for b in f]),
                heads={k:sym.diff(y,new[k]) for k,y in pred.items()}))
        out.append(record)
    def pep_run(obs,pk):
        local,ff,h=net.production([obs])
        _,pf,hp=net.production([pk])
        c,a=net.pep_editor_head(h,local)
        logits=net.pep_bag_head(hp,[ids(obs.seq)],[obs.aa])
        return dict(critic=c,aa_editor=a,pep_bag=logits,contacts=features(local[0])[0],ar=autoreg(net,obs)[1]),ff+pf
    for length in range(4,7):
        k=next(q for q in lib.bins[0] if lib.meta[q]['aa']==length)
        v=lib.load(k)
        obs=edit_input(v,1,rng,True)[0]
        pk=protein(pocket(v))
        pred,f=pep_run(obs,pk)
        record=dict(id=k,kind='pep',se3=[])
        for q,t in rotations():
            def move(x):return x.double()@q+t
            new,ff=pep_run(map_obs(obs,move),map_obs(pk,move))
            record['se3'].append(dict(force=tree_delta(ff,[b@q.to(b) for b in f]),
                heads={name:sym.diff(a,new[name]) for name,a in pred.items()}))
        out.append(record)
    return out
