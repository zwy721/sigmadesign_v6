"""All checks use the deployed feature path. No optimizer steps."""
from batches import *
from pep_data import *
from model_m1 import load_model,UnifiedModel,features
from objectives import noisy
from dataset import arm,place
from frames import map_obs
from scipy.spatial.transform import Rotation
from train import trajectory
from score_pep import plan,dispatch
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

def masked(lib):
    x=lib.load(lib.val[0])
    graphs=[]
    for aa in 'GWF':
        q=bplus(pocket(x),aa*x.aa,scaffold(x))
        v=edit_input(q,1,np.random.default_rng(45),True)[0]
        check(v.seq=='A'*x.aa,'mask')
        graphs.append(v.graph.to_dict())
    check(all(inputs_equal(graphs[0],g) for g in graphs[1:]),'stub identity leak')
    return dict(residues=['Gly','Trp','Phe'],atoms=len(graphs[0]['x']),equal=True,fields=sorted(graphs[0]))

@torch.no_grad()
def parity(dev,net,data):
    seed_everything(BASE_SEED)
    src,lib=data.src,data.lib
    ref=UnifiedModel.load(U1,dev)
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
        check(max(init.values())<=1.e-5,'U1 FP32 mismatch')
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
        return dict(critic=c,aa_editor=a,pep_bag=logits,contacts=features(local[0])),ff+pf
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

def report_grad(net,stage):
    rows={}
    names=['pep_editor_head','pep_bag_head']
    if stage==2:names+=['backbone','editor_head','linker_head','bag_head','deco_head']
    for k in names:
        ps=list(getattr(net,k).named_parameters())
        g=[p.grad for n,p in ps]
        nnz=torch.stack([v.abs().amax() for v in g if v is not None])
        finite(nnz)
        rows[k]=dict(tensors=len(ps),nonzero=int((nnz>0).sum()),norm=norm(g))
        check(rows[k]['norm']>0,'unreachable '+k)
        if stage==1:check(rows[k]['nonzero']==len(ps),'head gradient '+k)
    return rows

def stress(net,data,micro):
    lib,src=data.lib,data.src
    net.stage(1)
    batch=data[1]
    backward(net,src,batch,0,micro,True)
    pre=report_grad(net,1)
    clear(net)
    net.stage(2)
    # Four largest graphs plus largest known small-molecule fragment-count bin.
    top=lib.ordered[:4]
    largest=sorted(lib.bins[0]+lib.bins[1],key=lambda k:lib.meta[k]['edges'],reverse=True)[:4]
    rows=src.largest[:12]
    alpha=calibrate(net,lib,micro)
    torch.cuda.reset_peak_memory_stats()
    rng=np.random.default_rng(BASE_SEED)
    for j,name in enumerate(TASKS):
        batch=data.prepare(N1+j+1,rng,top,largest,top,rows,name)
        if j:batch.tasks={name:rows[4:]}
        backward(net,src,batch,alpha['alpha'],micro,True)
    post=report_grad(net,2)
    peak=torch.cuda.max_memory_allocated()/2**30
    clear(net)
    check(peak<70.,'out of memory reserve')
    return dict(micro=micro,stage1=pre,stage2=post,peak_GiB=peak,worst=top,SM_fragments=10),alpha

@torch.no_grad()
def smoke(net,lib,grid):
    cases=[]
    with ThreadPoolExecutor(max_workers=5) as workers:
        for i,(k,(code,seq)) in enumerate(lib.smoke):
            x=lib.load(k)
            seed_everything(BASE_SEED+i)
            z=bplus(pocket(x),seq)
            y=trajectory(net,[z],grid=grid)[0]
            bb=scaffold(z,y.double().cpu().numpy())
            mol,_=graft(seq,bb,set(range(len(seq))))
            world=mol.GetConformer().GetPositions()@x.axes.numpy().T+x.origin.numpy()
            folder=W/'smoke'/code
            plan(folder,W/(k+'.pdb'),dict(mol=put(mol,world)),x.origin.flatten())
            cases.append((code,k,len(seq),workers.submit(dispatch,folder)))
        rows=[]
        for code,k,n,f in cases:
            res=f.result()
            q=res['results']['mol']
            check(q['status']=='OK','smoke '+code+' '+str(q.get('reason')))
            rows.append(dict(LNR_nonpanel=code,train_pocket=k,length=n,Score=q['before'][0],Min=q['after'][0],
                             meeko=res['meeko'],vina=res['vina']))
    check(len(rows)==5,'smoke coverage')
    return rows

def gate(dev,net,data,grid):
    out=dict(passed=False,split=sha(R/'SPLIT_AUDIT.json'),init=SHA,tf32=False,AMP=False)
    def save():write('GATE0_M1.json',out)
    out['full_mask']=masked(data.lib)
    out['transforms']=parity(dev,net,data)
    rows=[t for r in out['transforms'] for t in r['se3']]
    out['max_force']=max(t['force'] for t in rows)
    out['max_head']=max(max(t['heads'].values()) for t in rows)
    save()
    check(len(rows)==18 and out['max_force']<1e-4 and out['max_head']<1e-5,'SE(3) gate')
    status('SYMMETRY_PASS',max_force=out['max_force'],max_head=out['max_head'])
    for micro in (4,2,1):
        try:
            seed_everything(BASE_SEED)
            out['stress'],out['calibration']=stress(net,data,micro)
            break
        except RuntimeError as e:
            if not oom_error(e) or micro==1:raise
            recovery('stress',micro=micro,error=str(e)[:120])
        clear(net)
    save()
    status('GRADIENT_MEMORY_PASS',micro=micro,peak_GiB=out['stress']['peak_GiB'])
    net.stage(0)
    out['smoke']=smoke(net,data.lib,grid)
    out['passed']=True
    save()
    status('GATE_PASS',smoke=len(out['smoke']))
    return out
