"""One weight per process. The only ligand graphs are regenerated from topology."""
from safety import *
from network import b1net
import random,numpy as np
from rdkit import Chem
def ownership():
    card=os.environ['CARD']
    check(all(read(LOCKS/('gpu_'+v+'.lock'))['pid']==int(os.environ['M32_PARENT']) for v in (card,EXPECTED[card])),'GPU locks')
    check(card in ('0','1','2') and read('DEVICES.json')[card]['uuid']==os.environ['CUDA_VISIBLE_DEVICES'],'device identity')
def setup():
    import torch
    check(not torch.cuda.is_initialized() and torch.cuda.device_count()==1,'single card')
    dev=torch.device('cuda:0')
    prop=torch.cuda.get_device_properties(0)
    check('GPU-'+str(prop.uuid).removeprefix('GPU-')==os.environ['CUDA_VISIBLE_DEVICES'],'UUID')
    budget=int(os.environ['CAP_MIB'])*2**20
    while torch.cuda.mem_get_info()[0]<11*2**30:time.sleep(10)
    torch.cuda.set_per_process_memory_fraction(min(budget,torch.cuda.mem_get_info()[0]-9*2**30)/prop.total_memory,dev)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    check(not torch.is_autocast_enabled() and torch.arange(5.,device=dev).square().sum().item()==30,'fp32 selftest')
    ownership()
    status('GPU_CHECK_ONLY',physical=os.environ['CARD'],uuid=str(prop.uuid))
    return dev
def seed(s):
    import torch
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
def original(device):
    import torch
    from sigmadesign.joint.native import read_native_checkpoint,native_model_state
    from sigmadock.net.model import EquiformerV2
    from sigmadock.diff.denoiser import SigmaDockDenoiser
    fixed(CKPT,PLAN['orig_sha'])
    doc=read_native_checkpoint(CKPT)
    hp=doc['hyper_parameters']
    bb=EquiformerV2(**hp['equiformer_config'])
    bb.load_state_dict(native_model_state(doc,ema=True),strict=True)
    assert len(list(bb.parameters()))==948
    net=SigmaDockDenoiser(bb,**dict(hp['denoiser_config'],cache_path=os.environ['SIGMADOCK_CACHE']))
    net.eval().requires_grad_(False).to(device)
    net.diffuser._so3_diffuser.set_device(device)
    return net
def graph(k,s,a):
    import torch
    def load(g,i):
        p=loc(g,k,i)/'graph.pt'
        fixed(p,a[key(k,i)][g])
        return torch.load(p,weights_only=False,map_location='cpu')[0]
    y=load('G1' if s else 'L0',s)
    if MODE=='orig' and s:return y
    x=load('G1' if MODE=='orig' else 'G2',0)
    p=int((x.node_entity>=4).sum())
    q=int((y.node_entity>=4).sum())
    ep=x.edge_index[0]<p
    el=y.edge_index[0]>=q
    check(torch.equal(ep,x.edge_index[1]<p) and torch.equal(el,y.edge_index[1]>=q),'input cross edges')
    for name in 'x ref_pos node_entity mask residue_types frag_counter frag_atom_idx frag_idx_map'.split():
        x[name]=torch.cat([x[name][:p],y[name][q:]])
    x.edge_index=torch.cat([x.edge_index[:,ep],y.edge_index[:,el]+p-q],dim=1)
    for name in ['edge_attr','edge_entity']:x[name]=torch.cat([x[name][ep],y[name][el]])
    for name in 'triangulation_indexes overconstrained_anchors overconstrained_dummies frag_sizes dummy_frag_sizes'.split():x[name]=y[name]
    return x
def run():
    import torch
    from sigmadock.diff.sampling import sampler
    from torch_geometric.data import Batch
    torch.set_num_threads(1)
    dev=setup()
    seed(0)
    expected=MODEL if MODE=='B1' else CKPT
    for f in [MODEL if MODE=='orig' else CKPT,paths(next(iter(IDS)))[0],M27/'DIAG_PER_COMPLEX.csv',TMP/'bags.json']:
        try:sys.audit('open',str(f),'r',os.O_RDONLY)
        except Stop:continue
        raise Stop('PB canary')
    loads=[]
    native_load=torch.load
    def audited(p,*args,**kwargs):
        if isinstance(p,(str,Path)) and Path(p) in [MODEL,CKPT]:loads.append(Path(p))
        return native_load(p,*args,**kwargs)
    torch.load=audited
    net=b1net(dev).denoiser if MODE=='B1' else original(dev)
    check(not net.training and all(not p.requires_grad and p.dtype==torch.float32 for p in net.parameters()),'FP32 freeze')
    check(loads==[expected],'model load count '+str(loads))
    fixed(W/'inputs.json',read('PB_INPUTS.json')['sha256'])
    doc=read(W/'inputs.json')
    priors=doc['priors'] if MODE=='B1' else read(W/'prior_orig.json')
    a=doc['assets']
    for i,keys in enumerate(doc['jobs']):
        done=W/'jobs'/f'{MODE}_{i}.done'
        if done.exists():continue
        with done.with_suffix('.lock').open('a') as fp:
            try:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if done.exists():continue
            ownership()
            start=time.monotonic()
            xs=[graph(k,s,a) for k,s in keys]
            bat=Batch.from_data_list(xs).to(dev)
            draws_hash=[]
            orig=net.diffuser.sample_ref
            def sample(n,device):
                draws=[]
                for x,(k,s) in zip(xs,keys,strict=True):
                    seed(s)
                    pair=orig(torch.tensor(len(x.frag_sizes),device=device),device)
                    draws_hash.append(hashlib.sha256(b''.join(z.detach().cpu().numpy().tobytes() for z in pair)).hexdigest())
                    draws.append(pair)
                check(sum(len(t) for t,r in draws)==n,'prior')
                return tuple(torch.cat(v) for v in zip(*draws))
            net.diffuser.sample_ref=sample
            try:
                with torch.no_grad():
                    _,traj,_=sampler(net,bat,num_steps=41,discretization='edm',rho=3.,t_min=.005,noise_scale=0.,noise_decay=2.,use_true_scores=False)
            finally:net.diffuser.sample_ref=orig
            mask=bat.frag_idx_map!=-1
            lig=bat.node_entity[mask]<=1
            idx=bat.batch[mask][lig]
            xyz=(traj[[0,-1]][:,lig]*2.7+bat.pocket_com[idx]).cpu().numpy()
            check(np.isfinite(xyz).all() and xyz.dtype==np.float32 and len(draws_hash)==len(keys),'FP32/prior')
            rows=[]
            for j,(k,s) in enumerate(keys):
                d=path(MODE,k,s)
                d.mkdir(parents=True,exist_ok=True)
                p=loc('G1',k,s)/'lig.bin'
                fixed(p,a[key(k,s)]['lig'])
                mol=Chem.Mol(p.read_bytes())
                prior,final=xyz[:,idx.cpu().numpy()==j]
                h=hashlib.sha256(prior.tobytes()).hexdigest()
                check(len(final)==mol.GetNumAtoms() and priors.get(key(k,s),h)==h,'prior drift '+key(k,s))
                mol.GetConformer().SetPositions(final.astype(float))
                temp=d/'pred.part.sdf'
                with Chem.SDWriter(str(temp)) as wr:wr.write(mol)
                r=dict(id=k,seed=s,model=MODE,prior_sha=h,draw=draws_hash[j],sha=sha(temp),fragments=len(xs[j].frag_sizes))
                if (d/'pred.json').exists():check(read(d/'pred.json')==r,'resume parity')
                temp.replace(d/'pred.sdf')
                pin(d/'pred.json',r)
                rows.append(r)
            check(loads==[expected],'load audit')
            pin(done,dict(digest=digest(rows),n=len(keys),card=os.environ['CARD'],weight=expected.name))
            status('DOCK',model=MODE,batch=i,count=len(keys),seconds=round(time.monotonic()-start,2),MiB=torch.cuda.max_memory_allocated()//2**20)
            del bat,xs,traj
if __name__=='__main__':guard(run,'pb_'+MODE+os.environ['CARD'])
