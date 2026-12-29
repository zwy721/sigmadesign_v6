from safety import *
from card import owner
from graphs import graph,Batch,random
from edm import Field,edm
from unittest.mock import patch
from sigmadock.diff.sampling import sampler
import b1,torch,numpy as np
from stream import precision
from rdkit import Chem

def schedule():
    pos=0
    for n in (5,5,5,5,6,4):
        yield [(k,0) for k in IDS[pos:pos+n]]
        pos+=n
    for k in IDS:
        yield [(k,s) for s in range(1,20)]
        yield [(k,s) for s in range(20,40)]

def run(net,keys,gate,priors,control):
    owner()
    xs=[graph(k,s) for k,s in keys]
    lig=[]
    for (k,s),x in zip(keys,xs,strict=True):
        d=loc(k,s)
        fixed(d/'lig.bin',priors[k+'/'+str(s)]['lig'] if s<20 else read(d/'meta.json')['lig'])
        m=Chem.Mol((d/'lig.bin').read_bytes())
        z=torch.tensor([a.GetAtomicNum() for a in m.GetAtoms()])
        real=(x.frag_idx_map!=-1)&(x.node_entity<=1)
        check(torch.equal(x.x[real,0],z) and min(z)>1 and np.max(abs(x.ref_pos[real].numpy()-m.GetConformer().GetPositions()))<1e-4,'real order')
        lig.append(m)
    bat=Batch.from_data_list(xs).to('cuda')
    orig=net.diffuser.sample_ref
    def sample(n,device):
        draws=[]
        for x,(_,s) in zip(xs,keys,strict=True):
            random.seed(s)
            np.random.seed(s)
            torch.manual_seed(s)
            draws.append(orig(torch.tensor(len(x.frag_sizes),device=device),device))
        check(sum(len(t) for t,r in draws)==n,'prior size')
        return tuple(torch.cat(v) for v in zip(*draws))
    mask=bat.frag_idx_map!=-1
    heavy=bat.node_entity[mask]<=1
    index=bat.batch[mask][heavy]
    def compute(kind):
        field=Field(keys,xs,bat,lig,gate) if kind=='repel' else None
        with patch.object(net.diffuser,'sample_ref',sample):
            if kind=='native':
                _,traj,_=sampler(net,bat.clone(),num_steps=41,discretization='edm',rho=3.,t_min=.005,
                                 noise_scale=0.,noise_decay=2.,use_true_scores=False)
            else:traj=edm(net,bat.clone(),field)
        check(len(traj)==41 and torch.isfinite(traj).all() and traj.dtype==torch.float32,'trajectory FP32')
        check(not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
              and torch.are_deterministic_algorithms_enabled(),'FP32 lock')
        xyz=traj[:,heavy]*2.7+bat.pocket_com[index]
        return xyz,field
    if control:
        native,_=compute('native')
        ours,_=compute('base')
        check(torch.equal(native[0],ours[0]),'prior control')
        err=(native-ours).abs()
        result=dict(keys=keys,max_terminal_error_A=float(err[-1].max()),max_trajectory_error_A=float(err.max()))
        check(result['max_terminal_error_A']<1e-5,'equivalence '+str(result))
        return result
    prior={}
    for arm in (['base','repel'] if keys[0][1]>=20 else ['repel']):
        xyz,field=compute(arm)
        stats={}
        if field:
            peaks=torch.stack(field.stats).amax(0).tolist()
            check(peaks[0]<=.12 and peaks[1]<=.12 and peaks[2]<=.06,'bounds')
            stats=dict(zip(('delta_T_A','delta_COM_A','omega_rad','intra_residual'),peaks))
            stats['active_steps']=len(field.stats)
        for j,(k,s) in enumerate(keys):
            start,end=xyz[[0,-1]][:,index==j].cpu().numpy()
            h=hashlib.sha256(start.tobytes()).hexdigest()
            if s<20:check(h==priors[k+'/'+str(s)]['prior'],'m29 prior '+str((k,s)))
            if arm=='base':prior[k,s]=h
            if arm=='repel' and s>=20:check(h==prior[k,s],'extended prior')
            d=pred(k,s,arm)
            d.mkdir(exist_ok=True,parents=True)
            m=Chem.Mol(lig[j])
            m.GetConformer().SetPositions(end.astype(float))
            with Chem.SDWriter(str(d/'temp.sdf')) as writer:writer.write(m)
            (d/'temp.sdf').replace(d/'pred.sdf')
            write(d/'pred.json',dict(id=k,sample=s,group='G2',grid=40,arm=arm,prior_sha=h,sha=sha(d/'pred.sdf'),stats=stats,
                fragments=len(xs[j].frag_sizes),final_fp32=hashlib.sha256(end.tobytes()).hexdigest()))

def main():
    stage,rank,n=sys.argv[1:]
    owner()
    rank,n=int(rank),int(n)
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    precision(False)
    for k in ('flash','mem_efficient','cudnn'):getattr(torch.backends.cuda,'enable_'+k+'_sdp')(False)
    torch.backends.cuda.enable_math_sdp(True)
    u='GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    check(torch.cuda.device_count()==1 and u==os.environ['CUDA_VISIBLE_DEVICES'] and torch.arange(5.,device='cuda').square().sum()==30,'device')
    status('SELFTEST',uuid=u,rank=rank)
    torch.manual_seed(0)
    fixed(START,W_SHA)
    doc=torch.load(START,map_location='cpu',weights_only=False)
    st=doc['model']
    net=b1.attach(b1.UnifiedModel(doc['hp'],st['editor_head.chem'],st['editor_head.degree']))
    net.load_state_dict(st,strict=True)
    net.eval().requires_grad_(False).to('cuda')
    net.denoiser.diffuser._so3_diffuser.set_device(torch.device('cuda:0'))
    check(all(t.dtype==torch.float32 and not t.requires_grad for t in net.parameters()),'frozen FP32')
    gate=read(TMP/('audit.json' if stage=='equivalence' else 'gpu_gate.json'))
    priors=read(TMP/'priors.json')
    check(gate['source_digest']==digest(priors),'prior lock')
    if stage=='equivalence':
        keys=[('7KQU_YOF',0),('8AUH_L9I',0),('8DP2_UMA',0)]
        info=run(net.denoiser,keys,gate,priors,True)
        write(TMP/'parity.json',info)
        status('EQUIVALENCE',**info)
        return
    check(stage=='generate' and gate['inference_gate'] and gate['uuid']==u,'GPU gate')
    jobs=list(schedule())
    check([key for group in jobs for key in group if key[1]==0]==[(k,0) for k in IDS] and
          len(set(sum(jobs,[])))==1200,'schedule')
    for j,keys in enumerate(jobs[rank::n],1):
        run(net.denoiser,keys,gate,priors,False)
        status('INFERENCE',rank=rank,done=j,total=len(jobs[rank::n]),first=keys[0])
    owner()
if __name__=='__main__':main()
