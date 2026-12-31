from safety import *
from network import b1net
from launch import owner
import edm as engine
engine.TMP=BL
from routing import Engine,Dev,verify_trace,sm,precision,fp32
from graphs import graph,Batch,random
from edm import Field,edm
from fp32_inverse import guarded
from unittest.mock import patch
from sigmadock.diff.sampling import sampler
import b1,torch,numpy as np
from rdkit import Chem

def run(net,keys,gate,priors,control):
    owner()
    xs=[graph(k,s) for k,s in keys]
    lig=[]
    for (k,s),x in zip(keys,xs,strict=True):
        d=loc(k,s)
        fixed(d/'lig.bin',read(d/'meta.json')['lig'])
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
        if field is not None:guarded(field,keys)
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
        for j,(k,s) in enumerate(keys):
            m=Chem.Mol(lig[j])
            selected=native[:,index==j].cpu().numpy()
            m.GetConformer().SetPositions(selected[-1].astype(float))
            p=BL/'control'/k/'replay.sdf'
            p.parent.mkdir(exist_ok=True,parents=True)
            with Chem.SDWriter(str(p)) as w:w.write(m)
            row=priors[f'{k}/{s}']
            check(sha(p)==row['sha'] and hashlib.sha256(selected[0].tobytes()).hexdigest()==row['prior_sha'],'PB archive replay '+k)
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
            if s<20:check(h==priors[k+'/'+str(s)]['prior_sha'],'m29 prior '+str((k,s)))
            if arm=='base':prior[k,s]=h
            if arm=='repel' and s>=20:check(h==prior[k,s],'extended prior')
            d=pred(k,s,arm)
            d.mkdir(exist_ok=True,parents=True)
            if arm=='repel':np.save(d/'prior.npy',start,allow_pickle=False)
            m=Chem.Mol(lig[j])
            m.GetConformer().SetPositions(end.astype(float))
            with Chem.SDWriter(str(d/'temp.sdf')) as writer:writer.write(m)
            (d/'temp.sdf').replace(d/'pred.sdf')
            write(d/'pred.json',dict(id=k,sample=s,group='G2',grid=40,arm=arm,prior_sha=h,sha=sha(d/'pred.sdf'),stats=stats,
                fragments=len(xs[j].frag_sizes),final_fp32=hashlib.sha256(end.tobytes()).hexdigest()))


def cdjob(e,r,control):
    i=r['slot']
    home=CD/'main'/r['panel']/str(i)
    for ext,h in r['files'].items():fixed(home/(sm.MAIN+'.'+ext),h)
    d=CD/('control' if control else 'slots')/r['panel']/str(i)
    work=d/str(os.getpid())
    sd=r['seed']
    torch.manual_seed(sd)
    e.select(e.net,2,r,None if control else home)
    if control:
        x=e.sample(r['pocket'],r['bag'],e.src.pocket(r['pocket']),work)
        prior=e.z.start(x.i,sd)
        check(e.z.hash_t(*prior)==r['initial'],'CD prior replay')
        raw,v=e.simulate(x,sd,sm.MAIN,work,prior)
        receipt=verify_trace(e,r,x,work,sm.MAIN,r['initial'],0,False)
        check(raw['terminal']==r['terminal'],'CD replay '+str(i))
        return receipt
    row,audit=e.branch_c(r['bag'],work)
    path=e.paths[0]
    check(path['reused_main'] and path['main']['initial']==r['initial'] and path['main']['terminal']==r['terminal'],'shared')
    for f in row['files'].values():fixed(TMP/f['path'],f['sha256'])
    check(len(e.paths)==1+int(row['tried']),'editor')
    sm.record(d/'summary.json',dict(job=r,row=row,paths=e.paths,world=row['files'].get('full',{}).get('sha256',''),
        editor={k:audit.get(k) for k in ['decision','before','after','index','candidate']}))

def main():
    phase=sys.argv[1]
    Path(os.environ["OUT"]).mkdir(exist_ok=True)
    isolate()
    # Landlock ABI 1 prohibits cross-directory rename. Only transfer our own
    # engine's transient output into the per-task journal.
    original_replace=Path.replace
    def transfer(src,dst):
        dst=Path(dst)
        if src.parent!=dst.parent and src.is_relative_to(Path(os.environ['OUT'])) and dst.is_relative_to(CD):
            part=dst.with_suffix('.transfer')
            shutil.copyfile(src,part)
            fixed(part,sha(src))
            original_replace(part,dst)
            src.unlink()
            return dst
        return original_replace(src,dst)
    Path.replace=transfer
    owner()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    precision(False)
    u=os.environ['CUDA_VISIBLE_DEVICES']
    check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==u,'GPU')
    check(torch.arange(5.,device='cuda').square().sum()==30,'CUDA')
    status('SELFTEST',phase=phase,uuid=u)
    random.seed(642011)
    np.random.seed(642011)
    torch.manual_seed(642011)
    net=b1net(torch.device('cuda:0'))
    check(all(not p.requires_grad and p.dtype==torch.float32 for p in net.parameters()),'freeze')
    plan=read(BL/'plan.json')
    fixed(CD/'jobs.json',plan['cd_jobs'])
    rows=read(CD/'jobs.json')
    keys=read(BL/'jobs.json')
    priors=read(BL/'predictions.json')
    if phase=='pb':
        jobs=keys+[[[k,s] for s in range(20,40)] for k in read(BL/'ids.json')]
    elif phase=='cd':
        jobs=sorted(rows,key=lambda r:(r['slot'],r['panel']))
    else:
        check(phase=='gate','stage')
        jobs=[r for r in rows if r['slot']%100==0]+keys[:2]
    if phase!='pb':e=Engine(Dev({x['pocket'] for x in rows}),net,.79)
    home=BL/'queue'/phase
    home.mkdir(parents=True,exist_ok=True)
    status('EXECUTE',phase=phase,uuid=u)
    for i,job in enumerate(jobs):
        path=home/f'{i}.json'
        if path.exists():continue
        with path.with_suffix('.lock').open('a') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if path.exists():continue
            owner()
            fp32()
            start=time.monotonic()
            if isinstance(job,dict):
                out=cdjob(e,job,phase=='gate')
                if phase=='cd':out=sha(CD/'slots'/job['panel']/str(job['slot'])/'summary.json')
            else:
                check(all((loc(k,s)/'meta.json').is_file() for k,s in job),'missing blind graph')
                out=run(net.denoiser,job,plan,priors,phase=='gate')
                if phase=='pb':
                    out=digest([read(pred(k,s,a)/'pred.json') for k,s in job for a in (['repel'] if s<20 else ['base','repel'])])
            write(path,dict(index=i,job=job,output=out,uuid=u,seconds=time.monotonic()-start,landlock=True))
            if i%10==0 or phase!='cd':status('DONE',phase=phase,index=i,uuid=u)
    owner()
if __name__=='__main__':main()
