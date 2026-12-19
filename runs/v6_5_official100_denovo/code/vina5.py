"""CPU only. Use the archived 1.2.5 worker for the complete local panel.
Global docking always starts from the original Meeko PDBQT, one engine per ligand.
"""
import os,sys,time,hashlib,json,math,multiprocessing as mp,importlib.util
from pathlib import Path
from statistics import fmean
assert os.environ['CUDA_VISIBLE_DEVICES']==''
ROOT=Path(os.environ['MASTER'])
BASE=Path(os.environ['CACHE5'])/'scoring'
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):
    q=p.with_suffix('.writing')
    q.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def folder(i):return BASE/f'P{i:03}'
script=Path(os.environ['A'])/'code/vina_worker4.py'
assert sha(script)==read(ROOT/'INPUT_LOCK.json')['history']['$V6/runs/v6_4a_pocket_proposer/code/vina_worker4.py']
spec=importlib.util.spec_from_file_location('pinned_vina4',script)
v4=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v4)
import vina,rdkit,meeko
from vina import Vina
versions={v.__name__:v.__version__ for v in [vina,rdkit,meeko]}
assert versions==read(ROOT/'CONFIG.json')['scoring']['versions']

def local(i):
    d=folder(i)
    control=read(d/'score_plan.json')
    if not control['protein']['complete']:
        dump(d/'result.json',dict(status='SKIPPED',reason='No complete standard residues',results={},**versions))
    else:v4.run(d)
    r=read(d/'result.json')
    if r['status']=='OK':assert set(r['results'])=={x['tag'] for x in control['items']}
    return i,r['status']

def dock(job):
    i,tag=job
    t0=time.monotonic()
    d=folder(i)
    path=d/(tag+'.dock.json')
    assert not path.exists()
    rec=d/'receptor.pdbqt';lig=d/(tag+'.pdbqt')
    info=read(d/'score_plan.json')
    output=dict(id=i,tag=tag)
    if not rec.exists() or not lig.exists():
        output.update(status='SKIPPED',reason='Missing Meeko receptor or ligand')
    else:
        v=Vina(sf_name='vina',cpu=1,seed=642014,verbosity=0)
        v.set_receptor(str(rec))
        v.compute_vina_maps(center=info['center'],box_size=info['size'],spacing=.375)
        v.set_ligand_from_string(lig.read_text())
        t=time.monotonic()
        v.dock(exhaustiveness=8,n_poses=9)
        energies=v.energies(n_poses=9)
        v4.finite(energies)
        if not len(energies):
            output.update(status='SKIPPED',reason='No docked poses')
        else:
            assert energies[0,0]==min(energies[:,0])
            poses=d/(tag+'.poses.pdbqt')
            v.write_poses(str(poses),n_poses=9,overwrite=False)
            output.update(status='OK',dock=float(energies[0,0]),energies=energies.tolist(),pose_sha=sha(poses),
                          input_sha=sha(lig),dock_seconds=time.monotonic()-t)
    output['seconds']=time.monotonic()-t0
    dump(path,output)
    return output
def parallel(fn,jobs,count,stage):
    start=time.monotonic()
    out=[]
    with mp.get_context('fork').Pool(min(count,len(jobs))) as pool:
        for item in pool.imap_unordered(fn,jobs,chunksize=1):
            out.append(item)
            if len(out)%10==0 or len(out)==len(jobs):
                print(stage,len(out),len(jobs),round(time.monotonic()-start,2),flush=True)
    return out
def resources():
    aff=sorted(os.sched_getaffinity(0))
    phys=set()
    for j in aff:
        root=Path('/sys/devices/system/cpu')/f'cpu{j}'/'topology'
        phys.add(tuple((root/f).read_text().strip() for f in ('physical_package_id','core_id')))
    mem=next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))/2**20
    quota=Path('/sys/fs/cgroup/cpu.max')
    limit=len(phys)
    if quota.exists():
        n,d=quota.read_text().split()
        if n!='max':limit=min(limit,max(1,int(n)//int(d)))
    load=os.getloadavg()[0]
    free=max(1,limit-math.ceil(load))
    workers=max(1,min(free,int(mem//2)))
    return dict(logical=len(aff),physical=len(phys),load1=load,mem_GiB=mem,quota_limited=limit,workers=workers)
def run():
    started=time.monotonic()
    info=resources()
    count=info['workers']
    print('resources',info,'versions',versions,flush=True)
    local_status=parallel(local,list(range(100)),min(count,32),'local')
    alljobs=[];reduced=[];final=[]
    for i in range(100):
        info0=read(folder(i)/'score_plan.json')
        parts={}
        for obj in info0['items']:
            if obj['kind']=='bare':continue
            k=(i,obj['tag'])
            alljobs.append(k)
            if obj['kind']=='native':
                reduced.append(k)
                continue
            a=obj['arm']
            parts[a]=parts.get(a,0)+1
            if parts[a]<=3:reduced.append(k)
            final.append((obj['MW'],k))
    final.sort()
    pilot=[final[int((2*j+1)*len(final)/20)] for j in range(10)]
    keys=[k for mw,k in pilot]
    assert len(set(keys))==10 and len(alljobs)==len(final)+100
    t0=time.monotonic()
    clock=parallel(dock,keys,count,'pilot')
    elapsed=time.monotonic()-t0
    times={(r['id'],r['tag']):r for r in clock}
    assert all(r['status']=='OK' for r in clock)
    projected=fmean(r['seconds'] for r in clock)*len(alljobs)/count
    full=projected<=2100
    target=alljobs if full else reduced
    policy=dict(resources=info,versions=versions,local_receptors_ok=sum(s=='OK' for i,s in local_status),
        formula='mean seconds per independent single-CPU task incl maps * full N / workers',max_seconds=2100,
        pilot_wall_seconds=elapsed,pilot=[dict(id=k[0],tag=k[1],MW=mw,seconds=times[k]['seconds'],dock_seconds=times[k]['dock_seconds']) for mw,k in pilot],
        full_n=len(alljobs),projected_seconds=projected,full=full,selected_n=len(target),excluded_pilots=[k for k in keys if k not in target],
        rule='all passing per arm + 100 native' if full else 'first 3 passing in locked seed order per arm x ID + 100 native')
    dump(ROOT/'DOCK_BUDGET.json',policy)
    dump(BASE/'dock_tasks.json',target)
    print('dock policy',policy,flush=True)
    jobs=[k for k in target if k not in keys]
    parallel(dock,jobs,count,'global')
    dump(BASE/'completed.json',dict(seconds=time.monotonic()-started,selected=len(target),policy_sha=sha(ROOT/'DOCK_BUDGET.json'),tasks_sha=sha(BASE/'dock_tasks.json')))
if __name__=='__main__':run()
