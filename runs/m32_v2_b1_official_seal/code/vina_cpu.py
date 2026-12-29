"""Fork only the pinned Meeko ligand routine and one-CPU Vina engines. No native inputs."""
from safety import *
import math,importlib.util,multiprocessing as mp
from collections import defaultdict,deque
# Python 3.9 (vina_work) predates hashlib.file_digest.
def file_sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for buf in iter(lambda:stream.read(1048576),b''):h.update(buf)
    return h.hexdigest()
def verify(p,key):
    check(p.is_file() and file_sha(p)==key,'CPU digest '+p.name)
BASE=TMP/'scoring'
def setup():
    global v,plan
    check(os.environ['CUDA_VISIBLE_DEVICES']=='' and not PANEL,'CPU only')
    check(read(TMP/'released.json')['released'],'GPU not released')
    verify(BASE/'plan.json',os.environ['PLAN_SHA'])
    plan=read(BASE/'plan.json')
    verify(R/'GENERATION_LOCK.json',plan['seal'])
    check(plan['seal']==read(TMP/'released.json')['lock'],'release mismatch')
    src=A/'code/vina_worker4.py'
    verify(src,plan['worker_sha'])
    spec=importlib.util.spec_from_file_location('pinned_ligand',src)
    v=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    versions={x.__name__:x.__version__ for x in (v.vina,v.rdkit,v.meeko)}
    check(versions['vina']=='1.2.5' and versions['meeko']=='0.7.1','unapproved scoring version')
    return versions
def cap():
    cpus=os.sched_getaffinity(0)
    cores=set()
    for c in cpus:
        root=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
        cores.add(tuple((root/k).read_text().strip() for k in ('physical_package_id','core_id')))
    quota=Path('/sys/fs/cgroup/cpu.max')
    lim=len(cores)
    if quota.exists():
        n,d=quota.read_text().split()
        if n!='max':lim=min(lim,max(1,int(n)//int(d)))
    mem=next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))/2**20
    # One Vina thread per worker, no GPU visibility.
    load=os.getloadavg()[0]
    check(lim>=24 and mem>=48,'insufficient CPU capacity')
    maximum=24
    return dict(cpu_count=len(cpus),physical=len(cores),load1=load,mem_GiB=mem,workers=maximum)
def folder(i):return BASE/f'P{i:03}'
def engine(i):
    b=plan['boxes'][str(i)]
    p=folder(i)/'receptor.pdbqt'
    check(i!=24,'missing receptor')
    verify(p,b['receptor_sha'])
    obj=v.Vina(sf_name='vina',cpu=1,seed=642014,verbosity=0)
    obj.set_receptor(str(p))
    obj.compute_vina_maps(center=b['center'],box_size=b['size'],spacing=.375)
    return obj
def orphan(p):
    if p.exists():p.replace(p.with_suffix('.orphan'+str(time.time_ns())))
def local(i,keys):
    d=folder(i)
    todo=[plan['jobs'][k] for k in keys if not (d/(plan['jobs'][k]['tag']+'.local.json')).exists()]
    if not todo:return
    obj=engine(i)
    for j in todo:
        t=j['tag']
        verify(d/(t+'.sdf'),j['sha'])
        orphan(d/(t+'.opt.pdbqt'))
        try:info=v.ligand(d,obj,j)
        except FloatingPointError as exc:
            # Handle only rejection before a PDBQT exists. Never accept a nonfinite score.
            lines=str(exc).strip().splitlines()
            if (not lines or (d/(t+'.pdbqt')).exists() or
                not all(re.fullmatch(r'atom number [0-9]+ has non finite charge, mol name: '+re.escape(t)+', charge: nan',a) for a in lines)):
                raise
            info=dict(status='SKIPPED',reason='Meeko rejected nonfinite Gasteiger charges',
                      affected_atoms=len(lines),failure_sha=hashlib.sha256(str(exc).encode()).hexdigest())
        q=d/(t+'.pdbqt')
        if q.exists():info['pdbqt_sha']=file_sha(q)
        info['sdf_sha']=j['sha']
        write(d/(t+'.local.json'),info)
def dock(i,keys):
    j=plan['jobs'][keys[0]]
    t=j['tag']
    d=folder(i)
    p=d/(t+'.dock.json')
    if p.exists():return
    loc=read(d/(t+'.local.json'))
    check(loc['sdf_sha']==j['sha'],'SDF drift')
    lig=d/(t+'.pdbqt')
    if not lig.exists():
        check(loc['status']!='OK','lost prepared ligand')
        write(p,dict(status='SKIPPED',reason='missing Meeko ligand'))
        return
    verify(lig,loc['pdbqt_sha'])
    z=engine(i)
    z.set_ligand_from_string(lig.read_text())
    z.dock(exhaustiveness=8,n_poses=9)
    energies=z.energies(n_poses=9)
    v.finite(energies)
    if not len(energies):
        write(p,dict(status='SKIPPED',reason='No docked poses'))
        return
    check(energies[0,0]==min(energies[:,0]),'Vina ordering')
    out=d/(t+'.poses.pdbqt')
    orphan(out)
    z.write_poses(str(out),n_poses=9,overwrite=False)
    write(p,dict(status='OK',dock=float(energies[0,0]),energies=energies.tolist(),
                 pose_sha=file_sha(out),input_sha=file_sha(lig)))
def child(phase,i,keys):
    tag=plan['jobs'][keys[0]]['tag']
    guard(lambda:(local if phase=='local' else dock)(i,keys),phase+'_'+tag)
def schedule(phase,items,n):
    ctx=mp.get_context('fork')
    queue=deque(items)
    active={}
    total=len(queue)
    done=0
    start=time.monotonic()
    status('CPU_'+phase,total=total,workers=n)
    try:
        while queue or active:
            if (R/'STOP.json').exists():raise SystemExit(1)
            while queue and len(active)<n:
                i,keys=queue.popleft()
                w=ctx.Process(target=child,args=(phase,i,keys))
                w.start()
                active[w]=(i,keys,time.monotonic())
            for w,(i,keys,t) in list(active.items()):
                expired=time.monotonic()-t>max(1200,len(keys)*120)
                if w.is_alive() and not expired:continue
                if w.is_alive():w.kill()
                w.join()
                del active[w]
                if (R/'STOP.json').exists():raise SystemExit(1)
                if w.exitcode:
                    tag=plan['jobs'][keys[0]]['tag']
                    p=TMP/(phase+'_'+tag+'_error.json')
                    err=read(p) if p.exists() else dict(kind='timeout' if expired else 'exit',detail=str(w.exitcode))
                    recover('Vina/'+phase+'/'+err['kind'],err['detail'],tag)
                    queue.append((i,keys))
                else:
                    done+=1
                    if done==total or done%25==0:
                        status('CPU_'+phase,done=done,total=total,elapsed_s=round(time.monotonic()-start,1))
                w.close()
            time.sleep(.15)
    finally:
        for w in active:
            if w.is_alive():w.terminate()
        for w in active:w.join()
def main():
    versions=setup()
    cap0=cap()
    print(versions,cap0,flush=True)
    batches=defaultdict(list)
    docks=[]
    for k,j in plan['jobs'].items():
        if j['source']!='new':continue
        i,t=j['id'],j['tag']
        if not (folder(i)/(t+'.local.json')).exists():batches[i].append(k)
        if not (folder(i)/(t+'.dock.json')).exists():docks.append((-j['heavy'],i,k))
    schedule('local',list(batches.items()),cap0['workers'])
    schedule('dock',[(i,[k]) for _,i,k in sorted(docks)],cap0['workers'])
    verify(BASE/'plan.json',os.environ['PLAN_SHA'])
    write(BASE/'done.json',dict(time=now(),versions=versions,capacity=cap0,plan_sha=os.environ['PLAN_SHA']))
if __name__=='__main__':guard(main,'vina_worker')
