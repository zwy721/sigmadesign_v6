from lock import *
import subprocess
def job(k,arm,j):
    return TMP/'jobs'/k/arm/str(j)
def plan(k):
    p=TMP/'plans'/(k+'.json')
    fixed(p,read(TMP/'plans.json')[k])
    return read(p)
def jobs(stage,pools):
    if stage=='base':
        # D first to allow its separate, post hoc mechanism comparison.
        tasks=[]
        for i in pools['CD']:
            k=f'C2_{i}'
            if plan(k)['D']['candidates']:tasks.extend([[k,a,0] for a in ['D1','D2','D3']])
        for i in pools['CD']:
            k=f'C2_{i}'
            if plan(k)['C']['candidates']:tasks.extend([[k,'C2',0],[k,'C1',0]])
        tasks.extend([[k,'A1',0] for k in pools['A'] if plan(k)['A']['candidates']])
        return tasks
    if stage=='more':
        tasks=[]
        for k in pools['A']:
            n=len(plan(k)['A']['candidates'])
            if n>1 and not read(job(k,'A1',0)/'done.json')['accept']:tasks.append([k,'A1',1])
        # Extra runs used by Oracle3 never enter Geom-Top3 after first acceptance.
        for i in pools['CD']:
            k=f'C2_{i}'
            for j in range(1,len(plan(k)['C']['candidates'])):tasks.append([k,'C2',j])
        return tasks
    if stage=='last':
        return [[k,'A1',2] for k,arm,j in read(TMP/'more.json') if arm=='A1' and len(plan(k)['A']['candidates'])>2 and not read(job(k,arm,j)/'done.json')['accept']]
    if stage=='upper':
        arm=read(TMP/'winner.json')['arm']
        check(arm in ('D1','D2','D3'),'mechanism')
        return [[f'C2_{i}',arm,j] for i in pools['CD'] for j in range(1,len(plan(f'C2_{i}')['D']['candidates']))]
    raise Stop('stage')
def launch(stage):
    g=read('GATE0.json')
    check(g['passed'] and g['bitwise'],'gate')
    fixed(TMP/'plans.json',g['plans_sha256'])
    pools,rs=execution()
    tasks=jobs(stage,pools)
    check(len(set(map(tuple,tasks)))==len(tasks),'job duplication')
    write(TMP/(stage+'.json'),tasks)
    status('QUEUE',batch=stage,count=len(tasks))
    procs=[]
    for j in range(3):
        if not tasks[j::3]:continue
        procs.append(subprocess.Popen([sys.executable,'-Bu','code/launch.py',stage+str(j+4)]))
    codes=[p.wait() for p in procs]
    check(not any(codes),'GPU stage failed')
    keys={}
    for k,arm,j in tasks:
        p=job(k,arm,j)/'done.json'
        rec=read(p)
        check((rec['key'],rec['arm'],rec['rank'])==(k,arm,j),'join')
        keys[f'{k}/{arm}/{j}']=sha(p)
    write(TMP/(stage+'_done.json'),keys)
    status('FINISHED',batch=stage,n=len(tasks))
if __name__=='__main__':launch(sys.argv[1])
