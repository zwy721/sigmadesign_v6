"""Map only new, distinct full outputs. ID 24 remains NA."""
from eval_cpu import *
def inputs():
    lock=sealed()
    old,active,cores=roster()
    registry={};lookup={};bare={};prior={}
    for q in lines(checked(O,'VINA_DETAILS.jsonl.gz')):
        if q['method']=='native':continue
        s=q['slot'];i=q['id'];method=q['method'];kind=q['kind']
        r=old[method,s]
        m=obj(r['files'][kind],EXT/'R1_CD_Reg' if method=='Base' else ARCH)
        h=exact(i,m)
        require(i==s//10 and q['seed']==r['seed'] and q.get('exact_sha',h)==h,'archived identity '+str((method,s,kind)))
        prior[method,s,kind]=h
        if kind=='bare':bare[h]=q;continue
        if h in registry:require(all(q[k]==registry[h][k] for k in MODES),'historical score conflict')
        registry[h]=dict(q,origin='v6-6b/'+method)
    for q in lines(checked(B2,'NEW_DETAILS.jsonl.gz')):
        s=q['slot'];i=q['id']
        m=obj(active[s]['edit']['files']['full'],EDIT)
        h=exact(i,m)
        require(h==q['exact_sha'],'v7-2b archive key')
        if h in registry:require(all(q[k]==registry[h][k] for k in MODES),'shared identity')
        registry[h]=dict(q,origin='v7-2b')
    jobs={};lookup={}
    for key,rs in lock['records'].items():
        r,b,j=cores[key];i=j//10
        for armname,row in rs.items():
            if not row['success']:continue
            m=obj(row['full'])
            h=exact(i,m)
            lookup[key,armname]=h
            if armname=='ArmA_D0' or (armname=='ArmA_D2' and key.startswith('a')):
                require(h in registry,'baseline has no archived key')
            if i==24 or h in registry or h in jobs:continue
            tag='F'+str(len(jobs)).zfill(4)
            jobs[h]=(i,tag,m,key,armname)
    return lock,old,active,cores,registry,prior,bare,lookup,jobs
def run():
    state('2b','按受体、未取整坐标、图与立体化学归并全量封存结果')
    require(max(read('CONTROL.json')['max_abs'].values())==0.0,'controls')
    pk,box=setup()
    lock,old,active,cores,registry,prior,bare,lookup,jobs=inputs()
    info=dict(jobs={k:[i,t,key,a] for k,(i,t,m,key,a) in jobs.items()},archived_full=len(registry),archived_bare=len(bare),
        reused_unique=len(set(lookup.values())&set(registry)),new_unique=len(jobs),overlap_bare=len(set(jobs)&set(bare)),
        control=sha(R/'CONTROL.json'),decision=sha(R/'DECISION_LOCK.json'))
    write('PLAN.json',info)
    state('2b',f"新完整分子 {len(jobs)}，其中与历史裸核相同 {info['overlap_bare']}，受体 ID 24 保持 NA")
    for h,(i,t,m,k,a) in jobs.items():
        if h not in bare:continue
        q=bare[h]
        tag=q.get('local_source',q['tag'])
        p=(SRC if tag.startswith('R') else BASE6)/f'P{i:03}'
        d=OUT/p.name
        d.mkdir(exist_ok=True,parents=True)
        local=read(p/'result.json')['results'][tag]
        require(local['before'][0]==q['score'] and local['after'][0]==q['min'],'bare local cache')
        shutil.copyfile(p/(tag+'.pdbqt'),d/(t+'.pdbqt'))
        write(d/(t+'.local.json'),local)
    done=schedule(BIG,box,[(i,t,m) for i,t,m,k,a in jobs.values()])
    write('DONE_DOCK.json',dict(done=done,plan=sha(R/'PLAN.json')))
    state('2b','独立评分已完成')
if __name__=='__main__':protect('2b',run)
