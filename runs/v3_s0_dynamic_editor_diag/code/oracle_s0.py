from plan import *
import time,subprocess
def accept(r,rec,t):
    return bool(rec['output']['success'] and (t!=2 or (rec['risk']['clash_pairs']<int(r.a['clash_pairs']) and rec['risk']['E_total']<float(r.a['E_total']))))
def path_energy(r,rec):
    ref=rec['files'].get('full')
    if ref:return TMP/'energy'/digest([r.pocket,ref['sha256']])
def candidates(r,t,fs,start):
    if not fs:return []
    i=fs[0]['frag_idx']
    if t in (3,30) or sum(eligible(f) for f in fs)<2:return [i]
    rec=read(job(r.key,i,start))
    if accept(r,rec,t):
        p=path_energy(r,rec)/'pb.json'
        if not p.exists():return None
        pb=read(p)
        check(pb['source']==rec['files']['full']['sha256'] and len(pb['tests'])==22,'PB oracle')
        hit=all(x==1 for x in pb['tests'].values())
    else:hit=int(r.a['joint'])
    return [i] if hit else [i]+[x['frag_idx'] for x in fs[1:] if eligible(x)][:3]
def plan():
    check(read(TMP/'rule_done.json')['model_sha']==read(TMP/'diag_done.json')['model_sha'],'rule complete')
    rows=data()
    while True:
        jobs=[]
        missing=[]
        for r in rows:
            for t,fs in tiers(r).items():
                if t in (3,30):continue
                for start in ARMS:
                    ids=candidates(r,t,fs,start)
                    if ids is None:missing.append([r.key,start])
                    else:jobs.extend([r.key,i,start] for i in ids[1:])
        if not missing:break
        status('WAIT_PB',missing=missing)
        time.sleep(10)
    check(len(set(tuple(x) for x in jobs))==len(jobs),'unique')
    write(TMP/'oracle.json',jobs)
    for j in range(3):write(TMP/f'oracle{j+4}.json',jobs[j::3])
    status('ORACLE_PLAN',jobs=len(jobs))
    return jobs
def launch():
    jobs=plan()
    tasks=[subprocess.Popen([sys.executable,'-Bu','code/launch_s0.py',f'oracle{j+4}']) for j in range(3) if jobs[j::3]]
    results=[p.wait() for p in tasks]
    check(not any(results),'oracle generation')
    write(TMP/'oracle_done.json',dict(n=len(jobs),ranks=len(tasks)))
if __name__=='__main__':launch()
