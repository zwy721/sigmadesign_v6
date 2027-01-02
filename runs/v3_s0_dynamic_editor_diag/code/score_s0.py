"""Consume only fully committed arms. PB and Vina run in the CPU environment."""
from plan import *
import time
setup()
import evaluate_c as ev
def energy(r,rec):
    f=rec['files'].get('full')
    if f:return TMP/'energy'/digest([r.pocket,f['sha256']])
def run(stage):
    extra=stage=='backfill'
    if extra:stage='rule'
    check(stage in ('rule','oracle','t3') and read('GATE0.json')['passed'],'stage')
    for p,h in PINS.items():fixed(p,h)
    ev.pinned_score()
    ev.boxes=read(B/'BOXES.json')
    rows=read(CACHE71/'sets.json')['train']
    ev.molecules={x['inchi14'] for x in rows}
    ev.scaffolds={x['scaffold'] for x in rows}
    check((len(rows),len(ev.molecules),len(ev.scaffolds))==(52925,5116,3987),'reference')
    (TMP/'energy').mkdir(exist_ok=True)
    rs={r.key:r for r in data()}
    pending=read(TMP/(stage+'.json'))
    if extra:pending=pending[::-1]
    jobs={}
    n=0
    with ev.ProcessPoolExecutor(6 if stage=='t3' else 24 if extra else 32,mp_context=ev.mp.get_context('fork')) as pool:
        while pending or any(j is not None for j in jobs.values()):
            wait=[]
            for k,i,start in pending:
                p=job(k,i,start)
                if not p.is_file():
                    wait.append((k,i,start))
                    continue
                rec=read(p)
                path=energy(rs[k],rec)
                if extra and path and (path/'pb.json').exists():continue
                if path and path not in jobs:
                    jobs[path]=pool.submit(ev.evaluate,(rs[k].pocket,rec['files']['full'],path))
                if not path:check(not rec['output']['success'],'no molecule')
            pending=wait
            for path,j in jobs.items():
                if j is not None and j.done():
                    j.result()
                    n+=1
                    jobs[path]=None
                    if n==1 or n%10==0:status('PB_VINA',n=n,unique=len(jobs),pending=len(wait))
            time.sleep(2)
    check(n==len(jobs),'scores')
    if extra:stage='backfill'
    write(TMP/(stage+'_scored.json'),dict(keys=sorted(p.name for p in jobs),unique=n))
    status('SCORED',unique=n)
if __name__=='__main__':run(sys.argv[1].split('_')[1])
