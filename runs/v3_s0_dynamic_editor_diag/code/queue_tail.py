"""Backfill only unclaimed structure keys, no duplicate Vina/PB runs."""
from score_s0 import *
import fcntl
def late(task):
    h,ref,path=task
    with (path.parent/(path.name+'.lock')).open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 0
        if (path/'result.json').exists():return 0
        ev.measure(task)
        return 1
if __name__=='__main__':
    check(read('GATE0.json')['passed'],'gate')
    for p,h in PINS.items():fixed(p,h)
    ev.pinned_score()
    ev.boxes=read(B/'BOXES.json')
    rows=read(CACHE71/'sets.json')['train']
    ev.molecules={x['inchi14'] for x in rows}
    ev.scaffolds={x['scaffold'] for x in rows}
    rs={r.key:r for r in data()}
    pending=read(TMP/'rule.json')[::-1]+read(TMP/'oracle.json')[::-1]
    futures=[]
    with ev.ProcessPoolExecutor(24,mp_context=ev.mp.get_context('fork')) as pool:
        while pending:
            wait=[]
            for k,i,start in pending:
                p=job(k,i,start)
                if not p.is_file():
                    wait.append((k,i,start));continue
                rec=read(p)
                path=energy(rs[k],rec)
                if path and not (path/'score.json').exists():futures.append(pool.submit(late,(rs[k].pocket,rec['files']['full'],path)))
            pending=wait
            time.sleep(2)
        status('TAIL_PASS',n=sum(j.result() for j in futures))
