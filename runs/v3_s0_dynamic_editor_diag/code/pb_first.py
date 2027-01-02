"""Precompute the PB half of a journal for late arrivals; Vina resumes under the same structure lock."""
from score_s0 import *
import fcntl
def pb(job):
    h,ref,path=job
    with (path.parent/(path.name+'.lock')).open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 0
        if path.exists():return 0
        # No Vina process here; evaluate_c.one later consumes this committed pb.json.
        ev.one=lambda path:None
        ev.measure(job)
        return 1
def dispatch():
    check(read('GATE0.json')['passed'],'gate')
    ev.pinned_score()
    ev.boxes=read(B/'BOXES.json')
    fixed(CACHE71/'sets.json',TRAIN_SHA)
    rows=read(CACHE71/'sets.json')['train']
    ev.molecules={x['inchi14'] for x in rows}
    ev.scaffolds={x['scaffold'] for x in rows}
    rs={r.key:r for r in data()}
    pending=read(TMP/'rule.json')
    jobs=[]
    with ev.ProcessPoolExecutor(12,mp_context=ev.mp.get_context('fork')) as pool:
        while pending:
            wait=[]
            for k,i,start in pending:
                p=job(k,i,start)
                if not p.is_file():
                    wait.append((k,i,start));continue
                rec=read(p)
                path=energy(rs[k],rec)
                if path and not path.exists():jobs.append(pool.submit(pb,(rs[k].pocket,rec['files']['full'],path)))
            pending=wait
            time.sleep(2)
        status('EARLY_PB',n=sum(j.result() for j in jobs))
if __name__=='__main__':dispatch()
