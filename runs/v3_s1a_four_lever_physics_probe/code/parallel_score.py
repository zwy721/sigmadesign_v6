"""Nonblocking backfill for unclaimed CPU-only post-evaluation keys."""
from postscore import *
import fcntl
def other(jobinfo):
    h,f,p=jobinfo
    with (p.parent/(p.name+'.lock')).open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 0
        if (p/'result.json').exists():return 0
        ev.measure(jobinfo)
        return 1
def consume():
    check(read('GATE0.json')['passed'] and read(TMP/'deco_done.json'),'gate')
    ev.pinned_score()
    ev.boxes=read(B/'BOXES.json')
    fixed(CACHE71/'sets.json',PINS[CACHE71/'sets.json'])
    rows=read(CACHE71/'sets.json')['train']
    ev.molecules={x['inchi14'] for x in rows}
    ev.scaffolds={x['scaffold'] for x in rows}
    _,rs=execution()
    old={digest([r.pocket,r.world_sha256]) for r in rs.values() if r.world_sha256}
    if sys.argv[1]=='assist':
        batches=['more','last']
        seen=set()
        futures=[]
        with ev.ProcessPoolExecutor(32,mp_context=ev.mp.get_context('fork')) as pool:
            for batch in batches:
                while not (TMP/(batch+'.json')).exists():time.sleep(5)
                waiting=read(TMP/(batch+'.json'))[::-1]
                while waiting:
                    pending=[]
                    for k,arm,j in waiting:
                        path=job(k,arm,j)/'done.json'
                        if not path.exists():
                            pending.append((k,arm,j));continue
                        f=read(path)['files'].get('full')
                        if not f:continue
                        h=rs[k].pocket
                        key=digest([h,f['sha256']])
                        out=TMP/'energy'/key
                        if key not in old and key not in seen and not (out/'score.json').exists():
                            seen.add(key)
                            futures.append(pool.submit(other,(h,f,out)))
                    waiting=pending
                    time.sleep(3)
            status('SUPPLEMENT',n=sum(f.result() for f in futures))
        return
    tasks={}
    for k,arm,j in read(TMP/'deco.json')[::-1]:
        f=read(job(k,arm,j)/'done.json')['files']['full']
        h=rs[k].pocket
        key=digest([h,f['sha256']])
        p=TMP/'energy'/key
        if key not in old and not (p/'score.json').exists():tasks[key]=(h,f,p)
    with ev.ProcessPoolExecutor(22,mp_context=ev.mp.get_context('fork')) as pool:
        n=sum(pool.map(other,tasks.values()))
    status('BACKFILL',n=n)
if __name__=='__main__':consume()
