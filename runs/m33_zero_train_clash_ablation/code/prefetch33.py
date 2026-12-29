"""Fill the tail of the pending structure queue, leaving the active head untouched."""
import score33 as sc
from inputs33 import *
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
data=panels()
sc.pinned_score()
sc.boxes=read(B/'BOXES.json')
d=TMP/'energy'
def pair(r,a):
    p=folder(r,a)/'summary.json'
    if p.exists():
        q=read(p)
        if q['world_sha256']:
            return digest([r['pocket'],q['world_sha256']]),q['row']['files']['full']
earlier={v[0] for a in (0,1,2) for r in data if (a<2 or r['panel']=='D1') if (v:=pair(r,a))}
def waiting():
    return sum(not (d/k/'pb.json').exists() for k in earlier)
check(waiting()>80,'headroom')
todo=[(r,2) for r in reversed(data) if r['panel']=='D2']+[(r,3) for r in data]
seen=set(earlier)
pending=set()
with ProcessPoolExecutor(24,mp_context=mp.get_context('fork')) as pool:
    while todo or pending:
        for x in list(pending):
            if x.done():
                x.result()
                pending.remove(x)
        if todo and len(pending)<24:
            # Earlier tasks occupy all 32 head workers. Publish any new prepared
            # structures before they can be reached, then use a locked Vina worker.
            if waiting()<45:
                todo=[]
                continue
            for r,a in list(todo):
                if len(pending)>=24:break
                if not (folder(r,a)/'summary.json').exists():continue
                todo.remove((r,a))
                item=pair(r,a)
                if item is None:continue
                k,f=item
                if k in seen:continue
                seen.add(k)
                if (d/k).exists():continue
                pending.add(pool.submit(sc.evaluate,(r['pocket'],f,d/k)))
            print('prefetched',len(seen)-len(earlier),'in flight',len(pending),'head',waiting(),flush=True)
        time.sleep(3)
