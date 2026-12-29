"""Optional CPU tail queue for an already running 32-worker score job.
Use the same keyed journal and locks. Only select new jobs well behind the head.
A fresh score.sh uses one 56-worker pool instead.
"""
from inputs33 import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import time
import score33 as scoring

def backfill():
    data=panels()
    scoring.pinned_score()
    scoring.boxes=read(B/'BOXES.json')
    root=TMP/'energy'
    pending=set()
    seen=set()
    ordered={}
    total=0
    with ProcessPoolExecutor(24,mp_context=mp.get_context('fork')) as pool:
        while True:
            for task in list(pending):
                if task.done():
                    task.result()
                    pending.remove(task)
            for arm in range(4):
                for r in data:
                    path=folder(r,arm)/'summary.json'
                    if path in seen or not path.exists():continue
                    doc=read(path)
                    f=doc['row']['files'].get('full')
                    seen.add(path)
                    if not f:continue
                    h=r['pocket']
                    k=digest([h,f['sha256']])
                    ordered.setdefault(k,(arm,path.stat().st_mtime,h,f,root/k))
            # Ignore auxiliary jobs already prepared or in flight. An atomic publish of
            # the prepared structure makes the two callers share one Vina execution.
            active=sum(not (root/f.stem/'result.json').is_file() for f in root.glob('*.lock') if (root/f.stem/'pb.json').exists())
            room=min(24-active,24-len(pending))
            early=sum(a<3 and not dest.exists() for a,t,h,f,dest in ordered.values())
            if room>0 and early<45:
                queue=sorted((t,h,k) for k,(a,t,h,f,dest) in ordered.items() if not dest.exists())
                for t,h,k in reversed(queue[48:]):
                    if room<=0:break
                    arm,stamp,h,f,dest=ordered[k]
                    if arm!=3 or (root/(k+'.lock')).exists():continue
                    # Leave at least 48 older jobs to the head, including its 32 active workers.
                    if sum(s<t-5 for s,_,_ in queue)<48:continue
                    pending.add(pool.submit(scoring.evaluate,(h,f,dest)))
                    total+=1
                    room-=1
                if total:status('BACKFILL',submitted=total,active=len(pending),remaining=len(queue))
            if len(seen)==720 and not pending and early<45 and (room>0 or total==0):break
            time.sleep(5)
    status('TAIL_COMPLETE',submitted=total)
if __name__=='__main__':backfill()
