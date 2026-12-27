"""Serve the back of the Vina queue. Never modify a running worker's files."""
from scoring import *
from concurrent.futures import ThreadPoolExecutor
import re
N=24
def work(d):
    if (d/'run.log').exists() or (d/'result.json').exists():return
    alt=d.with_name('parallel_'+d.name)
    alt.mkdir(exist_ok=True)
    for name in ('mol.sdf','receptor.pdbqt','score_plan.json'):
        if not (alt/name).exists():shutil.copyfile(d/name,alt/name)
        fixed(alt/name,sha(d/name))
    sc=one(alt)
    if (d/'run.log').exists() or (d/'result.json').exists():return
    # Commit a complete result as one atomic, create-only hard link.
    out=d/'parallel'
    out.mkdir(exist_ok=True)
    hashes={}
    for name,h in sc['hashes'].items():
        target=(d if name in ['receptor.pdbqt','mol.sdf','score_plan.json'] else out)/name
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():shutil.copyfile(alt/name,target)
        fixed(target,h)
        hashes[str(target.relative_to(d))]=h
    write(out/'journal.json',dict(sc,hashes=hashes))
    try:os.link(out/'journal.json',d/'result.json')
    except FileExistsError:pass
def main():
    pinned()
    check(read(B/'SCORING_PROTOCOL.json')['workers']==28,'base scheduler')
    active={};n=0
    with ThreadPoolExecutor(N) as pool:
        while not (B/'SCORED.json').exists():
            for d in list(active):
                if active[d].done():
                    active.pop(d).result()
                    n+=1
                    if n%10==0:print('CPU extra',n,flush=True)
            if len(active)<N:
                queue=[f for f in (TMP/'energy').glob('*/pb.json') if re.fullmatch('[0-9a-f]{64}',f.parent.name)
                    and not (f.parent/'run.log').exists() and not (f.parent/'result.json').exists() and f.parent not in active]
                for f in sorted(queue,key=lambda x:x.stat().st_mtime,reverse=True)[:max(0,min(N-len(active),len(queue)-18))]:
                    active[f.parent]=pool.submit(work,f.parent)
            time.sleep(8)
        for f in active.values():f.result()
    print('EXTRA_DONE')
if __name__=='__main__':main()
