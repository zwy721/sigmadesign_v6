"""Independent CPU consumers. No outcome goes back to any geometry policy."""
from queue_s1a import *
import time
setup()
import evaluate_c as ev
def run(batch):
    check(read('GATE0.json')['passed'],'gate')
    for p,h in PINS.items():fixed(p,h)
    ev.pinned_score()
    ev.boxes=read(B/'BOXES.json')
    rows=read(CACHE71/'sets.json')['train']
    ev.molecules={x['inchi14'] for x in rows}
    ev.scaffolds={x['scaffold'] for x in rows}
    check((len(rows),len(ev.molecules),len(ev.scaffolds))==(52925,5116,3987),'reference')
    root=TMP/'energy'
    root.mkdir(exist_ok=True)
    _,rs=execution()
    old={digest([r.pocket,r.world_sha256]) for r in rs.values() if r.world_sha256}
    pending=read(TMP/(batch+'.json'))
    submitted={}
    n=0
    width=dict(base=44,deco=22,more=36,last=16,upper=16)[batch]
    with ev.ProcessPoolExecutor(width,mp_context=ev.mp.get_context('fork')) as pool:
        while pending or any(q is not None for q in submitted.values()):
            wait=[]
            for k,arm,j in pending:
                path=job(k,arm,j)/'done.json'
                if not path.exists():
                    wait.append([k,arm,j]);continue
                rec=read(path)
                f=rec['files'].get('full')
                if not f:
                    check(not rec['output']['success'],'no molecule');continue
                fixed(TMP/f['path'],f['sha256'])
                h=rs[k].pocket
                key=digest([h,f['sha256']])
                if key in old or key in submitted:continue
                submitted[key]=pool.submit(ev.evaluate,(h,f,root/key))
            pending=wait
            for key,q in submitted.items():
                if q and q.done():
                    q.result()
                    n+=1
                    submitted[key]=None
                    if n%10==0 or n==1:status('SCORED',n=n,unique=len(submitted),waiting=len(wait))
            time.sleep(2)
    check(n==len(submitted),'unique')
    write(TMP/(batch+'_scored.json'),sorted(submitted))
    status('EVAL_PASS',batch=batch,n=n)
if __name__=='__main__':run(sys.argv[1].split('_')[1])
