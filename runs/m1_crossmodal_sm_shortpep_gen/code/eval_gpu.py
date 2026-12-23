"""One process per independent test shard, one UUID at a time."""
import safety as s
from safety import *
import runtime
from unittest.mock import patch

def main():
    task=sys.argv[1]
    check(task in ['shard0','shard1','shard2'] and LOCK.is_file(),'lock first')
    decision=read(LOCK)
    fixed(WEIGHT,decision['sha256'])
    fixed(MONITOR,decision['curves'])
    fixed(R/'CONFIG.json',decision['config'])
    s.PHASE='blind'
    if (W/(task+'.done')).exists():
        check(read(W/(task+'.done'))['checkpoint']==decision['sha256'],'old task')
        return
    os.environ['OUT']=str(W/('engine_'+task))
    inventory=runtime.cards()
    active={u for u,_ in runtime.busy()}
    write(W/(task+'.inventory.json'),dict(rows=inventory,active=sorted(active),
          locks=sorted(p.name for p in LOCKS.glob('gpu_*.lock'))))
    device=W/(task+'.device.json')
    def where(p):return device if str(p)=='DEVICE.json' else R/p
    with patch.object(runtime,'read',lambda p:read(where(p))),patch.object(runtime,'write',lambda p,q:write(where(p),q)):
        with runtime.exclusive() as info:
            dev=runtime.setup(info)
            status('SHARD_START',task=task,card=info['physical'],scanned=len(inventory))
            from eval_m1 import run
            run(dev,task)
    status('EVAL_GPU_RELEASED',task=task,card=info['physical'])

if __name__=='__main__':guard(main)
