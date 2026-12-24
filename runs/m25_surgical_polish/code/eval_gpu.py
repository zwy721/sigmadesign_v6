"""One immutable inference shard per physical GPU, shared contexts permitted."""
from device_m2 import *
def run():
    preflight(True)
    slot=int(sys.argv[1])
    check(slot in (0,1,2),'shard')
    task='shard'+str(slot)
    if (W/(task+'.done')).exists():
        check(read(W/(task+'.done'))['checkpoint']==sha(WEIGHT),'checkpoint')
        return
    os.environ['OUT']=str(W/('engine_'+task))
    dev,info=setup(5+slot)
    write(W/(task+'.device.json'),dict(info,tf32=False,amp=False,deterministic=True))
    from eval_m2 import run as execute
    status('SHARD_START',task=task,card=slot+5)
    execute(dev,task)
if __name__=='__main__':guard(run)
