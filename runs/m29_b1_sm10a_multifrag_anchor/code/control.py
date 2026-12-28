from safety import *
from runtime import cards,free
import subprocess,contextlib,time
UUID={2:'GPU-543b3145-8f29-84a9-c3c6-ddfda4327da0',6:'GPU-0bf3263e-edc5-ad26-8c2c-1dd23cdee771',7:'GPU-a791b56b-8def-77f2-626c-c2d790bcd96d'}
def idle():
    table={int(c[0]):c for c in cards()}
    for i,u in UUID.items():check(table[i][2]==u,'physical UUID drift')
    return all(free(table[i]) for i in UUID)
@contextlib.contextmanager
def exclusive():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules,'premature CUDA')
    while not idle() or any((LOCKS/f'gpu_{i}.lock').exists() for i in [*UUID,*UUID.values()]):
        status('WAIT_267');time.sleep(30)
    acquired=[]
    try:
        for i,u in UUID.items():
            for key in (str(i),u):
                path=LOCKS/f'gpu_{key}.lock'
                with path.open('x') as f:
                    acquired.append((path,os.fstat(f.fileno()).st_ino))
                    json.dump(dict(pid=os.getpid(),uuid=u,physical=i,task=R.name),f)
        check(idle(),'competing user')
        yield dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(UUID.values()),B1_PID=str(os.getpid()))
    finally:
        for p,inode in acquired:
            if p.exists() and p.stat().st_ino==inode:p.unlink()
def verify():
    check(read('SPLIT_AUDIT.json')['passed'] is True and boundary_tests()==6,'CPU gate')
    fixed(R/'INPUT_LOCK.json',read('DATA_INVENTORY.json')['input_lock_sha'])
    for p,h in read('INPUT_LOCK.json').items():fixed(Path(p),h)
    check(read('SPLIT_AUDIT.json')['canonical_replay'],'missing canonical replay')
    for filename in ('BARE_AUDIT.json','PB_POCKET_AUDIT.json'):
        check(read(filename)['passed'],'supplemental overlap')
    assets()
    roster()
    for p,h in read('CODE_LOCK.json').items():fixed(Path(p),h)
def ownership(rank):
    i=list(UUID)[rank]
    for key in (str(i),UUID[i]):
        lock=read(LOCKS/f'gpu_{key}.lock')
        check(lock['uuid']==UUID[i] and lock['pid']==int(os.environ['B1_PID']),'ownership')
