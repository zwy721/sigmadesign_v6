"""Resume the immutable PB job list, yielding only the conflicting UUID."""
from launch import *
def main():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and read('GATE0.json')['passed'],'gate')
    fixed(START,W_SHA)
    fixed(R/'code/edm.py',sha(manifest(D,'code/edm.py')))
    fixed(R/'code/physics.py',sha(manifest(D,'code/physics.py')))
    root=BL/'queue/pb'
    jobs=read(BL/'jobs.json')+[[[k,s] for s in range(20,40)] for k in read(BL/'ids.json')]
    check(len(jobs)==655,'job list')
    devices=read('DEVICES.json')
    busy={}
    start=time.time()
    log=(TMP/'logs/gpu.log').open('a')
    def release(u,reason):
        proc,held,receipt=busy.pop(u)
        if proc.poll() is None:proc.terminate()
        rc=proc.wait()
        receipt.update(end=time.time(),returncode=rc,reason=reason)
        write('DEVICES.json',devices)
        for p,ino in held:
            if p.exists() and p.stat().st_ino==ino:p.unlink()
        return rc
    try:
        while True:
            for u in list(busy):
                p=busy[u][0]
                if p.poll() is not None:check(release(u,'exit')==0,'worker failed')
                elif apps(u)-{str(p.pid)}:
                    release(u,'yielded to external process')
                    status('YIELD',uuid=u)
            todo=sum(not (root/f'{i}.json').exists() for i in range(655))
            if not todo and not busy:break
            if todo>len(busy):
                for i,u in candidates():
                    if len(busy)>=todo:break
                    if u in busy or any(p.exists() for p in paths(i,u)):continue
                    held=[]
                    try:
                        for path in paths(i,u):
                            with path.open('x') as f:
                                held.append((path,os.fstat(f.fileno()).st_ino))
                                json.dump(dict(pid=os.getpid(),uuid=u,physical=int(i),task=R.name),f)
                        if (i,u) not in candidates():continue
                        env=dict(os.environ,CARD=i,CUDA_VISIBLE_DEVICES=u,PARENT34=str(os.getpid()),OUT=str(TMP/f'engine_pb_resume_{i}'))
                        proc=subprocess.Popen([sys.executable,'-Bu','code/worker.py','pb'],env=env,stdout=log,stderr=subprocess.STDOUT)
                        receipt=dict(child=proc.pid,cards={i:u},start=time.time())
                        busy[u]=proc,held,receipt
                        devices['leases'].append(receipt)
                        write('DEVICES.json',devices)
                        status('RESUME',child=proc.pid,uuid=u,remaining=todo)
                    except FileExistsError:continue
                    finally:
                        if u not in busy:
                            for p,ino in held:
                                if p.exists() and p.stat().st_ino==ino:p.unlink()
            time.sleep(5)
    finally:
        for u in list(busy):release(u,'supervisor shutdown')
    receipts=[]
    for i,job in enumerate(jobs):
        f=root/f'{i}.json'
        check(read(f)['job']==job,'receipt')
        receipts.append(sha(f))
    write(TMP/'pb_complete.json',dict(seconds=time.time()-start,tasks=655,hashes=receipts))
    status('PB_RELEASED')
if __name__=='__main__':main()
