"""While the original lease runs CD or PB, let newly idle devices take PB tasks.
Only take early batches, leaving a final tail for the primary workers."""
from launch import *
def main():
    check(read('GATE0.json')['passed'] and not os.environ['CUDA_VISIBLE_DEVICES'],'gate')
    check(all((loc(k,s)/'meta.json').exists() for k in read(BL/'ids.json') for s in range(20,40)),'graphs')
    root=BL/'queue/pb'
    remaining=lambda:655-len(list(root.glob('*.lock')))
    busy={}
    log=(TMP/'logs/extra.log').open('a')
    def release(u,rc):
        proc,held,receipt=busy.pop(u)
        receipt.update(end=time.time(),returncode=rc)
        write(TMP/'extra'/f'{proc.pid}.json',receipt)
        for p,ino in held:
            if p.exists() and p.stat().st_ino==ino:p.unlink()
    try:
        while busy or remaining()>60:
            for u in list(busy):
                p=busy[u][0]
                if p.poll() is not None:
                    release(u,p.returncode)
                    check(p.returncode==0,'extra failure')
                else:check(not apps(u)-{str(p.pid)},'device conflict')
            if remaining()>60:
                for i,u in candidates():
                    if u in busy or any(p.exists() for p in paths(i,u)):continue
                    held=[]
                    try:
                        for path in paths(i,u):
                            with path.open('x') as f:
                                held.append((path,os.fstat(f.fileno()).st_ino))
                                json.dump(dict(pid=os.getpid(),uuid=u,physical=int(i),task=R.name),f)
                        if (i,u) not in candidates():continue
                        env=dict(os.environ,CARD=i,CUDA_VISIBLE_DEVICES=u,PARENT34=str(os.getpid()),OUT=str(TMP/f'engine_extra_{i}'))
                        proc=subprocess.Popen([sys.executable,'-Bu','code/extra_worker.py','pb'],env=env,stdout=log,stderr=subprocess.STDOUT)
                        receipt=dict(pid=proc.pid,physical=int(i),uuid=u,start=time.time())
                        busy[u]=proc,held,receipt
                        write(TMP/'extra'/f'{proc.pid}.json',receipt)
                        status('EXTRA',child=proc.pid,uuid=u)
                    except FileExistsError:continue
                    finally:
                        if u not in busy:
                            for p,ino in held:
                                if p.exists() and p.stat().st_ino==ino:p.unlink()
            if busy or remaining()>60:time.sleep(15)
    finally:
        for u in list(busy):
            p=busy[u][0]
            if p.poll() is None:p.terminate()
            release(u,p.wait())
if __name__=='__main__':main()
