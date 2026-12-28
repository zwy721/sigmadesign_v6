"""Start the pinned trainer under project locks, stop only our launcher on a foreign PID."""
from control import *
from runtime import busy

def owned(pid,parent):
    try:
        while pid>1:
            if pid==parent:return True
            pid=int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[1])
        return False
    except (FileNotFoundError,ProcessLookupError):return True

def conflict(parent):
    return [i for i,u in UUID.items() for card,pid in busy() if card==u and not owned(int(pid),parent)]

def supervise():
    check(not (R/'DECISION_LOCK.json').exists(),'already locked')
    if (R/'GATE0.json').exists():
        fixed(R/'CONFIG.json',read('GATE0.json')['config'])
        fixed(R/'CODE_LOCK.json',read('CONFIG.json')['code'])
        check(read('GATE0.json')['passed'] and read('CONFIG.json')['devices']==list(UUID.values()),'device or gate drift')
    else:
        check(not (TMP/'progress.pt').exists(),'checkpoint without gate')
    status('CPU_VERIFY_267')
    verify()
    while not (R/'DECISION_LOCK.json').exists():
        with exclusive() as env:
            verify()
            check(idle(),'late contender')
            p=subprocess.Popen([sys.executable,'-Bu','-m','torch.distributed.run','--standalone','--nproc_per_node=3','code/fit29.py'],env=env)
            status('LAUNCHED_267',launcher=p.pid,devices=UUID)
            try:
                while p.poll() is None:
                    other=conflict(p.pid)
                    if other:
                        status('CONFLICT',physical=other)
                        p.terminate()
                        p.wait()
                        break
                    time.sleep(2)
                else:
                    check(p.returncode==0 and (R/'DECISION_LOCK.json').exists(),'training stopped; inspect log')
                    return
            finally:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
        time.sleep(20)
if __name__=='__main__':supervise()
