"""Use one previously admitted A100. Yield on a new foreign compute PID."""
from decision31 import *
import signal

def descendant(pid,parent):
    try:
        while pid>1:
            if pid==parent:return True
            pid=int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[1])
    except (FileNotFoundError,ProcessLookupError):return True
    return False
def watch(i,stage):
    with exclusive([i]) as ids:
        status('SERIAL_CARD',physical=i,uuid=CARDS[i],job=stage)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=i,CUDA_DEVICE_ORDER='PCI_BUS_ID',M31_PARENT=str(os.getpid()),
            M31_RANK='0',M31_CARDS=i)
        proc=subprocess.Popen([sys.executable,'-Bu',str(R/'code'/(stage+'.py'))],env=env)
        try:
            while proc.poll() is None:
                time.sleep(4)
                out=subprocess.check_output(['nvidia-smi','-i',i,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
                if proc.poll() is None and any(not descendant(int(pid),proc.pid) for pid in out.split()):
                    status('YIELD_CARD',physical=i)
                    proc.send_signal(signal.SIGINT)
                    proc.wait()
                    return False
            check(proc.returncode==0,'worker failed')
            return True
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                proc.wait()
if __name__=='__main__':
    stage=sys.argv[1]
    check(stage in ('resume31','dev31'),'stage')
    cfg=approved()
    if stage=='dev31':locked()
    while True:
        free=[i for i in reversed(cfg['devices']) if not any(p.exists() for p in paths(i)) and idle(i)]
        if free:
            if watch(free[0],stage):break
            if stage=='resume31' and (R/'DECISION_LOCK.json').exists():break
        else:
            status('WAIT_GPU')
            time.sleep(30)
