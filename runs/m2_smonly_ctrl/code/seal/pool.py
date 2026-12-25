"""One flock covers one paired NN/A3 slot. Death releases the flock, never a partially committed journal."""
from safety import *
T=TMP/('slots_'+PANEL)
def claim():
    import torch
    for s in range(1000):
        if (R/'STOP.json').exists():raise SystemExit(1)
        if (T/f'{s:04}.done').exists():continue
        with (T/f'{s:04}.lock').open('a') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if (T/f'{s:04}.done').exists():continue
            while torch.cuda.mem_get_info()[0]<10*2**30:
                torch.cuda.empty_cache()
                status('WAIT_HEADROOM',slot=s)
                time.sleep(10)
            yield s
def commit(s,journal):
    p=T/f'{s:04}.done'
    check(not p.exists() and len(journal)==(3 if PANEL=='C' else 2)
          and all(k.startswith(f'{PANEL}/{s:04}/') for k in journal),'disjoint writers')
    write(p,dict(worker=WORKER,hashes=journal,config=sha(R/'SEAL_CONFIG.json')))
