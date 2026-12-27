"""Resume specifically the interrupted rank, without touching live ranks or accepted results."""
from probes import *
if __name__=='__main__':
    check(read(B/'PREFLIGHT.json')['passed'] and read(B/'PREFLIGHT.json')['code']==sha(R/'code/B.sha256'),'gate')
    check(read(TMP/'gen/D2/20/common/M2_OPEN_BASE.json')['row']['connected']==0,'resume condition')
    before=read(TMP/'full_5_7.json')
    check(not any(str(before['pid'])==pid for _,pid in __import__('cards28').busy()),'rank live')
    with acquire(1,'resume_rank5') as env:
        subprocess.run([sys.executable,'-Bu',str(R/'code/probes.py'),'full','5','6'],env=env,check=True)
    print('RANK5_COMPLETE')
