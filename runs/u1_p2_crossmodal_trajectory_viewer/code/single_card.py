"""Use the same physical device as the P2 run. No concurrent accelerator jobs."""
import os,subprocess
import device_p2 as gpu
from safety import W,read,status,check
if (W/'sm.json').exists():
    raise SystemExit(0)
check((W/'trained.json').exists() and len(read(W/'pep_check.json'))==8,'P2 endpoint gate')
target=read(W/'device_pep.json')['uuid']
gpu.RECORD='.work/device_small.json'
query=gpu.cards
gpu.cards=lambda:[r for r in query() if r[2]==target]
with gpu.exclusive() as info:
    status('U1_REPLAY',physical=info['physical'])
    subprocess.run(['bash','code/small_env.sh'],check=True,
                   env=dict(os.environ,PIN=target,CARD=str(info['physical'])))
status('RELEASED',physical=info['physical'])
