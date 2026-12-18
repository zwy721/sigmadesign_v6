"""After the CUDA process exits, check device release and seal the run."""
import subprocess
import sys
import time
from sigmadesign6.common import read,write,now,path,sha

r=path('R')
rc=int(sys.argv[1])
d=read(r/'DEVICE.json')
state=read(r/'STATE.json') if (r/'STATE.json').exists() else dict(step=0,stage='启动失败')
pid=str(d.get('pid',''))
for attempt in range(20):
    out=subprocess.check_output(['nvidia-smi','-i','3','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    if not pid or pid not in out.splitlines():
        break
    time.sleep(1)
else:
    raise RuntimeError('GPU 3 still has the worker PID')
state.update(worker_exit=rc,worker_released=True,finished=now())
if rc==0:
    result=read(r/'RESULTS.json')
    assert read(r/'UNIT_TESTS.json')['passed'] and state['arms']['A']['step']==20000
    assert result['C'][result['winner']]['sdf_readback']==20 and (r/'REPORT_V6_2D_DECO_ZH.md').is_file()
    for meta in result['arms'].values():
        assert sha(path('BIG')/meta['file'])==sha(r/meta['file'])==meta['sha256']
    state['stage']='已完成，GPU 3 作业进程已退出'
live=r/'LIVE_PROGRESS.md'
if live.exists():
    lines=live.read_text().splitlines()
    lines[0]='# v6-2d-deco · '+state['stage']
    write(live,'\n'.join(lines)+f"\n\n{now()}　GPU 3 上本作业进程已退出，退出码 {rc}。\n")
write(r/'STATE.json',state)
manifest=r/'ARTIFACTS.sha256'
files=[p for p in sorted(r.rglob('*')) if p.is_file() and p!=manifest and 'tmp' not in p.relative_to(r).parts]
write(manifest,''.join(f'{sha(p)}  {p.relative_to(r)}\n' for p in files))
subprocess.run(['sha256sum','-c','--quiet',manifest.name],cwd=r,check=True)

