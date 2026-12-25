"""Restart from the first incomplete CPU step. Preserve every completed score."""
from locked import *
import subprocess
def run():
    lock=sealed()
    for step,args,artifact in [('audit',['cases'],'CASE_INDEX.json'),('audit',[],'GEOMETRY.json'),
                              ('scoring',[],'SCORING.json'),('verify',[],'WORLD_CHECK.json')]:
        if (R/artifact).exists():continue
        while True:
            rc=subprocess.call([sys.executable,'-B','-u','code/seal/'+step+'.py',*args])
            if (R/'STOP.json').exists():raise SystemExit(1)
            if rc==0 and (R/artifact).is_file():break
            q=TMP/(step+'_error.json')
            e=read(q) if q.exists() else dict(kind='exit',detail=str(rc))
            recover('CPU/'+step+'/'+e['kind'],e['detail'],step)
            if e['kind'] not in ('OSError','RuntimeError','TimeoutError','BrokenPipeError','exit'):
                raise SystemExit(75)
            time.sleep(4)
if __name__=='__main__':guard(run,'post')
