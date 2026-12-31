"""One-shot local completion barrier for the explicitly requested unattended run."""
from safety import *
import subprocess
def session(name):
    return subprocess.run(['tmux','has-session','-t','=m34_'+name],capture_output=True).returncode==0
def run():
    start=time.time()
    retried=set()
    while True:
        left=[]
        for name,target in [('gpu',TMP/'pb_complete.json'),('score_cd',EV/'cd_done.json'),
                            ('rank',BL/'ranking_complete.json'),('redock',EV/'redock_done.json')]:
            if target.exists():continue
            left.append(name)
            if session(name):continue
            if name=='score_cd' and name not in retried:
                retried.add(name)
                subprocess.run(['tmux','new-session','-d','-s','m34_score_cd','-c',str(R),
                    'source code/env.sh && "$PY" -Bu code/score_cd.py >>.work/logs/score_cd.retry 2>&1'],check=True)
                continue
            raise Stop('missing completion receipt: '+name)
        if not left:break
        time.sleep(60)
    for f in ['priors','final34','statistics34']:
        subprocess.run([sys.executable,'-Bu','code/'+f+'.py'],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],check=True)
    write(TMP/'READY.json',dict(verified=True,manifest=sha(R/'ARTIFACTS.sha256'),time=time.time()))
if __name__=='__main__':
    try:run()
    except Exception as e:
        write(TMP/'ATTENTION.json',dict(error=str(e),time=time.time()))
        raise
