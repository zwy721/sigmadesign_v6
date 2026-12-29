"""An exclusive physical/UUID lock spanning replay, W ablation, off check and inter."""
from inputs33 import *
import contextlib,subprocess,time,uuid

def paths(i,u):return [LOCKS/('gpu_'+s+'.lock') for s in (i,u)]
def owner():
    u=os.environ['CUDA_VISIBLE_DEVICES']
    for path in paths(os.environ['M33_CARD'],u):
        doc=read(path)
        check(doc['uuid']==u and doc['task']==R.name and doc['pid']==int(os.environ['M33_PARENT']),'lost UUID lock')

def query(*args):
    return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True).strip()
def candidates():
    for line in query('--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu').splitlines():
        i,u,g,total,free,util=line.split(', ')
        if 'A100' in g and '80GB' in g and int(total)>=80000 and int(free)>75*1024 and int(util)==0:
            if not query('-i',u,'--query-compute-apps=pid'):yield i,u

@contextlib.contextmanager
def exclusive():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules,'before lock')
    while True:
        for i,u in candidates():
            held=[]
            try:
                try:
                    for p in paths(i,u):
                        with p.open('x') as fp:
                            held.append((p,os.fstat(fp.fileno()).st_ino))
                            json.dump(dict(pid=os.getpid(),uuid=u,physical=int(i),task=R.name),fp)
                except FileExistsError:continue
                if (i,u) not in candidates():continue
                yield i,u
                return
            finally:
                for p,inode in held:
                    if p.exists() and p.stat().st_ino==inode:p.unlink()
        status('WAIT_GPU')
        time.sleep(20)

def run(i,u,stage,n):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,M33_PARENT=str(os.getpid()),M33_CARD=i)
    ps=[]
    try:
        for j in range(n):
            p=subprocess.Popen([sys.executable,'-Bu','code/worker33.py',stage,str(j),str(n)],
                env=dict(env,OUT=str(TMP/f'engine_{stage}_{j}')))
            ps.append(p)
        status('START',stage_name=stage,children=[p.pid for p in ps])
        while any(p.poll() is None for p in ps):
            check(all(p.poll() in (0,None) for p in ps),'worker failed '+stage)
            others=set(query('-i',u,'--query-compute-apps=pid').splitlines())-{str(p.pid) for p in ps}
            check(not others,'GPU conflict '+str(others))
            time.sleep(2)
        check(all(p.wait()==0 for p in ps),'failure '+stage)
    finally:
        for p in ps:
            if p.poll() is None:p.terminate()
        for p in ps:p.wait()
    status('COMPLETE',stage_name=stage)

def launch():
    data=panels()
    gate=read(TMP/'preflight.json')
    check(gate['frozen_changed']==0 and gate['canaries']==6,'preflight')
    def result(r,a):return read(folder(r,a)/'summary.json')
    with exclusive() as (i,u):
        check(not (R/'FINAL_CHECKS.json').exists(),'completed run')
        if (TMP/'slots').exists():(TMP/'slots').rename(TMP/('previous_'+uuid.uuid4().hex))
        gate.update(physical=int(i),uuid=u,workers_per_gpu=3)
        status('ACQUIRED',physical=i,uuid=u)
        run(i,u,'baseline',3)
        rows=[result(r,0) for r in data]
        for x,r in zip(rows,data):
            y=result(r,1)
            check(all(x[k]==y[k] for k in ('trace','main_rng','suffix_rng','terminal','probs_sha256','bare_sha256')),'A1 sharing')
            check(x['world_sha256']==r['ref']['world_sha'],'world')
        check(sum(bool(x['world_sha256']) for x in rows)==172,'world count')
        gate.update(replay=dict(initial=180,main_terminal=180,terminal=180,world_or_matching_absence=180,
            world_hashes=172,disconnected_without_output=8,shared_probs_and_pose=180,
            prior_and_terminal_digest=digest([[x[k] for k in ('initial','main_terminal','terminal','world_sha256')] for x in rows]),
            baseline_counts=EXPECTED,step_rng_verified=sum(17+9*x['W'] for x in rows)))
        write(TMP/'replay.json',gate)
        run(i,u,'split',3)
        for r,x in zip(data,rows):
            y=result(r,2)
            check(x['main_rng']==y['main_rng'] and x['row']['output']['bare_success']<=y['row']['output']['bare_success'],'A2 sharing/protection')
        run(i,u,'off',1)
        r,=[r for r in data if r['panel']=='D2' and r['slot']==0]
        control=result(r,'off')
        fields=['initial','main_terminal','trace','main_rng','suffix_trace','suffix_rng','terminal','world_sha256','probs_sha256']
        parity={k:control[k] for k in fields}
        check(all(control[k]==result(r,2)[k] for k in fields) and control['world_sha256'] and control['active_steps']==0,'off parity')
        gate.update(off_D2_slot0=dict(passed=True,**parity),passed=True)
        write('GATE0.json',gate)
        status('OFF_PARITY_PASS')
        run(i,u,'inter',3)
        for r in data:check(result(r,3)['active_steps']==11,'active')
        fixed(EMA,INTER_SHA)
        fixed(START,W_SHA)
        write(TMP/'inference.json',dict(gate=sha(R/'GATE0.json'),complete=True,slots=720))
    status('GPU_RELEASED')
if __name__=='__main__':launch()
