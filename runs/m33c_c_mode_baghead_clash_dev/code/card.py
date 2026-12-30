"""An exclusive physical/UUID lock spanning the isolated rescue, proposal check and five-arm generation."""
from inputs_c import *
import contextlib,subprocess,time,uuid

def paths(i,u):return [LOCKS/('gpu_'+s+'.lock') for s in (i,u)]
def owner():
    u=os.environ['CUDA_VISIBLE_DEVICES']
    for path in paths(os.environ['M33C_CARD'],u):
        doc=read(path)
        check(doc['uuid']==u and doc['task']==R.name and doc['pid']==int(os.environ['M33C_PARENT']),'lost UUID lock')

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
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,M33C_PARENT=str(os.getpid()),M33C_CARD=i)
    ps=[]
    try:
        for j in range(n):
            p=subprocess.Popen([sys.executable,'-Bu','code/worker.py',stage,str(j),str(n)],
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
    gate=read(TMP/'input.json')
    rows=panels()
    check(gate['canaries']==6 and not (R/'FINAL_CHECKS.json').exists(),'gate')
    n=3
    with exclusive() as (i,u):
        status('ACQUIRED',physical=i,uuid=u)
        run(i,u,'rescue',1)
        run(i,u,'propose',n)
        history=archive()
        proposals={}
        for r in rows:
            slot=r['slot']
            p=read(prop(r,0))
            check(p['bag']==history[slot]['initial_bag'] and len(p['attempts'])==history[slot]['attempts'],'C0 history')
            proposals[slot]={a:digest(read(prop(r,a))) for a in [0,1,3]}
        models=read(TMP/'propose_0.json')['models']
        check(all(read(TMP/f'propose_{j}.json')['models']==models for j in range(n)),'model consistency')
        gate.update(models=models,physical=int(i),uuid=u,workers=n,passed=True,historical_proposals=90,
                    history_sha256=HIST_SHA,proposals_sha=digest(proposals),rescue=read(TMP/'rescue.json'))
        write('GATE0.json',gate)
        status('GATE0_PASS',C0_matches=90)
        run(i,u,'generate',n)
        fixed(START,W_SHA)
        fixed(EMA,M_SHA)
        for r in rows:
            x=[read(folder(r,a)/'summary.json') for a in range(5)]
            check(x[1]['proposal_sha']==x[2]['proposal_sha'] and x[0]['proposal_sha']==x[4]['proposal_sha'],'paired proposals')
            if x[1]['initial_bag']:
                check(x[2]['paths'][0]['reused_main'] and x[2]['paths'][0]['main']==x[1]['paths'][0]['main'],'paired MAIN')
        write(TMP/'complete.json',dict(slots=450,gate=sha(R/'GATE0.json'),workers=[read(TMP/f'generate_{j}.json')['anchor_calls'] for j in range(n)]))
    status('GPU_RELEASED')
if __name__=='__main__':launch()
