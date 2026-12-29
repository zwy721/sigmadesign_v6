"""Exclusive one-UUID PB30 inference."""
from safety import *
import contextlib,subprocess,time,uuid

def paths(i,u):return [LOCKS/('gpu_'+s+'.lock') for s in (i,u)]
def owner():
    u=os.environ['CUDA_VISIBLE_DEVICES']
    for path in paths(os.environ['M33B_CARD'],u):
        doc=read(path)
        check(doc['uuid']==u and doc['task']==R.name and doc['pid']==int(os.environ['M33B_PARENT']),'lost UUID lock')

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
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,M33B_PARENT=str(os.getpid()),M33B_CARD=i)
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
    gate=read(TMP/'audit.json')
    initial=read(TMP/'initial.json')
    check(initial['checked']==1200 and initial['passed'] and gate['m28_m29_priors']==600 and gate['canaries']==6,'inputs')
    with exclusive() as (i,u):
        status('ACQUIRED',physical=i,uuid=u)
        run(i,u,'equivalence',1)
        parity=read(TMP/'parity.json')
        check(parity['max_terminal_error_A']<1.e-5,'native equivalence')
        gate.update(physical=int(i),uuid=u,initial=initial,equivalence=parity,inference_gate=True)
        write(TMP/'gpu_gate.json',gate)
        run(i,u,'generate',3)
        fixed(START,W_SHA)
        write(TMP/'gpu_done.json',dict(complete=True,gate=sha(TMP/'gpu_gate.json')))
    status('GPU_RELEASED')
if __name__=='__main__':launch()
