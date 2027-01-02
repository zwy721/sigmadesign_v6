from inputs_s1a import *
import time,subprocess

def launch(stage):
    g=read('GATE0.json')
    check(g.get('terminals')==270 and g['input_pass'] and len(g['probes'])==6 and g['status']!='STOP','CPU gate')
    check(stage in ('heads','smoke') or stage[:-1] in ('base','more','last','upper') and stage[-1] in '456' and g['passed'],'stage')
    worker=R/('code/heads.py' if stage=='heads' else 'code/motion.py')
    if stage=='smoke':check(g['status']=='HEADS_PASS' and (TMP/'plans.json').exists(),'plan gate')
    n=2
    device='4' if stage in ('heads','smoke') else stage[-1]
    for p,h in PINS.items():fixed(p,h)
    import card
    def shared():
        for line in card.query('--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu').splitlines():
            i,u,name,total,free,util=line.split(', ')
            if i==device and 'A100' in name and int(total)>=80000 and int(free)>24*1024:
                yield i,u
    card.candidates=shared
    entry=sha(worker)
    with card.exclusive() as (i,u):
        fixed(worker,entry)
        peers=set(card.query('-i',u,'--query-compute-apps=pid').splitlines())
        status('ACQUIRED',peers=sorted(peers),physical=i,uuid=u,job=stage)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,M33C_PARENT=str(os.getpid()),M33C_CARD=i)
        ps=[]
        try:
            for rank in range(n):
                ps.append(subprocess.Popen([sys.executable,'-Bu',str(worker),stage,str(rank),str(n)],
                       env=dict(env,OUT=str(TMP/f'engine_{stage}_{rank}_{os.getpid()}'))))
            while any(p.poll() is None for p in ps):
                check(all(p.poll() in (None,0) for p in ps),'worker failed')
                others=set(card.query('-i',u,'--query-compute-apps=pid').splitlines())-{str(p.pid) for p in ps}-peers
                check(not others,'GPU conflict '+str(others))
                time.sleep(3)
            check(all(p.wait()==0 for p in ps),'worker failed')
            done=[read(TMP/f'{stage}_{j}_done.json') for j in range(n)]
            check(len({x['model_sha'] for x in done})==1,'worker model parity')
            write(TMP/(stage+'_done.json'),dict(done[0],workers=done))
        finally:
            for p in ps:
                if p.poll() is None:p.terminate()
            for p in ps:p.wait()
    status('GPU_RELEASED',job=stage)
    if stage=='heads':
        a,b=(x['records'] for x in done)
        check(a==b,'heads replay')
        for key,item in a.items():
            for kind,path in [('deco','probs.npy'),('editor','editor.npy')]:
                if kind not in item:continue
                files=[TMP/'heads'/str(j)/key/path for j in range(2)]
                for f in files:fixed(f,item[kind])
                check(files[0].read_bytes()==files[1].read_bytes(),'full probability bytes')
        check(sum('deco' in q for q in a.values())==73,'73')
        g.update(gpu_started=True,replay_uuid=u,status='HEADS_PASS',model_parameter_sha256=done[0]['model_sha'],
          full_deco_probabilities_bitwise=73,historical_DI_actions_byte_equal=73,historical_world_byte_equal=73,
          editor_replays=sum('editor' in q for q in a.values()),replay_digest=digest(a))
        write('GATE0.json',g)
        status('HEADS_PASS')
    if stage=='smoke':
        a,b=(x['outputs'] for x in done)
        check(a==b and len(a)==5 and done[0]['model_sha']==g['model_parameter_sha256'],'bitwise smoke')
        g.update(passed=True,status='PASS',smoke_uuid=u,bitwise=True,smoke=a,plans_sha256=sha(TMP/'plans.json'))
        write('GATE0.json',g)
        status('GATE0_PASS',uuid=u)
if __name__=='__main__':launch(sys.argv[1])
