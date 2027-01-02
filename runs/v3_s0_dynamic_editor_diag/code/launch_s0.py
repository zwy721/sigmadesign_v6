from inputs_s0 import *
import time,subprocess

def launch(stage):
    g=read(TMP/'input.json')
    check(g['verified_terminals']==270 and g['start_gentle']==8 and digest(read(TMP/'hashes.json'))==g['slots_digest'],'CPU gate')
    for p,h in PINS.items():fixed(p,h)
    import card
    def shared():
        for line in card.query('--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu').splitlines():
            i,u,name,total,free,util=line.split(', ')
            if i in ((stage[-1],) if stage.startswith(('fill','oracle')) else ('4','5','6')) and 'A100' in name and int(total)>=80000 and int(free)>24*1024:
                yield i,u
    card.candidates=shared
    worker=R/'code/delete.py'
    entry=sha(worker)
    if stage!='diag':
        check(stage in ('t3','rule','oracle4','oracle5','oracle6','fill5','fill6') and read('GATE0.json')['passed'] and (TMP/('rule.json' if stage.startswith('fill') else stage+'.json')).is_file(),'generation prerequisites')
    with card.exclusive() as (i,u):
        fixed(worker,entry)
        peers=set(card.query('-i',u,'--query-compute-apps=pid').splitlines())
        status('ACQUIRED',peers=sorted(peers),physical=i,uuid=u,job=stage)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,M33C_PARENT=str(os.getpid()),M33C_CARD=i)
        n=1 if stage in ('diag','t3') else 2 if stage.startswith(('fill','oracle')) else 4
        ps=[]
        try:
            for rank in range(n):
                ps.append(subprocess.Popen([sys.executable,'-Bu',str(worker),stage,str(rank),str(n)],
                       env=dict(env,OUT=str(TMP/f'engine_{stage}_{rank}'))))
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
if __name__=='__main__':launch(sys.argv[1])
