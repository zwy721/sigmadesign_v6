from card import *
def start():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    prev=TMP/'serial_stop'
    if (R/'GATE0.json').exists() and read('GATE0.json').get('stage')=='serial':
        for name in ('CONFIG.json','REPORT_B2A_LINKER_ZH.md','FINAL_CHECKS.json','GATE0.json'):
            p=R/name
            if p.exists():p.replace(prev/('archived_'+name))
    check(not (R/'DECISION_LOCK.json').exists(),'selection locked')
    audit()
    guard=R/'GATE0.json'
    if guard.exists():check(read(guard)['passed'],'failed gate')
    with exclusive() as env:
        def stage(name):
            check(all(read(p)["pid"]==os.getpid() and read(p)["uuid"]==CARD for p in paths),"parent lock")
            subprocess.run([sys.executable,'-Bu',str(R/'code'/(name+'.py'))],check=True,env=env)
        if not guard.exists():stage('gate30')
        g=read(guard)
        check(g['passed'] and g['estimated_training_minutes']<=100 and read('CONFIG.json')['training_minutes_max']==100,'gate')
        fixed(R/'CONFIG.json',g['config'])
        stage('fit30')
if __name__=='__main__':start()
