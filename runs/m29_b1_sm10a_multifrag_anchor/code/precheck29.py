"""CPU-only regression tests. No blind input or GPU needed."""
from report29 import *
from unittest.mock import patch

def main():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'unexpected GPU')
    for file in sorted((R/'code').iterdir()):
        if file.suffix=='.py':compile(file.read_bytes(),str(file),'exec')
        if file.suffix=='.sh':subprocess.run(['bash','-n',str(file)],check=True)
    plan=read('ACCEPTANCE_PLAN.json')
    old=[dict(seed=i%3,pocket=str(i//3),joint=0,success=0,pb_pass=None) for i in range(90)]
    new=[dict(x,joint=1,success=1,pb_pass=1) for x in old]
    ci=list(paired('D2_B1_minus_M25',old,new,['joint','conditional','Score'],plan['paired']))
    check(ci[0]['lo']==ci[0]['hi']==100 and ci[0]['draws']==2000 and ci[1]['after']==100 and
        ci[1]['before']==ci[2]['delta']==None,'CI synthetic')
    t=dict(D1_B1=dict(joint=63),D2_B1=dict(joint=32),PB30_B1=dict(joint=19))
    check(decide(t,ci,plan)[0]=='Go','threshold')
    for x in t.values():
        x['joint']-=1
        check(decide(t,ci,plan)[0]=='No-Go','lower bound')
        x['joint']+=1
    ci[0]['lo']=0.
    check(decide(t,ci,plan)[0]=='No-Go','paired lower bound')
    try:next(paired('bad',old,new[::-1],['joint'],plan['paired']))
    except Stop:pass
    else:raise AssertionError('unpaired slots allowed')
    check(boundary_tests()==6,'hook')
    if not (R/'DECISION_LOCK.json').exists():
        for name in ['post','prepare29','crystal','develop','scoring29','report29']:
            proc=subprocess.run([sys.executable,'-B',str(R/'code'/(name+'.py'))],capture_output=True,text=True)
            check(proc.returncode and 'FileNotFoundError' in proc.stderr and 'DECISION_LOCK.json' in proc.stderr.splitlines()[-1],
                  'fail-closed test '+name+' '+proc.stderr[-400:])
    from boxes import pinned
    pinned()
    print('CPU_POST_TESTS_OK')
if __name__=='__main__':main()
