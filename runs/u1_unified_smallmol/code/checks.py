"""CPU-only checks for inference policy, paired denominators and output formatting."""
import safety
from safety import check,read,TMP
from unittest.mock import patch
from itertools import product
from pathlib import Path
import json, tempfile
import numpy as np
from geometry import rollback
from statistics_u1 import compare,summarize,V7,ENERGY,GEOM
from train import task_plan,schedule
from outputs import plot
import report

def test_sampling():
    sizes=[]
    for i in range(4001,16001):
        q,il,ie=task_plan(i)
        check(sum(q)==16 and q[0]>0,'effective batch')
        check(il==sum(s[1] for s in sizes[-5:]) if i<4007 else il>=18,'link counter')
        sizes.append(q)
    check(np.array(sizes).sum(axis=0).tolist()==[76800,43200,24000,24000,24000],'task mixture')
    check(schedule(1)==(0.,.0003) and abs(schedule(4500)[0]-2e-5)<1.e-12 and
          all(abs(v-1.e-6)<1.e-12 for v in schedule(16000)),'learning rates')

def test_rollback():
    def outcome(ok,e):
        return dict(output=dict(success=ok),geometry=dict(full=dict(E85=e,E75=e,pairs75=int(e>0))))
    for ok,new in product((0,1),repeat=2):
        check(rollback(outcome(ok,1.),outcome(new,0.),.4,.3)[0]==bool(new),'accept rescue')
        check(rollback(outcome(ok,0.),outcome(new,1.),.6,.2)[0]==bool(new and not ok),'protect pass')
    check(rollback(outcome(1,0.),outcome(1,0.),.6,.4)[0],'accept risk')

def test_statistics():
    # Synthetic in-memory data only. No test_dev or score files.
    groups={}
    for tag in ['A_SigmaDock','A_Frozen','A_U1','v6-6a_A3_D0','v7-2_Active',V7]+[
            f'{p}_{m}_{f}_{d}' for p,m in [('B','Frozen'),('B','U1'),('C','U1')] for f in ('NN','A3') for d in ('D0','D2')]:
        g=groups[tag]={}
        for i in range(90):
            d=float(tag=='A_U1')
            g[i]=dict(slot=i,pocket=str(i//3),seed=i%3,edited=0,added=0,success=0,strict=0,
                      RMSD=i+d,hit=int(i+d<2.),Score=None,**{k:0. for k in GEOM})
    ci=compare(groups)
    r=next(x for x in ci if x['metric']=='median_RMSD' and x['comparison']=='A_U1')
    check(r['n']==90 and r['lo95']==r['hi95']==r['delta']==1.,'cluster shifts')
    check(all(x['delta']==None and x['n']==0 for x in ci if x['metric']=='Score'),'score missing')
    g={k:summarize(v,k.startswith('A_')) for k,v in groups.items()}
    check(g[V7]['pass_rate']==0 and g[V7]['SA']==None and g[V7]['soft75']==None,'empty panel')
    h=read('CONFIG.json')
    v=dict(step=0,ema=False,selection_score=1.,ratios=dict(pose=1.,trajectory=1.),linker=1.,editor=1.,deco=1.,bag=1.)
    val=[dict(v,step=i,ema=i>4000) for i in range(0,16001,2000)]
    summary=dict(groups=g,decision=dict(best=dict(joint=dict(val[-1],eligible=True),frozen=val[1]),lr_reductions=0,
                 fallback=False),proposals=dict(first=0,unique=0,feasible=0,attempts=0))
    def stub(name):
        if name=='SCORING.json':return dict(inputs=0,new=0)
        if name=='EVAL_CONFIG.json':return dict(thresholds=dict(frozen=.2,joint=.2))
        return read(name)
    with patch.object(report,'read',stub),patch.object(report,'write') as put:
        report.render(summary,ci,val,[])
        check(put.call_count==1 and 'NA' in put.call_args.args[1],'report formatting')
    with tempfile.TemporaryDirectory(dir=TMP) as root:
        file=Path(root)/'curves.svg'
        plot([dict(step=i,lr=schedule(i),losses={k:1 for k in ['pose','linker','deco','editor','bag']})
                 for i in range(50,16001,50)],val,16000,file)
        check('<svg' in file.read_text(),'training figure')

if __name__=='__main__':
    test_sampling()
    test_rollback()
    test_statistics()
    print('sampling, schedules, rollback, paired bootstrap, empty scores, report and plots OK')
