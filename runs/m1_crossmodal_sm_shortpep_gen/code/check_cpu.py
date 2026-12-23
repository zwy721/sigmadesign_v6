"""Small offline numerical unit tests on synthetic statistics and admitted training inputs."""
import safety as s
from safety import *
s.PHASE='train'
import stats_m1 as st
import scoring_m1
from fit_m1 import lr,assess,BASE_SEED
from generate_m1 import ideal,raw,pocket
from pep_data import Library
import math
def main():
    ci=[]
    a=[dict(id=k,seed=j,hit=int(j==1),x=2+k,y=1,n=2) for k in range(4) for j in range(3)]
    b=[dict(r,hit=0,x=r['x']-1,y=0) for r in reversed(a)]
    st.paired(ci,'unit','a-b',a,b,'hit pass3/hit median/x fraction/y:n')
    for entry,t in zip(ci,[1/3,1,1,.5],strict=True):
        for label in ['delta','lo95','hi95']:check(abs(entry[label]-t)<1e-9,'statistic')
    for j in (1,3000,3001,3500,13000):check(all(x>0 for x in lr(j,0)),'schedule')
    check(math.isclose(lr(3500,0)[0],2.5e-5) and math.isclose(lr(13000,0)[0],2.5e-6),'backbone LR')
    check(math.isclose(lr(13000,0)[1],1.5e-5) and math.isclose(lr(3000,0)[0],1e-4),'head LR')
    def trial(r,flip):
        q=dict(joint_step=2000,step=5000,sm=dict.fromkeys(('linker','editor','deco','pose','trajectory'),r),
               pep=dict(median=5.,inv_ce=2.,flip=flip))
        ref=dict(q,step=3000,sm=dict.fromkeys(q['sm'],1.))
        assess(q,[ref]);return q['eligible']
    check(trial(1.05,.01) and not trial(1.0500001,.01) and not trial(1.0,.0100001),'selection limits')
    lib=Library()
    for k in lib.bins[0][:2]:
        x=lib.load(k)
        for seq in ('GGGG','WHGGP','KSQTRA'):
            z=ideal(pocket(x),seq)
            v=raw(z,z.graph.ref_pos)
            check(v['valid'] and v['connected'] and v['cut']<1e-4 and not v['flips'],'raw geometry')
    print('Passed bootstrap, scheduler, selection and ideal peptide geometry tests.')
if __name__=='__main__':main()
