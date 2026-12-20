"""Pure CPU synthetic test with identical arms, paired changes and missing observations."""
from report7 import *
def check():
    rows=[];scores=[]
    for arm in ARMS:
        for i in range(90):
            passed=bool(i%3==0 or (arm!=ARMS[0] and i%3==1))
            out=dict(success=int(passed),strict=int(passed),connected=1,physical=1,valid_bare=1,valid_final=1,trigger=0,adopt=0,bare_success=1,
                failure=[] if passed else ['bad_direction'],raw_s=1.,w1_s=0.)
            rows.append(dict(arm=arm,pocket=str(i//3),slot=i*4,seed=PANEL[i%3],streams={},input_sha='mock',prior_sha='mock',bag=[0,1],
                output=out,geometry={'bare':{'pairs75':0},'full':{'pairs75':0}},links=dict(errors=[0.,.2],cosine=[.9]),standalone_s=1.,elapsed_s=1.,deco_s=0.))
            for k in ['bare','full']:
                q=dict(arm=arm,pocket=str(i//3),slot=i*4,kind=k,status='NA')
                if i!=0:
                    q.update(status='OK',Score=-1.,Min=-2.,optimized_valid=True,unchanged_stereo=True,optimized_check=dict(pass_geometry=True,pairs75=0))
                scores.append(q)
    doc,ci=statistics(rows,scores)
    find=lambda key:next(x for x in ci if x['metric']==key)
    assert find('full_Min')['matched_units']==29 and find('full_Min')['difference']==0.
    assert find('Pass@3')['difference']==0. and find('fail_bad_direction')['fixed']==30
    assert find('success')['diff_low']==find('success')['diff_high']==1/3
    assert abs(find('length_MAE_A')['estimate']-.1)<1.e-8
    assert all(not x['difference'] for x in ci if x['reference']==ARMS[1])
    summary=dict(direction_NLL=4.,top1=.2,target_MAE_A=1.,bad_mass=.8)
    dummy=lambda steps:[dict(step=s,static=summary,proxy=summary,score=4.) for s in steps]
    first,second=dummy(range(2000,16001,2000)),dummy(range(0,8001,1000))
    for image in [learning(first,second),compare(ci)]:ET.fromstring(image)
    dag=dict(hard=200,successes=700,other=100,sampled_successes=200,success_replacement=0,train_states=1600,proxy_states=512)
    choice=dict(fallback=True,best_sha='mock',best_step=0)
    result=render(doc,ci,first,second,dag,choice,choice,read('UNIT_TESTS.json'),dict(unique=270,reused_from_v66a=60))
    assert '—' not in result.replace(' − ','') and '配对差值' in result
    print('Synthetic test passed',len(ci),'intervals, two valid SVGs, report length',len(result))
if __name__=='__main__':check()
