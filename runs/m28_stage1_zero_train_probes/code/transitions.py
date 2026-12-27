"""Where do gains and losses occur? Only post-generation, paired analyses."""
from tables_b import *
from collections import Counter
import csv
def main():
    rows=list(csv.DictReader((B/'SLOTS.csv').open()))
    transitions=[];details=[];leave=[]
    for panel in ('D1','D2'):
        per=[{x['slot']:x for x in rows if x['panel']==panel and x['arm']==str(i)} for i in range(6)]
        for i,j in [(0,1),(0,2),(0,3),(0,4),(0,5),(1,2),(2,3)]:
            arr=[(x,per[j][k]) for k,x in per[i].items()]
            for k in ['success','joint','bad_direction','escaped','short','hard_overlaps']:
                w=Counter()
                for x,y in arr:
                    if x[k]==y[k]:continue
                    w[x['pocket']]+=int(y[k])-int(x[k])
                    transitions.append(dict(panel=panel,from_arm=i,to_arm=j,metric=k,slot=x['slot'],pocket=x['pocket'],seed=x['seed'],k=x['k'],
                      before=x[k],after=y[k],old_gate=x['success'],new_gate=y['success'],old_joint=x['joint'],new_joint=y['joint'],
                      old_fail=x['failure'],new_fail=y['failure'],new_pb_failure='|'.join(t for t in tests if y[t]=='0')))
                net=sum(w.values())
                loo=[100*(net-w[p])/87 for p in {x['pocket'] for x,_ in arr}]
                leave.append(dict(panel=panel,from_arm=i,to_arm=j,metric=k,changed_pockets=len(w),positive=sum(u>0 for u in w.values()),
                   negative=sum(u<0 for u in w.values()),delta_n=net,loo_min_pp=number(min(loo)),loo_max_pp=number(max(loo))))
            for k in ['bad_direction','escaped']:
                group=[(x,y) for x,y in arr if x[k]=='1' and y[k]=='0']
                details.append(dict(panel=panel,from_arm=i,to_arm=j,correction=k,corrected=len(group),
                   introduced=sum(x[k]=='0' and y[k]=='1' for x,y in arr),
                   gate_pass=sum(int(y['success']) for _,y in group),joint=sum(int(y['joint']) for _,y in group),
                   remaining_failures=json.dumps(Counter(f for _,y in group for f in y['failure'].split('|') if f),sort_keys=True)))
    for k,x in [('TRANSITIONS',transitions),('CORRECTIONS',details),('LEAVE_ONE_POCKET_OUT',leave)]:save(k,x)
if __name__=='__main__':main()
