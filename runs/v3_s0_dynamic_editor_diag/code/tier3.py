from plan import *
jobs=[]
for r in data():
    groups=tiers(r)
    if 3 not in groups:continue
    rule=groups[3][0]['frag_idx']
    if rule!=groups[30][0]['frag_idx']:jobs.extend([r.key,rule,s] for s in ARMS)
check(len(jobs)==6,'tier3')
write(TMP/'t3.json',jobs)
status('T3_GLOBAL',jobs=jobs)
