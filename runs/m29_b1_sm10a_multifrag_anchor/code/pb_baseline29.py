"""Apply the same finite-test policy to the archived m28 Base_A3 structures."""
from post import *
import multiprocessing as mp
def audit(r):
    import scoring as sc
    import pandas as pd
    h=r['pocket']
    d=M28/'.work/energy'/digest([h,r['world_sha']])
    pb=read(d/'pb.json')
    p=d/'raw.sdf'
    rec=TMP/'receptors'/h/'protein.pdb'
    fixed(p,pb['sdf'])
    fixed(rec,pb['receptor'])
    check(pb['source']==r['world_sha'] and pb['receptor']==sc.boxes[h]['protein'] and
        int(r['pb_pass'])==pb['passed'] and all(pb['tests'][k]==int(r[k]) for k in sc.checks),'m28 join')
    df=sc.PB.bust(p,None,rec,full_report=True)
    check(list(df.columns[:22])==sc.checks and len(df)==1,'m28 schema')
    tests={k:None if pd.isna(df.iloc[0][k]) else int(bool(df.iloc[0][k])) for k in sc.checks}
    check(all(x==int(r[k]) for k,x in tests.items() if x is not None),'nonmissing test difference')
    q=dict(panel=r['panel'],slot=int(r['slot']),pocket=h,seed=int(r['seed']),success=int(r['success']),source=r['world_sha'],
        tests=tests,legacy=int(r['pb_pass']),strict=int(all(tests.values())),missing=[k for k,x in tests.items() if x is None])
    write(TMP/'baseline_pb'/f"{r['panel']}_{r['slot']}.json",q)
    return q

if __name__=='__main__':
    locked()
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'cpu')
    for f,h in read('BLIND_CODE_LOCK.json').items():fixed(Path(f),h)
    import scoring as sc
    sc.pinned()
    base=[x for x in csv.DictReader((M28/'task1b/SLOTS.csv').open()) if x['arm']=='0']
    check(len(base)==180,'m28 rows')
    (TMP/'baseline_pb').mkdir(exist_ok=True)
    with futures.ProcessPoolExecutor(12,mp_context=mp.get_context('fork')) as pool:
        rows=list(pool.map(audit,[r for r in base if r['world_sha']]))
    pin('PB_BASELINE_AUDIT.json',dict(total=len(rows),decision=sha(R/'DECISION_LOCK.json'),code=sha(R/'code/pb_baseline29.py'),
            results=digest(rows),missing=[r for r in rows if r['missing']],changed=sum(r['legacy']!=r['strict'] for r in rows)))
    print('M28_PB_RECHECK',len(rows))
