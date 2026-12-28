"""Second, independent raw PB pass with explicit handling of unavailable checks."""
from post import *
import multiprocessing as mp
from report29 import *
def job(q):
    import scoring as sc
    import pandas as pd
    folder=TMP/'energy'/q
    p=folder/'raw.sdf'
    pb=read(folder/'pb.json')
    h=index[q]
    fixed(p,pb['sdf'])
    rec=TMP/'receptors'/h/'protein.pdb'
    fixed(rec,pb['receptor'])
    df=sc.PB.bust(p,None,rec,full_report=True)
    tests=list(pb['tests'])
    check(len(df)==1 and list(df.columns[:22])==tests==sc.checks,'PB binary columns')
    v={k:None if pd.isna(df.iloc[0][k]) else int(bool(df.iloc[0][k])) for k in tests}
    check(all(x==pb['tests'][k] for k,x in v.items() if x is not None),'nonmissing discrepancy '+q)
    row=dict(key=q,source=pb['source'],receptor=pb['receptor'],tests=v,missing=[k for k,x in v.items() if x is None],
             legacy=int(pb['passed']),strict=int(all(v.values())))
    write(TMP/'pb_audit'/f'{q}.json',row)
    print(q[:8],row['missing'],flush=True)
    return row

def run():
    global index
    locked()
    for f,h in read('BLIND_CODE_LOCK.json').items():fixed(Path(f),h)
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'unexpected device')
    import scoring29 as gen
    import scoring as sc
    gen.inputs={(r['panel'],r['slot']):r['pocket'] for panel in sc.load_panels() for r in panel}
    index={sc.energy_path(h,f).name:h for h,f in gen.rows()}
    check(len(index)==300,'coverage')
    first=read(TMP/'gen/D1/16/0/summary.json')['row']['files']['full']['sha256']
    order=sorted(index,key=lambda k:read(TMP/'energy'/k/'pb.json')['source']!=first)
    (TMP/'pb_audit').mkdir(exist_ok=True)
    with futures.ProcessPoolExecutor(16,mp_context=mp.get_context('fork')) as pool:
        rows=list(pool.map(job,order))
    changes=[r for r in rows if r['legacy']!=r['strict']]
    pin('PB_MISSING_AUDIT.json',dict(total=len(rows),decision=sha(R/'DECISION_LOCK.json'),code=sha(R/'code/pb_audit29.py'),
        results=digest(rows),missing=[r for r in rows if r['missing']],changed=len(changes),
        policy='For strict dock22 all 22 tests must be observed and true. Report the m28 bool cast in parallel.'))
    print('AUDITED',len(rows),len(changes),flush=True)
if __name__=='__main__':run()
