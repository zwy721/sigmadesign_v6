from audit30 import *
from collections import Counter
B=M28/'task1b'
DEV=TMP/'dev'
FIRST=['D1_B2a','D2_B2a','D2_B2a_earlylock']
EXTRA='D2_B1_earlylock'
def locked():
    d=read('DECISION_LOCK.json')
    check(d['eligible'] and d['step'] in range(500,4001,500) and d['file']==f"ema_{d['step']}.pt",'not selected')
    for p,h in [(TMP/d['file'],d['sha256']),(R/'VALIDATION.json',d['curve_sha256']),(R/'CONFIG.json',d['config']),
        (R/'TRAIN_LOCK.json',d['training']),(R/'FROZEN_SHA256.json',d['nonlinker_manifest_sha256'])]:fixed(p,h)
    v=read('VALIDATION.json')
    check([r['step'] for r in v]==list(range(0,4001,500)),'validation')
    pool=[r for r in v[1:] if r['vl1_linker_loss']<=1.02*v[0]['vl1_linker_loss']]
    best=min(r['vl2_linker_loss'] for r in pool)
    w=min((r for r in pool if r['vl2_linker_loss']-best<.001),key=lambda r:(-r['vl2_edge_f1'],r['step']))
    check(w['step']==d['step'] and d['sha256']==w['sha256'],'selection')
    verify()
    return d
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def programs(extra):
    if not extra:return FIRST
    doc=read('EARLY_TRIGGER.json')
    check(doc['triggered'] and doc['delta']>=3 and doc['lock']==sha(R/'DECISION_LOCK.json'),'untriggered')
    return [EXTRA]
def panels():
    locked()
    fixed(B/'ASSETS.json',PINS[B/'ASSETS.json'])
    q=read(B/'ASSETS.json')
    for p,h in zip(['DEV90_STANDARD.json','DEV_K7_10_PANEL.json'],q['panels'],strict=True):fixed(B/p,h)
    b1=M29/'SLOTS_B1.csv'
    base=B/'SLOTS.csv'
    for root,file in [(M28,base),(M29,b1),(M29,M29/'PB_BASELINE_AUDIT.json'),(M28,B/'BOXES.json'),(M28,B/'SCORING_PROTOCOL.json')]:
        hashes={line.split()[1]:line.split()[0] for line in (root/'ARTIFACTS.sha256').read_text().splitlines()}
        fixed(file,hashes[str(file.relative_to(root))])
    prev={(r['panel'],int(r['slot'])):r for r in table(b1) if r['arm']==r['panel']+'_B1'}
    old={(r['panel'],int(r['slot'])):r for r in table(base) if r['arm']=='0'}
    check(len(old)==len(prev)==180,'baseline coverage')
    data=dict(D1=read(B/'DEV90_STANDARD.json'),D2=read(B/'DEV_K7_10_PANEL.json')['slots'])
    for name,rs in data.items():
        check(len(rs)==90 and len({r['slot'] for r in rs})==90 and len(set(r['pocket'] for r in rs))==30,'panel')
        check(Counter((r['pocket'],r['seed']) for r in rs)==Counter((h,k) for h in {r['pocket'] for r in rs} for k in DEV_SEEDS),'pairs')
        for r in rs:
            key=(name,r['slot'])
            for ref in (prev[key],old[key]):
                check(r['panel']==name and (ref['pocket'],int(ref['seed']),int(ref['k']))==(r['pocket'],r['seed'],len(r['bag'])),'match')
                check(ref['initial']==old[key]['initial']==r.get('prior_sha',ref['initial']),'prior')
            r['prior_sha']=old[key]['initial']
    return data
def folder(name,r):return DEV/name/str(r['slot'])
