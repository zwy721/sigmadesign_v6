from decision31 import *
from collections import Counter
DEV=TMP/'dev'
FIRST=['D1_B2b','D2_B2b']
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def panels():
    locked()
    manifest(M28,'task1b/ASSETS.json')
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
