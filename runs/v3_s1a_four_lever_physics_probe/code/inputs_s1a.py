"""Fail-closed S1A preflight. Baseline outcome fields are used only to define the prescribed fixed cohorts here."""
from safety import *
S0=V6/'runs/v3_s0_dynamic_editor_diag'
fixed(S0/'code/inputs_s0.py','1f0cacfb14a1a1e7790ea55892efe1d90629b9ca95d90277b9edc83eeebffb65')
from inputs_s0 import PINS as S0_PINS,canaries,payloads,data,DS,CS
from collections import Counter,defaultdict
F=S0/'FRAGMENT_ATTRIBUTION_S0.csv'
P=S0/'OPEN_PORTS_S0.csv'
PS=S0/'OPEN_PORT_SLOTS_S0.csv'
DEL=S0/'SLOTS_DELETE_S0.csv'
REG=R/'PREREGISTERED_GATES.json'
PINS={**S0_PINS,
    R/'AMENDMENT.json':'4c71817b320a993f602631d9dba32a34cff16228c48802ecc3a86ddd054c8445',
    REG:'f02cd648f1285a16678eb509572690a8a0c8c8e32de75eea0ad44d77d42aa702',
    M29/'code/develop.py':'f1d3473155e29d9062b271e3139403eace8f5d0531d9f18345c0015754640f07',
    F:'3ac469a2d58d21f3778d3c6d36d142dce1c3620aab0f6bc7cb24471daf0c3ad1',
    P:'fdf6101500c53ac4c27b34e0cd58dd83790ab2b3cadd7701e0d5846db004c68e',
    PS:'c30f75287d0ec757e1a30618c02f8d74d9658a2e8a8d48eb0d2a8308b08db373',
    DEL:'853a4a2184caef7a4bfaf2385744ea5d4931d9d45c73733925ed67d254baded8'}
def records(p):
    with p.open(newline='') as f:yield from csv.DictReader(f)
def cohorts(g,rs):
    conflict={}
    for r in rs:
        if len(r.bag)<3:continue
        if r.a['success']=='0':conflict[r.key]=1
        elif int(r.a['clash_pairs'])>=4:conflict[r.key]=2
    a=Counter((k.split('_')[0],v) for k,v in conflict.items())
    b={r.slot for r in rs if r.panel=='C2' and r.a['joint']=='1'}
    c2={int(x['slot']):x for x in records(PS) if x['panel']=='C2' and x['joint']=='1'}
    cd={i for i,x in c2.items() if x['has_true_subpocket']=='1' and (int(x['heavy'])<=24 or float(x['Score'])> -6.5)}
    small={int(x['slot']) for x in records(F) if x['panel']=='C2' and int(x['n_heavy'])<=8}
    depths=defaultdict(list)
    for x in records(P):
        if x['panel']=='C2' and x['label']=='True-Subpocket':
            depths[int(x['slot'])].append(float(x['d_clear_eff']))
    failed={str(i):max(depths[i],default=None) for i in sorted(cd) if max(depths[i],default=0)<5.0}
    g['cohorts']=dict(A=len(conflict),A_by_tier={f'{p}_T{t}':n for (p,t),n in sorted(a.items())},
         A_secondary=sum(a[p,t] for p in ('D1','D2') for t in (1,2)),B=len(b),CD=len(cd),CD_small=len(cd&small),
         CD_k_le9=sum(int(c2[i]['k'])<=9 for i in cd),CD_clear_ge5=len(cd)-len(failed),
         failed_max_true_clear_A=failed)
    print(g['cohorts'],flush=True)
    check(a=={('C2',1):7,('C2',2):6,('D1',1):11,('D2',1):54,('D2',2):11},'A')
    check(set(c2)==b and len(b)==73,'B')
    check(len(cd)==53 and cd<=small and g['cohorts']['CD_k_le9']==53,'CD size / heavy / k')
    check(not failed,'CD: need True-Subpocket with d_clear_eff >= 5.0 for all 53 C2 slots')
    return dict(A=conflict,B=sorted(b),CD=sorted(cd))
def preflight(g):
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    g['canaries']=canaries()
    g['pins']={}
    for p,h in PINS.items():
        fixed(p,h)
        if p in (DS,CS,F,P,PS,DEL):
            check([s.split()[0] for s in (p.parent/'ARTIFACTS.sha256').read_text().splitlines() if s.split()[-1]==p.name]==[h],'manifest '+p.name)
        g['pins'][str(p.relative_to(V6)) if p.is_relative_to(V6) else p.name]=h
    rs=data()
    boxes=read(B/'BOXES.json')
    check(len(boxes)==60 and set(boxes)=={r.pocket for r in rs},'60 dev pockets')
    g['payloads']=payloads(set(boxes))
    for h,v in boxes.items():
        for name,key in [('protein.pdb','protein'),('receptor.pdbqt','pdbqt')]:
            fixed(M29/'.work/receptors'/h/name,v[key])
    g['receptors_verified']=2*len(boxes)
    pools=cohorts(g,rs)
    write(TMP/'pools.json',pools)
    g['cohort_sha256']=sha(TMP/'pools.json')
    g['input_pass']=True
if __name__=='__main__':
    g=dict(amendment=read("AMENDMENT.json"),passed=False,input_pass=False,training_steps=0,parameter_changes=0,model_selection=0,gpu_started=False)
    try:preflight(g)
    except Exception as exc:
        g.update(status='STOP',error=str(exc))
        write('GATE0.json',g)
        raise
    g['status']='PENDING_SMOKE'
    write('GATE0.json',g)
    status('INPUT_PASS')
