"""Check all rows, recompute contrasts via slot differences and write a small publication manifest."""
from locked import *
from estimate import LABELS
from report import report
import ast,itertools,numpy as np,xml.etree.ElementTree as ET
from rdkit import Chem
def check_final():
    lock=sealed()
    verify_code()
    summary=read('SUMMARY.json')
    verify=read('WORLD_CHECK.json')
    fixed(R/'GENERATION_LOCK.json',verify['generation_lock'])
    fixed(R/'GENERATION_LOCK.json',summary['scoring']['lock'])
    fixed(BASE/'plan.json',summary['scoring']['plan_sha'])
    fixed(BASE/'results.json',summary['scoring']['results_sha'])
    cfg=read('CONFIG.json')
    check(cfg['training']==cfg['tuning']==cfg['selection']==0 and cfg['threshold']==.79,'freeze')
    check(verify['max_abs_world_A']<1.e-4 and verify['slots']==4000,'geometry audit')
    check(summary['diagnostics']['training_union']==read('GEOMETRY.json')['training_union'],'novelty audit')
    for folder,h in ROOTS.items():fixed(folder/'ARTIFACTS.sha256',h)
    check(summary['scoring']['worker']['capacity']['workers']==24,'Vina worker count')
    check(summary['scoring']['versions']['vina']=='1.2.5' and summary['scoring']['versions']['meeko']=='0.7.1','Vina tools')
    check(lock['code']==read('VERIFY.json')['code'] and set(lock['workers'])=={'B','C'},'generation integrity')
    for k in 'BC':
        workers=lock['workers'][k]['workers']
        check(all(v['loads']==[MODEL.name] and v['uuid']==read('DEVICES.json')[w[1]]['uuid'] for w,v in workers.items()),'worker check')
    data={a:[] for a in LABELS}
    with open(R/'SLOTS.csv') as f:
        for x in csv.DictReader(f):
            a=x['arm']
            s=int(x['slot'])
            check(s==len(data[a]) and s//10==int(x['id']) and SEEDS[s%10]==int(x['seed']),'row pairing')
            check(float(x['success'])>=float(x['strict']),'strict inclusion')
            if a in ARMS:
                check(all(bool(x[k])==(bool(int(x['success'])) and s//10!=24) for k in ENERGY),'score coverage')
                check(int(x['before_pass'])<=int(x['success']),'rollback')
            data[a].append(x)
    check(all(len(v)==1000 for v in data.values()),'denominators')
    for r in lock['slots']:
        x=data[r['arm']][r['slot']]
        check(int(x['success'])==r['D2']['success'] and int(x['strict'])==r['D2']['strict'],'decision')
        if r['D2']['success']:check(r['D2']['world_sha256']==x['world_sha256'],'slot identity')
    with open(R/'PAIRED_CI.csv') as f:
        ci={(x['panel'],x['comparison'],x['reference'],x['scope'],x['metric']):x for x in csv.DictReader(f)}
    cols=['success','strict','clash75',*ENERGY,'heavy','LE']
    report()
    out=[]
    contrasts={}
    for b,a in itertools.combinations(LABELS,2):
        if a not in ARMS:continue
        block=[]
        for j,(l,r) in enumerate(zip(data[a],data[b])):
            both=int(bool(float(l['success']) and float(r['success'])))
            d=dict(comparison=a,reference=b,slot=j,id=j//10,seed=SEEDS[j%10],common_pass=both)
            for k in cols:
                value=None
                if (k in cols[:2] or both) and l[k] and r[k]:
                    raw=float(l[k])-float(r[k])
                    value=int(raw) if k in cols[:3] else round(raw,12)
                d['delta_'+k]=value
            block.append(d)
        out.extend(block)
        contrasts[a,b]=block
    csvout('SLOT_DELTAS.csv',out)
    maxerr=0.
    checked_ci=0
    for group,ids in cfg['panels'].items():
        n=len(ids)
        draws=np.random.default_rng(642011).integers(0,n,size=(2000,n))
        for (a,b),block in contrasts.items():
            for k in cols:
                scope='endpoints' if k in cols[:2] else 'common_pass'
                r=ci[group,a,b,scope,k]
                xs=[[v['delta_'+k] for v in block[i*10:i*10+10] if v['delta_'+k] is not None] for i in ids]
                counts=np.array([len(v) for v in xs])
                sums=np.array([sum(v) for v in xs])
                check(counts.sum()==int(r['n_cmp'])==int(r['n_ref']),'paired count')
                den=counts[draws].sum(1)
                ok=den>0
                check(ok.sum()==int(r['valid_draws']),'CI draws')
                boot=sums[draws].sum(1)[ok]/den[ok]
                vals=[sums.sum()/counts.sum(),*np.quantile(boot,[.025,.975])]
                maxerr=max(maxerr,max(abs(x-float(r[y])) for x,y in zip(vals,('delta','delta_lo','delta_hi'))))
                checked_ci+=1
    check(maxerr<1.e-9 and len(out)==38000 and len(ci)==4008,'contrast verification')
    cases=read('CASE_INDEX.json')['cases']
    for case in cases:
        p=R/case['file']
        fixed(p,case['sha256'])
        records=list(Chem.SDMolSupplier(str(p),removeHs=False))
        check(len(records)==8 and case['max_abs_A']<1e-4 and all(m is not None and m.GetProp('pocket')==case['pocket']
               and int(m.GetProp('slot'))==case['slot'] for m in records),'case file')
    svg=ET.parse(R/'PROGRESSION_M25.svg')
    check(len(svg.findall('.//{http://www.w3.org/2000/svg}circle'))==216,'SVG series')
    for p in (R/'code').glob('*.py'):ast.parse(p.read_text())
    write('FINAL_CHECKS.json',dict(arm_rows=sum(map(len,data.values())),deltas=len(out),paired_CI=len(ci),
          independently_resampled=checked_ci,maximum_CI_error=maxerr,valid_dock_tasks=summary['scoring']['unique_by_source']['new'],
          cases=3,world_records=verify['verified_world_files'],svg_points=216,slots_sha=sha(R/'SLOTS.csv'),
          delta_sha=sha(R/'SLOT_DELTAS.csv'),registry_sha=sha(R/'GENERATION_LOCK.json')))
    paths=[R/'.gitignore',R/'.gitattributes',R/'README.md',R/'REPORT_M25_OFFICIAL100_ZH.md',R/'PROGRESSION_M25.svg',
        *R.glob('*.json'),*R.glob('*.csv'),*(R/'cases').glob('*.sdf'),*(R/'code').glob('*.py'),
        *(R/'code').glob('*.sh'),*(R/'code').glob('*.md')]
    check(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(R) and
              p.stat().st_size<10_000_000 and p.name!='STOP.json' for p in paths),'invalid publication files')
    write('ARTIFACTS.sha256',''.join(f'{sha(p)}  {p.relative_to(R)}\n' for p in sorted(paths)))
    status('VERIFIED',files=len(paths),bytes=sum(p.stat().st_size for p in paths),ci_error=maxerr)
if __name__=='__main__':check_final()
