"""Check all rows, recompute contrasts via slot differences and write a small publication manifest."""
from locked import *
from estimate import LABELS,CONTRASTS
from report import report
import ast,itertools,numpy as np,xml.etree.ElementTree as ET
from rdkit import Chem
def check_final():
    lock=sealed()
    verify_code()
    summary=read('SUMMARY.json')
    for fname,key in [('SLOTS.csv','slot_sha'),('PAIRED_CI.csv','paired_sha')]:
        fixed(R/fname,summary['checks'][key])
    check(summary['scoring']==read('SCORING.json') and summary['world']==read('WORLD_CHECK.json'),'summary provenance')
    check(read('V7_REPLAY.json')['n']==summary['v7_pb_n']==871,'v7 geometry')
    check(read('VERIFY.json')['reference_ligand_reads']==0 and read('VERIFY.json')['historical_weight_reads']==0,'blind access')
    verify=read('WORLD_CHECK.json')
    fixed(R/'GENERATION_LOCK.json',verify['generation_lock'])
    fixed(R/'GENERATION_LOCK.json',summary['scoring']['lock'])
    fixed(BASE/'plan.json',summary['scoring']['plan_sha'])
    fixed(BASE/'results.json',summary['scoring']['results_sha'])
    cfg=read('SEAL_CONFIG.json')
    check(cfg['training']==cfg['tuning']==cfg['selection']==0 and cfg['threshold']==read('DECISION_LOCK.json')['threshold'],'freeze')
    check(verify['max_abs_world_A']<1.e-4 and verify['slots']==4000,'geometry audit')
    check(summary['diagnostics']['training_union']==read('GEOMETRY.json')['training_union'],'novelty audit')
    for folder,h in ROOTS.items():fixed(folder/'ARTIFACTS.sha256',h)
    check(24<=summary['scoring']['worker']['capacity']['workers']<=56,'Vina worker count')
    check(summary['scoring']['versions']['vina']=='1.2.5' and summary['scoring']['versions']['meeko']=='0.7.1','Vina tools')
    check(lock['code']==read('VERIFY.json')['code'] and set(lock['workers'])=={'B','C'},'generation integrity')
    for k in 'BC':
        workers=lock['workers'][k]['workers']
        check(all(v['loads']==[MODEL.name] and v['uuid']==read('SEAL_DEVICES.json')[w[1]]['uuid'] for w,v in workers.items()),'worker check')
    data={a:[] for a in LABELS}
    with open(R/'SLOTS.csv') as f:
        for x in csv.DictReader(f):
            a=x['arm']
            s=int(x['slot'])
            check(s==len(data[a]) and s//10==int(x['id']) and SEEDS[s%10]==int(x['seed']),'row pairing')
            check(float(x['strict'])==int(float(x['success']) and float(x['added'])>0),'strict definition')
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
    out=[]
    contrasts={}
    for a,b in CONTRASTS:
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
    check(maxerr<1.e-9 and len(out)==len(CONTRASTS)*1000 and checked_ci==len(CONTRASTS)*3*len(cols),'contrast verification')
    report()
    cases=read('CASE_INDEX.json')['cases']
    for case in cases:
        p=R/case['file']
        fixed(p,case['sha256'])
        records=list(Chem.SDMolSupplier(str(p),removeHs=False))
        check(len(records)==8 and case['max_abs_A']<1e-4 and all(m is not None and m.GetProp('pocket')==case['pocket']
               and int(m.GetProp('slot'))==case['slot'] for m in records),'case file')
    svg=ET.parse(R/'CAUSAL_SM_CTRL.svg')
    circles=svg.findall('.//{http://www.w3.org/2000/svg}circle')
    check(len(circles)==72,'plot markers')
    check(read('DEV_GENERATION_LOCK.json')['released'],'development release')
    dev=read('TEST_DEV_SUMMARY.json')
    fixed(R/'TEST_DEV_SLOTS.jsonl',dev['slots'])
    dec=read('DECISION_LOCK.json')
    check(dev['models']['Ctrl']==[dec['sha256'],dec['threshold']],'dev weights')
    check(('Ctrl14k' in dev['models'])==(dec['winner']['step']!=14000),'14K dev control')
    check(all(item['n']==90 for item in dev['groups'].values()) and len(dev['groups'])==len(dev['models'])*5,'dev endpoints')
    archive=read('TEST_DEV_PARITY.json')
    for name,parts in [('U1','BC'),('M25','C')]:
        check(archive[name]['A']==dict(n=90,max_abs=0.),'development pose reproduction')
        for panel in parts:
            old=archive[name][panel]
            passed=sum(round(dev['groups'][name+'/'+panel+'_'+mode+'_D2']['success']*90) for mode in ['NN','A3'])
            check(old['status_mismatches']==0 and old['n']==180 and old['matched_world']==passed,'development world hash coverage')
    check(sum(archive[a][k]['matched_world'] for a,k in [('U1','B'),('U1','C'),('M25','C')])==450,'development archive count')
    receipt=dev['score']
    fixed(TMP/'dev_scores/plan.json',receipt['plan_sha'])
    check(receipt['versions']==summary['scoring']['versions'],'development scoring versions')
    check(all(v['n_Score']==v['n_Min']==(90 if k.endswith('/1A') else v['n_Dock'])==v['n_heavy']
              for k,v in dev['groups'].items()),'development scoring completeness')
    curves=list(map(json.loads,(R/'VAL_CURVES.jsonl').read_text().splitlines()))
    check([v['step'] for v in curves]==list(range(0,14001,2000)),'updates')
    if 'Ctrl14k' in dev['models']:
        check(dev['models']['Ctrl14k']==[curves[-1]['sha256'],curves[-1]['sm']['threshold']],'14k diagnostic identity')
    valid=[]
    for v in curves[1:]:
        ratios=[v['sm'][k]/curves[0]['sm'][k] for k in ['pose','trajectory','linker','editor','deco']]
        excess=max(ratios[0],ratios[1],sum(ratios[2:])/3)
        ok=excess<=1.05 and curves[0]['sm']['hits']-v['sm']['hits']<=1
        check(ok==v['sm_ok'] and abs(sum(ratios[:2])/2-v['score'])<1e-10,'selection gate')
        if ok:valid.append(v)
    check(min(valid or curves[1:],key=lambda v:(v['excess'],v['score'],-v['sm']['hits'],v['ratios']['heads'],-v['step']))==dec['winner'],'selection ranking')
    gate=read('GATE0_CTRL.json')
    check(gate['passed'] and read('VERIFY.json')['max_head']<1e-5 and read('VERIFY.json')['max_force']<1e-4,'gates')
    check(not any(any(x.values()) for x in read('SPLIT_AUDIT.json')['overlap'].values()),'overlap')
    for p in (R/'code').rglob('*.py'):ast.parse(p.read_text())
    write('FINAL_CHECKS.json',dict(passed=True,new_slots=4000,arm_rows=sum(map(len,data.values())),deltas=len(out),paired_CI=len(ci),
          independently_resampled=checked_ci,maximum_CI_error=maxerr,valid_dock_tasks=summary['scoring']['unique_by_source']['new'],
          cases=3,world_records=verify['verified_world_files'],svg_points=len(circles),slots_sha=sha(R/'SLOTS.csv'),
          dev_groups=len(dev['groups']),selected_step=dec['winner']['step'],model_sha=MODEL_SHA,split=True,gate0=True,
          delta_sha=sha(R/'SLOT_DELTAS.csv'),registry_sha=sha(R/'GENERATION_LOCK.json')))
    paths=[p for d in ('code','cases') for p in (R/d).rglob('*') if p.is_file()]
    paths.extend(p for p in R.iterdir() if p.is_file() and p.name not in ('STATE.json','ARTIFACTS.sha256'))
    check(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(R) and
              p.stat().st_size<10_000_000 and p.name!='STOP.json' and p.suffix not in ('.pt','.pyc') for p in paths),'invalid publication files')
    write('ARTIFACTS.sha256',''.join(f'{sha(p)}  {p.relative_to(R)}\n' for p in sorted(paths)))
    status('VERIFIED',files=len(paths),bytes=sum(p.stat().st_size for p in paths),ci_error=maxerr)
if __name__=='__main__':check_final()
