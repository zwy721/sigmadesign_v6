"""Paired estimands on frozen rows. Cases always follow the audit order."""
from p3core import *
from collections import defaultdict
from rdkit import Chem
from samples import sample
from sigmadesign6.physical import conformer
import statistics
def arrays(rows):
    keys=['rmsd','hit2','hit4','soft','E85','pairs75']
    if 'aa' in rows[0]:
        keys+=['fold','CN','omega','drift','flips','centers','cut','centroid','centered','rotation2']
        if all(r['ring'] is not None for r in rows):keys+=['closure','ring','ring_pass']
    return {k:np.asarray([r[k] for r in rows],float) for k in keys}

def measure(a):
    # Last axis = slots. A draw is an array of complete 3-seed clusters.
    avg=lambda v:np.mean(v,axis=-1)
    med=lambda v:np.median(v,axis=-1)
    maxval=lambda v:np.max(v,axis=-1)
    d=dict(median=med(a['rmsd']),mean=avg(a['rmsd']))
    for k in ('hit2','hit4','soft','E85','pairs75'):d[k]=avg(a[k])
    if 'fold' in a:
        for k in ('fold','CN','omega','drift','cut'):d[k]=avg(a[k])
        d.update(fold_median=med(a['fold']),cut_median=med(a['cut']),cut_worst=maxval(a['cut']))
        d.update(centroid=avg(a['centroid']),centroid_median=med(a['centroid']),centered=avg(a['centered']),
                 centered_median=med(a['centered']),orientation_rms=np.sqrt(avg(a['rotation2'])))
        # Exact decomposition of the per-pose squared error, then equal weights across slots.
        total=avg(a['rmsd']**2)
        d.update(translation_fraction=avg(a['centroid']**2)/total,rotation_fraction=avg(a['rotation2'])/total,
                 folding_fraction=avg(a['fold']**2)/total)
        n=a['centers'].sum(axis=-1)
        d['flip']=np.divide(a['flips'].sum(axis=-1),n,out=np.full_like(n,np.nan,dtype=float),where=n!=0)
        if 'ring' in a:
            for k in ('closure','ring','ring_pass'):d[k]=avg(a[k])
            d.update(closure_worst=maxval(a['closure']),ring_worst=maxval(a['ring']))
    return d

def export(key,root,entries,decision):
    entry=entries[key]['entry']
    fixed(Path(entry[2]),entries[key]['sha256'])
    _,_,m,_,_=sample(entry)
    out=R/'cases'/(key+'.sdf')
    coords=[]
    with Chem.SDWriter(str(out)) as writer:
        writer.SetForceV3000(True)
        for arm in ARMS:
            s=decision['arms'][arm]['selected']['step']
            rec=read(root/f'{arm}_{key}_{PEP_SEEDS[0]}.json')
            coords.append(np.asarray(rec['world']))
            mol=conformer(m,coords[-1])
            mol.SetProp('_Name',key+' '+arm+' step '+str(s))
            mol.SetProp('reference_smiles',Chem.MolToSmiles(m,True))
            mol.SetProp('reference_chiraltags_0based',json.dumps({a.GetIdx():str(a.GetChiralTag()) for a in m.GetAtoms() if a.GetChiralTag()}))
            mol.SetProp('CA_flips',str(rec['row']['flips']))
            for k,v in dict(model=arm,step=s,seed=PEP_SEEDS[0],RMSD_A=rec['row']['rmsd'],
                            frame='source PDB world, unaligned').items():mol.SetProp(k,str(v))
            writer.write(mol)
    # RDKit writes an extra space at the end of property headings.
    out.write_text('\n'.join(line.rstrip() for line in out.read_text().splitlines())+'\n')
    written=list(Chem.SDMolSupplier(str(out),sanitize=False,removeHs=False))
    check(len(written)==3 and all(x is not None and x.GetNumAtoms()==m.GetNumAtoms() for x in written),'SDF load')
    def signature(mol):
        return ([(a.GetAtomicNum(),a.GetFormalCharge()) for a in mol.GetAtoms()],
                sorted(tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in mol.GetBonds()))
    check(all(signature(mol)==signature(m) for mol in written),'saved SDF topology')
    err=max(float(np.linalg.norm(y.GetConformer().GetPositions()-x,axis=1).max()) for x,y in zip(coords,written,strict=True))
    check(err<1.e-4,'SDF write error')
    return dict(path=str(out.relative_to(R)),sha256=sha(out),max_A=err)

import io,csv
from replay5 import CONTROLS
from collections import OrderedDict
from geometry import metrics
ORDER=['pep_val_heldout','LNR_test','LNR_4_6','LNR_7_9','LNR_10_12','LNR_NCAA','CPSea_short','CPSea_zeroshot']
MODELS5=CONTROLS[::-1]+ARMS

def bootstrap(tag,subset,pairs,rows,ci,seeds):
    n=len(subset)
    ns=len(seeds)
    clusters=np.random.default_rng(642011).integers(n,size=(2000,n))
    take=(clusters[:,:,None]*ns+np.arange(ns)).reshape(2000,-1)
    draws={};point={}
    for arm in dict.fromkeys(itertools.chain.from_iterable(pairs)):
        v=[rows[arm,k,seed] for k in subset for seed in seeds]
        a=arrays(v)
        estimates=measure(a)
        stats={k:float(s) for k,s in estimates.items()}
        stats.update(n=n,slots=n*ns,flips=int(a['flips'].sum()),centers=int(a['centers'].sum()),
                     hits=int(a['hit2'].sum()),ideal_rigid_hits=int((a['fold']<2.).sum()))
        if 'ring' in a:stats.update(ring_passes=int(a['ring_pass'].sum()))
        point[arm]=stats
        draws[arm]=measure({k:x[take] for k,x in a.items()})
    for u,v in pairs:
        for name in draws[u]:
            if name in ('cut_worst','closure_worst','ring_worst'):continue
            diff=draws[u][name]-draws[v][name]
            finite_draws=diff[np.isfinite(diff)]
            check(len(finite_draws)>0,'undefined paired estimate '+tag+' '+name)
            lo,hi=np.percentile(finite_draws,[2.5,97.5])
            ci.append(dict(panel=tag,model=u,reference=v,metric=name,clusters=n,slots=n*ns,seed=642011,
                           n_boot=len(finite_draws),delta=point[u][name]-point[v][name],low=float(lo),high=float(hi)))
    return point

def journal():
    out={}
    events=read('RECOVERY.json')
    for row in events['process']:
        log=(R/'logs'/(row['arm']+'.log')).read_text()
        if row['exit']==-2 and row['phase']=='train' and 'OSError: AF_UNIX path too long' in log:
            row.update(reason='DataLoader AF_UNIX path too long before first optimizer step',
                       action='worker fd listener uses arm-relative socket under .work; 180 s loader timeout; resume step 0',
                       interrupted_by_operator=True,original_log_sha=sha(R/'logs'/(row['arm']+'.log')))
    meta=read(W/'graphs.json')
    for row in events['memory']:
        if row['stage']=='gate' and row.get('oom'):
            row['graphs']=[dict(id=k,N_prot=meta[k]['p'],N_lig=meta[k]['n'],edges=meta[k]['edges']) for k in row['ids']]
            hits=[r for r in read(work(row['arm'])/'gate.json')['tests'] if not r.get('oom') and
                  r['label']==row['label'] and r['attempt']==row['attempt']]
            if hits:row['retry_success_micro']=hits[-1]['micro']
    write('RECOVERY.json',events)
    for arm in ARMS:
        d=work(arm)
        done=read(d/'done.json')
        t=read(d/'timing.json')
        device={phase:read(d/f'device_{phase}.json') for phase in ('gate','train','replay')}
        t.update(training_ms=1000*t['update_seconds']/16000,load_ms=1000*t['loader_wait_seconds']/16000,
                 fitting_min=(t['end']-t['start'])/60,replay_min=(done['end']-done['start'])/60,
                 counts=done['counts'],device=device)
        out[arm]=t
    split=read('SPLIT_AUDIT.json')
    timer=dict(arms=out,cpu_s=split['elapsed_seconds'],total_min=(read(W/'complete.json')['time']-split['start'])/60,
               training_wall_min=(max(r['end'] for r in out.values())-min(r['start'] for r in out.values()))/60)
    write('TIMING.json',timer)
    return timer

def collect():
    dec=read(LOCK);a=read('SPLIT_AUDIT.json')
    finished=read(W/'complete.json')
    fixed(R/'CONFIG.json',dec['config']);fixed(LOCK,finished['decision'])
    fixed(MONITOR,dec['curves'])
    safe.PHASE='blind';safe.test_boundary()
    records=read(W/'blind/records.json')
    fixed(W/'blind/records.json',a['blind_digest'])
    yref={}
    for k,h in read(W/'blind/meta.json').items():
        p=W/'blind'/(k+'.pt');fixed(p,h)
        x=torch.load(p,map_location='cpu',weights_only=False)
        yref[k]=x
    rows={}
    for arm in ARMS:
        p=work(arm)/'done.json'
        fixed(p,finished['arms'][arm])
        d=read(p)
        fixed(LOCK,d['decision'])
        for name,h in d['files'].items():
            q=W/'replay'/name
            fixed(q,h);data=read(q);r=data['row']
            key=r['arm'],r['id'],r['seed']
            check(key not in rows,'duplicate result')
            x=yref[r['id']]
            y=np.asarray(data['world'])
            err=metrics(y,x.xyz,x.ix)
            check(abs(err['rmsd_A']-r['rmsd'])<1e-6 and abs(kabsch(y,x.xyz)-r['fold'])<1e-6 and
                  abs(np.linalg.norm(y.mean(0)-x.xyz.mean(0))-r['centroid'])<1e-6 and err['flips']==r['flips'] and
                  abs(err['all_cuts_max_err_A']-r['cut'])<1e-6 and
                  abs(r['rmsd']**2-r['centroid']**2-r['rotation2']-r['fold']**2)<1e-5,'world QA')
            if r['ring'] is not None:check(abs(err['ring_cuts_max_err_A']-r['ring'])<1e-6,'ring QA')
            rows[key]=r
    winner=dec['winner']
    panels=a['panels']
    check(len(rows)==len(records)*18+48 and len(records)==a['unique_blind'],'all rows')
    stats={};ci=[]
    pairs=[(ARMS[1],ARMS[0]),(ARMS[2],ARMS[1]),(ARMS[2],ARMS[0])]+[(winner,c) for c in CONTROLS]
    for tag in ORDER:stats[tag]=bootstrap(tag,panels[tag],pairs,rows,ci,PEP_SEEDS)
    for tag in ('LNR_test','LNR_4_6','LNR_7_9','LNR_10_12'):
        label=tag+'_steps'
        stats[label]=bootstrap(label,panels[tag],[(winner+'_32',winner)],rows,ci,PEP_SEEDS[:1])
    (R/'cases').mkdir(exist_ok=True)
    cases=[export(k,W/'replay',records,dec) for k in a['cases']]
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(ci[0]),lineterminator='\n')
    w.writeheader();w.writerows(ci);write('PAIRED_CI.csv',buf.getvalue())
    cols='arm id seed aa rmsd centroid centered rotation2 fold hit2 hit4 pairs75 soft E85 CN omega drift cut flips centers ring ring_pass closure'.split()
    doc=dict(decision=sha(LOCK),winner=winner,slots=len(rows),unique_complexes=len(records),cases=cases,
             summary=stats,columns=cols,rows=[[r[k] for k in cols] for _,r in sorted(rows.items())],
             notes='One row per unique trajectory. Panel membership in SPLIT_AUDIT.json. rotation2 is the squared loss removed by optimal proper rotation after centering.')
    write('EVAL_P5.json',json.dumps(doc,separators=(',',':'),allow_nan=False)+'\n')
    return stats,ci,dec,a,journal()
