"""Sample-level summaries. Counts of stereoinversions pool evaluable C-alpha centers."""
from safety import *
from statistics import median,fmean
from collections import Counter

def agg(v):
    check(v,'empty panel')
    def col(k):return [x[k] for x in v if x[k] is not None]
    def avg(k):return fmean(col(k)) if col(k) else None
    def mid(k):return median(col(k)) if col(k) else None
    centers=sum(col('centers'))
    flips=sum(col('flips'))
    rings=col('ring_cuts_max_err_A')
    return dict(n=len(v),rmsd_med=mid('rmsd_A'),rmsd_mean=avg('rmsd_A'),below2=sum(x<2 for x in col('rmsd_A')),
        soft_n=sum(col('soft75')),soft_rate=avg('soft75'),E85=avg('E85'),E85_med=mid('E85'),
        min_protein_A=avg('min_protein_A'),CN_MAE=avg('CN_MAE_A'),CN_abs_1p33=avg('CN_abs_1p33_A'),
        omega_plane_deg=avg('omega_plane_deg'),centers=centers,flips=flips,flip_rate=flips/centers,
        seam_err=avg('seam_max_err_A'),closure_n=len(rings),closure_gap=avg('closure_mean_A'),
        closure_err=avg('closure_max_err_A'),closure_med=mid('closure_max_err_A'),
        closure_ok=sum(y<.2 for y in col('closure_max_err_A')),ring_ok=sum(y<.2 for y in rings),
        ring_max_err=max(rings) if rings else None,ring_mean_max_err=avg('ring_cuts_max_err_A'),
        max_cut_mean=avg('all_cuts_max_err_A'))
def paired(a,b):
    # Order of arguments is reference, comparison. Deltas are comparison minus reference.
    d={}
    for key in ['rmsd_A','soft75','E85','min_protein_A','CN_MAE_A','omega_plane_deg','flip_rate',
                 'closure_max_err_A','ring_cuts_max_err_A']:
        check(len(a)==len(b) and all(x['id']==y['id'] and x['seed']==y['seed'] for x,y in zip(a,b)),'pairing')
        z=[y[key]-x[key] for x,y in zip(a,b) if x[key] is not None and y[key] is not None]
        if z:d[key]=dict(n=len(z),lower=sum(t<0 for t in z),higher=sum(t>0 for t in z),
                         mean_delta=fmean(z),median_delta=median(z))
    return d
def summarize(cfg,data,zero,over):
    z=zero['rows']
    def panel(v):return {s+'_'+m:agg([r for r in v if r['strategy']==s and r['model']==m])
                          for s in 'AB' for m in ['SigmaDock','U1']}
    def by(ids,g):
        return [r for r in z if r['id'] in ids and r['grid']==g]
    main=by(cfg['ids'],'cubic17')
    cohorts={'combined':main}
    for src in ('pepbench','LNR','CPSea'):cohorts[src]=[r for r in main if r['source']==src]
    cohorts['NCAA']=by([r['id'] for r in data['rows'] if r['ncaa_label']],'cubic17')
    cohorts['noncyclic']=by([r['id'] for r in data['rows'] if not r['closed']],'cubic17')
    cohorts['macrocycle']=by([r['id'] for r in data['rows'] if r['closed']],'cubic17')
    zero['cubic17']={src:panel(v) for src,v in cohorts.items()}
    zero['paired_U1_minus_SigmaDock']={s:paired(*[[r for r in main if r['strategy']==s and r['model']==m]
                                      for m in ('SigmaDock','U1')]) for s in 'AB'}
    zero['grid6']={g:panel(by(cfg['grid6'],g)) for g in cfg['grids']}
    zero['grid6_delta_40_minus_17']={s+'_'+m:paired(*[[r for r in by(cfg['grid6'],g) if r['strategy']==s and r['model']==m]
                                 for g in ('cubic17','linear40')]) for s in 'AB' for m in ['SigmaDock','U1']}
    over['summary']={}
    for key,condition in [('all',lambda r:True),('linear',lambda r:r['source']=='pepbench'),
                          ('NCAA',lambda r:r['source']=='LNR'),('CPSea',lambda r:r['source']=='CPSea')]:
        a,b=[[p[t] for p in over['paired'] if condition(p[t])] for t in ['before','after']]
        over['summary'][key]=dict(before=agg(a),after=agg(b),delta=paired(a,b))
    hist=over['training']
    check(len(hist)==600 and [r[0] for r in hist]==list(range(1,601)),'step count')
    counts=Counter(i for r in hist for i in r[1:3])
    check(set(counts.values())=={150} and len(counts)==8,'sampling')
    over['n_seen']={id:counts[i] for i,id in enumerate(cfg['train'])}
    over['first50_mean_loss']=fmean(r[3] for r in hist[:50])
    over['last50_mean_loss']=fmean(r[3] for r in hist[-50:])
    over['clip_fraction']=fmean(r[-1]>1. for r in hist)
    over['nonzero_bondi_steps']=sum(r[-2]>0 for r in hist)
    for p in over['paired']:
        check(p['before']==next(r for r in main if r['id']==p['id'] and r['strategy']=='B' and r['model']=='U1'),'step0 consistency')
