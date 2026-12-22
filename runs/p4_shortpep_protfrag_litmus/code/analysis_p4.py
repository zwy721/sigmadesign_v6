"""Paired estimands on frozen rows. Cases always follow the audit order."""
from p3core import *
from collections import defaultdict
from rdkit import Chem
from samples import sample
from sigmadesign6.physical import conformer
import statistics
from narrative import render
from plot_p4 import draw
from timing import timing
from replay_p4 import ARMS,PANELS,measure_world
from joint_p4 import rate
A4='P4_EMA'
A3='P3_EMA'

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

def paired(tag,groups,ci,seed=642011,draws=2000):
    order=[(r['id'],r['seed']) for r in groups['U1']]
    count=len(order)//3
    check(count>0 and len(order)==3*count==len(set(order)),'cluster size')
    check(len(set(x[0] for x in order))==count and
          all(len({s[0] for s in order[k:k+3]})==1 for k in range(0,len(order),3)),'fragmented cluster')
    rng=np.random.default_rng(seed)
    sample_ids=rng.integers(count,size=(draws,count))
    take=(sample_ids[:,:,None]*3+np.arange(3)).reshape(draws,-1)
    samples={};stats={}
    for arm in ARMS:
        v=groups[arm]
        check([(r['id'],r['seed']) for r in v]==order,'unpaired arm')
        a=arrays(v);point=measure(a)
        samples[arm]=measure({k:z[take] for k,z in a.items()})
        stats[arm]=dict(n=count,slots=len(v),**{k:float(t) for k,t in point.items()})
        if 'fold' in a:stats[arm].update(flips=int(a['flips'].sum()),centers=int(a['centers'].sum()))
        if 'ring' in a:stats[arm].update(ring_passes=int(a['ring_pass'].sum()))
    for control in ['P3_EMA','U1','SigmaDock']:
        for k in samples[control]:
            v=samples['P4_EMA'][k]-samples[control][k]
            good=v[np.isfinite(v)]
            check(len(good)>0,'undefined contrast')
            lo,hi=np.quantile(good,[.025,.975])
            ci.append(dict(panel=tag,reference=control,metric=k,clusters=count,slots=3*count,n_boot=len(good),seed=seed,
                estimate=stats['P4_EMA'][k]-stats[control][k],low=float(lo),high=float(hi),
                unit='fraction' if k.endswith('_fraction') or k in ['hit2','hit4','soft','flip','ring_pass'] else 'degrees' if k in ('omega','drift')
                else 'A2' if k=='E85' else 'pairs' if k=='pairs75' else 'A'))
    return stats

def sm_relative(sm):
    # Additional uncertainty for the 5% interpretation. This never affects model selection.
    slots=[(q['id'],q['seed']) for q in sm['U1']]
    check(len(slots)==90 and slots==[(q['id'],q['seed']) for q in sm['P4_EMA']],'SM order')
    ids=np.random.default_rng(642011).integers(30,size=(2000,30))
    out={}
    for name,key,reduce in [('hit','hit2',np.mean),('rmsd','rmsd',np.median)]:
        data={m:np.array([q[key] for q in sm[m]]).reshape(30,3) for m in ['U1','P4_EMA']}
        base,model=[reduce(data[m][ids],axis=(1,2)) for m in ('U1','P4_EMA')]
        ok=base>0
        change=model[ok]/base[ok]-1
        lo,hi=np.percentile(change,[2.5,97.5])
        out[name]=dict(low=float(lo),high=float(hi),valid=int(ok.sum()))
    return out

def export(key,root,entries,step):
    entry=entries[key]['entry']
    fixed(Path(entry[2]),entries[key]['sha256'])
    _,_,m,_,_=sample(entry)
    out=R/'cases'/(key+'.sdf')
    coords=[]
    with Chem.SDWriter(str(out)) as writer:
        writer.SetForceV3000(True)
        for arm,s in [('U1',0),(A3,read(archived('DECISION_LOCK.json'))['selected']['step']),(A4,step)]:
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
def verdict(s,ci,lock,a,sm):
    t=PANELS[0]
    def diff(k):
        v,=[r for r in ci if r['panel']==t and r['reference']==A3 and r['metric']==k]
        return v
    m=s[t][A4]
    p,b=s[SM][A4],s[SM]['U1']
    relative=dict(hit=p['hit2']/b['hit2']-1,rmsd=p['median']/b['median']-1)
    protect=relative['hit']>=-.05 and relative['rmsd']<=.05 and not lock['diagnostic_only']
    yes=protect and m['median']<=3 and m['hit2']>=.35 and diff('median')['high']<0 and diff('hit2')['low']>0
    poor=m['median']>4 or m['hit2']<.20
    large=a['ProtFrag']['passed']>=10000
    components=['translation_fraction','rotation_fraction','folding_fraction']
    return dict(route1=bool(yes),poor_performance=bool(poor),sufficient_scale=large,
        route2_performance_and_scale=bool(poor and large),proof_of_architecture_ceiling=False,
        SM_pass=bool(protect),SM_relative=relative,SM_intervals=sm_relative(sm),
        dominant_squared_error=max(components,key=m.get),diagnostic=lock['diagnostic_only'])

def rigid_limits(rows):
    # Retrospective diagnostic using labels only after selection and inference.
    # Kabsch minimizes corresponding-atom RMSD over all proper rigid motions.
    out={}
    for arm in ARMS:
        group=[v for v in rows if v['panel']==PANELS[0] and v['arm']==arm]
        check(len(group)==63,'short panel')
        hits={k:sum(v[k]<2 for v in group) for k in ('rmsd','centered','fold','centroid')}
        largest=Counter()
        for r in group:
            blocks=dict(centroid=r['centroid']**2,orientation=r['rotation2'],fold=r['fold']**2)
            largest[max(blocks,key=blocks.get)]+=1
            check(r['fold']<=r['centered']+1e-6 and r['centered']<=r['rmsd']+1e-6,'Kabsch ordering')
        out[arm]=dict(n=len(group),hits=hits,largest=dict(largest),
                      upper_at_2A=hits['fold']/len(group),miss_even_after_alignment=len(group)-hits['fold'],
                      needed_for_35pct=int(np.ceil(.35*len(group))),
                      hit_complexes=len({v['id'] for v in group if v['hit2']}))
    return out

def main():
    check(not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    lock=open_blind()
    a=read('SPLIT_AUDIT.json')
    complete=read(W/'completed.json')
    check(complete['decision']==sha(LOCK),'frozen decision')
    fixed(W/'sets.json',a['set_digest'])
    fixed(W/'graphs.json',a['graph_digest'])
    fixed(W/'blind/records.json',a['blind_digest'])
    records=read(W/'blind/records.json')
    sets=read(W/'sets.json')
    root=W/'replay'
    for k,h in complete['files'].items():fixed(root/k,h)
    original=read(archived('EVAL_P3.json'))
    historical={(q['arm'],q['id'],q['seed']):q for q in original['rows']}
    qmap={}
    for key,h in read(W/'blind/graphs.json').items():
        pt=W/'blind'/(key+'.pt')
        fixed(pt,h)
        x=torch.load(pt,weights_only=False,map_location='cpu')
        for arm,sd in itertools.product(ARMS,PEP_SEEDS):
            f=read(root/f'{arm}_{key}_{sd}.json')
            row=f['row']
            check(f['arm']==arm and row['id']==key and row['seed']==sd and row['aa']==x.aa,'pair')
            check(row==measure_world(row,np.asarray(f['world']),x),'world metric')
            tag=(arm,key,sd)
            if tag in historical:
                check(f['archive'] and all(row[k]==v for k,v in historical[tag].items() if k not in ('arm','panel')),'P3 value')
            else:check(not f['archive'],'fresh record')
            qmap[tag]=dict(row,arm=arm,archive=f['archive'])
    stats={};ci=[];rows=[];individual={}
    for tag in PANELS:
        groups={arm:[qmap[arm,key,sd] for key in sets[tag] for sd in PEP_SEEDS] for arm in ARMS}
        stats[tag]=paired(tag,groups,ci)
        for k in sets[tag]:
            individual[k]={arm:{s:float(u) for s,u in measure(arrays([qmap[arm,k,sd] for sd in PEP_SEEDS])).items()} for arm in ARMS}
        for sub in groups.values():rows.extend(dict(r,panel=tag) for r in sub)
    sm={}
    for arm in ARMS:
        sm[arm]=sorted(read(root/(arm+'_sm.json')),key=lambda z:(z['id'],z['seed']))
        check(len(sm[arm])==90 and {v['seed'] for v in sm[arm]}==set(SM_SEEDS),'SM seeds')
        for q in sm[arm]:
            if arm!=A4:check(historical[arm,q['id'],q['seed']]==dict(q,panel=SM),'SM parity '+arm)
            rows.append(dict(q,panel=SM,archive=arm in (A3,'SigmaDock')))
    stats[SM]=paired(SM,sm,ci)
    check(stats[PANELS[0]][A3]['slots']==63 and round(100*stats[PANELS[0]][A3]['hit2'],1)==15.9,'P3 4-6 parity')
    n=(sum(map(lambda t:len(sets[t]),PANELS))*3+90)*4
    check(len(rows)==n==len({(r['arm'],r['id'],r['seed']) for r in rows}),'complete slots')
    cases=[export(k,root,records,lock['selected']['step']) for k in a['cases']]
    doc=dict(decision=sha(LOCK),slots=n,summary=stats,individual=individual,rigid_limits=rigid_limits(rows),
             components='per-slot world squared RMSD = centroid^2 + rotation2 + fold^2, slot-weighted fractions',
             assessment=verdict(stats,ci,lock,a,sm),U1_replayed=read(W/'U1_parity.json'),cases=cases,rows=rows)
    write('EVAL_P4.json',json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    with (R/'PAIRED_CI.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=ci[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(ci)
    curves=list(map(json.loads,MONITOR.read_text().splitlines()))
    snap=torch.load(W/'progress.pt',map_location='cpu',weights_only=False)
    hist=np.array(snap['history'])
    check(snap['curves']==curves and hist.shape==(6000,7) and np.array_equal(hist[:,0],np.arange(1,6001)),'full history')
    check(len(snap['opt']['state'])==948 and all(int(r['step'])==6000 for r in snap['opt']['state'].values()),'backbone')
    check(np.isfinite(hist).all() and all(rate(i)==v for i,v in enumerate(hist[:,1],1)) and hist[:,4].min()>0,'finite training')
    del snap
    timer=timing(hist)
    draw(doc,curves,ci,timer,lock)
    render(doc,curves,ci,timer,lock,a)
    status('ANALYSIS',n=n,verdict=doc['assessment'])
if __name__=='__main__':guard(main)
