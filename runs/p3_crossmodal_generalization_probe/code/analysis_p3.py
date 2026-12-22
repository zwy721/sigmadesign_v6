"""Paired estimands on frozen rows. Cases always follow the audit order."""
from p3core import *
from collections import defaultdict
from rdkit import Chem
from samples import sample
from sigmadesign6.physical import conformer
import statistics
from analysis_text import render
from curves_p3 import draw

def arrays(rows):
    keys=['rmsd','hit2','hit4','soft','E85','pairs75']
    if 'aa' in rows[0]:
        keys+=['fold','CN','omega','drift','flips','centers','cut']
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
    for arm in MODELS:
        v=groups[arm]
        check([(r['id'],r['seed']) for r in v]==order,'unpaired arm')
        a=arrays(v);point=measure(a)
        samples[arm]=measure({k:z[take] for k,z in a.items()})
        stats[arm]=dict(n=count,slots=len(v),**{k:float(t) for k,t in point.items()})
        if 'fold' in a:stats[arm].update(flips=int(a['flips'].sum()),centers=int(a['centers'].sum()))
        if 'ring' in a:stats[arm].update(ring_passes=int(a['ring_pass'].sum()))
    for control in ['U1','SigmaDock']:
        for k in samples[control]:
            v=samples['P3_EMA'][k]-samples[control][k]
            good=v[np.isfinite(v)]
            check(len(good)>0,'undefined contrast')
            lo,hi=np.quantile(good,[.025,.975])
            ci.append(dict(panel=tag,reference=control,metric=k,clusters=count,slots=3*count,n_boot=len(good),seed=seed,
                estimate=stats['P3_EMA'][k]-stats[control][k],low=float(lo),high=float(hi),
                unit='fraction' if k in ['hit2','hit4','soft','flip','ring_pass'] else 'degrees' if k in ('omega','drift')
                else 'A2' if k=='E85' else 'pairs' if k=='pairs75' else 'A'))
    return stats

def sm_relative(sm):
    # Additional uncertainty for the 5% interpretation. This never affects model selection.
    slots=[(q['id'],q['seed']) for q in sm['U1']]
    check(len(slots)==90 and slots==[(q['id'],q['seed']) for q in sm['P3_EMA']],'SM order')
    ids=np.random.default_rng(642011).integers(30,size=(2000,30))
    out={}
    for name,key,reduce in [('hit','hit2',np.mean),('rmsd','rmsd',np.median)]:
        data={m:np.array([q[key] for q in sm[m]]).reshape(30,3) for m in ['U1','P3_EMA']}
        base,model=[reduce(data[m][ids],axis=(1,2)) for m in ('U1','P3_EMA')]
        ok=base>0
        change=model[ok]/base[ok]-1
        lo,hi=np.percentile(change,[2.5,97.5])
        out[name]=dict(low=float(lo),high=float(hi),valid=int(ok.sum()))
    return out

def export(key,root,entries,step):
    entry=entries[key]
    fixed(Path(entry[2]),read(W/'graphs.json')[key]['source'])
    _,_,m,_,_=sample(entry)
    out=R/'cases'/(key+'.sdf')
    coords=[]
    with Chem.SDWriter(str(out)) as writer:
        writer.SetForceV3000(True)
        for arm,s in [('U1',0),('P3_EMA',step)]:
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
    check(len(written)==2 and all(x is not None and x.GetNumAtoms()==m.GetNumAtoms() for x in written),'SDF load')
    def signature(mol):
        return ([(a.GetAtomicNum(),a.GetFormalCharge()) for a in mol.GetAtoms()],
                sorted(tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in mol.GetBonds()))
    check(all(signature(mol)==signature(m) for mol in written),'saved SDF topology')
    err=max(float(np.linalg.norm(y.GetConformer().GetPositions()-x,axis=1).max()) for x,y in zip(coords,written,strict=True))
    check(err<1.e-4,'SDF write error')
    return dict(path=str(out.relative_to(R)),sha256=sha(out),max_A=err)

def verdict(stats,ci,lock):
    def find(p,k,control='U1'):
        v,=[x for x in ci if x['panel']==p and x['metric']==k and x['reference']==control]
        return v
    lights={}
    for p in (PEP,LN,CP):
        d=find(p,'median')
        h=find(p,'ring_pass' if p==CP else 'hit2')
        lights[p]=('green' if d['high']<0 and h['low']>0 else
                  'red' if d['low']>0 or h['high']<0 else 'yellow')
    a,b=stats[SM]['P3_EMA'],stats[SM]['U1']
    ratios=dict(hit=a['hit2']/b['hit2'],rmsd=a['median']/b['median'])
    passed=ratios['hit']>=.95 and ratios['rmsd']<=1.05 and not lock['diagnostic_only']
    lights[SM]='green' if passed else 'red'
    lights['linear']='green' if all(lights[p]=='green' for p in (PEP,LN)) else (
                     'red' if 'red' in (lights[PEP],lights[LN]) else 'yellow')
    lights['U2']='green' if all(lights[k]=='green' for k in ['linear',CP,SM]) else 'red'
    return dict(lights=lights,SM_relative=ratios,diagnostic_only=lock['diagnostic_only'])

def main():
    check(not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU report')
    lock=open_blind()
    fixed(U1,SHA)
    audit=read('SPLIT_AUDIT.json')
    gs=Graphs('cpu')
    complete=read(W/'completed.json')
    check(complete['decision']==sha(LOCK),'decision digest')
    root=W/'replay'
    for k,h in complete['files'].items():fixed(root/k,h)
    ids=read(root/'pin.json')['peptides']
    rows=[]
    arms={}
    for model in MODELS:
        arm={}
        for key in ids:
            arm[key]=[]
            x=gs.get(key)
            for sd in PEP_SEEDS:
                record=read(root/f'{model}_{key}_{sd}.json')
                q=record['row']
                check((q['id'],q['seed'],record['arm'])==(key,sd,model),'slot identity')
                y=np.asarray(record['world'])
                geom=metrics(y,x.xyz,x.ix)
                dt=abs((omega(y,x.ix['omega'])-omega(x.xyz,x.ix['omega'])+180)%360-180)
                expected=dict(rmsd=geom['rmsd_A'],fold=kabsch(y,x.xyz),CN=geom['CN_MAE_A'],
                              omega=geom['omega_plane_deg'],drift=float(dt.mean()),flips=geom['flips'],
                              cut=geom['all_cuts_max_err_A'],closure=geom['closure_max_err_A'],ring=geom['ring_cuts_max_err_A'])
                check(all(q[k]==u or abs(q[k]-u)<1.e-8 for k,u in expected.items()),'recomputed geometry')
                check(q['fold']<=q['rmsd']+1.e-7 and q['aa']==x.aa,'internal fit')
                arm[key].append(q)
                rows.append(dict(q,arm=model,panel=next(t for t in TESTS if key in gs.sets[t])))
        arms[model]=arm
    stats={};ci=[];individual={}
    for panel in TESTS:
        keys=gs.sets[panel]
        groups={a:[q for k in keys for q in arms[a][k]] for a in MODELS}
        stats[panel]=paired(panel,groups,ci)
        if panel==LN:
            # Keep the full LNR test panel primary. One admissible case is itself cyclic.
            linear={a:[q for q in rr if gs.meta[q['id']]['rings']==0] for a,rr in groups.items()}
            stats['LNR_linear_only']=paired('LNR_linear_only',linear,ci)
        if panel in [LN,PEP]:
            for low,high in [(4,6),(7,9),(10,12)]:
                tmp={a:[q for q in rr if low<=q['aa']<=high] for a,rr in groups.items()}
                name=f'{panel}_{low}_{high}'
                if tmp['U1']:stats[name]=paired(name,tmp,ci)
        if panel in [CP,HIST,NC]:
            for k in keys:
                individual[k]={a:{name:float(x) for name,x in measure(arrays(arms[a][k])).items()} for a in MODELS}
    sm={}
    for arm in MODELS:
        sm[arm]=sorted(read(root/(arm+'_sm.json')),key=lambda r:(r['id'],r['seed']))
        check(len(sm[arm])==90 and set(q['seed'] for q in sm[arm])==set(SM_SEEDS),'SM panel')
        rows.extend(dict(q,panel=SM) for q in sm[arm])
    stats[SM]=paired(SM,sm,ci)
    check(len(rows)==(len(ids)*3+90)*3,'unique replay count')
    comparison=verdict(stats,ci,lock)
    comparison['SM_relative_change_ci']=sm_relative(sm)
    entries=read(W/'blind/sources.json')
    cases=[export(k,root,entries,lock['selected']['step']) for k in audit['eval_cases']]
    doc=dict(decision=sha(LOCK),slots=len(rows),summary=stats,assessment=comparison,
             CPSea_primary=gs.sets[CP],CPSea_diagnostic=gs.sets[HIST],per_complex=individual,
             LNR_linear_exclusions=[k for k in gs.sets[LN] if gs.meta[k]['rings']>0],
             parity={arm:read(W/(arm+'_parity.json')) for arm in ['U1','SigmaDock']},
             cases=cases,rows=rows)
    write('EVAL_P3.json',json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    with (R/'PAIRED_CI.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=ci[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(ci)
    curves=[json.loads(r) for r in MONITOR.read_text().splitlines()]
    draw(curves,stats,ci,lock)
    render(doc,curves,ci,lock,audit,gs.meta)
    status('ANALYSIS_DONE',slots=len(rows),CI=len(ci),verdict=comparison)
if __name__=='__main__':guard(main)
