"""Fixed-denominator paired pocket bootstrap. No samples pooled across methods."""
from common5 import *
from collections import defaultdict
import numpy as np
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
ARMLIST=list(ARMS)
GROUPS=['all','missing23','strict','multi73','single4']
MODES=('score','min','dock')
GATES='first_ok accepted backend connected physical bare_success valid_bare valid_final success strict trigger adopt'.split()
PROPS='MW QED SA SA_norm LogP HBD HBA heavy Lipinski Lipinski_le1 molecule_novel scaffold_novel undefined_stereo Tanimoto'.split()
def mean(x):return float(np.mean(x)) if len(x) else None
def median(x):return float(np.median(x)) if len(x) else None
def vec(x):return np.asarray(x,np.float64)
def ratio(x,y):return np.divide(x,y,out=np.full_like(x,np.nan,dtype=np.float64),where=y>0)
def pack(groups):
    vals=[v for a in groups for v in a]
    assert np.isfinite(vals).all()
    means=[mean(g) for g in groups if len(g)]
    return dict(n=len(vals),pockets=len(means),mean=mean(vals),median=median(vals),macro_mean=mean(means),
        macro_median=median(means),median_of_pocket_medians=median([median(g) for g in groups if len(g)]),
        reason=None if vals else 'no eligible observations')
def weighted_median(groups,w):
    # Exact median on a resampled multiset, including even population sizes.
    flat=np.asarray([(v,i) for i,g in enumerate(groups) for v in g],float)
    if not len(flat):return np.full(len(w),np.nan)
    flat=flat[np.argsort(flat[:,0])]
    counts=np.cumsum(w[:,flat[:,1].astype(int)],axis=1,dtype=np.int32)
    sizes=counts[:,-1]
    def take(idx):return flat[(counts<np.where(sizes>0,idx,0)[:,None]).sum(1),0]
    return np.where(sizes>0,(take((sizes+1)//2)+take((sizes+2)//2))*.5,np.nan)
def stats(groups,w,med=False):
    counts=vec([len(g) for g in groups])
    sums=vec([sum(g) for g in groups])
    sums1=ratio(sums,counts)
    out=dict(mean=ratio(w@sums,w@counts),macro_mean=ratio(w@np.nan_to_num(sums1),w@(counts>0)))
    if med:
        out['median']=weighted_median(groups,w)
        out['macro_median']=weighted_median([[v] if np.isfinite(v) else [] for v in sums1],w)
    return out
def delta(b,r):
    d=r-b
    assert not np.isinf(d).any()
    if not np.isfinite(d[0]):return dict(delta=None,ci95=None,valid_draws=0,reason='no paired estimand')
    draws=d[1:][np.isfinite(d[1:])]
    return dict(delta=float(d[0]),ci95=np.quantile(draws,[.025,.975]).tolist() if len(draws) else None,valid_draws=len(draws))
def bootstrap(ids):
    n=len(ids)
    draws=np.random.default_rng(642011).integers(0,n,size=(2000,n))
    w=np.zeros((2001,n),dtype=np.float64)
    w[0]=1.
    np.add.at(w[1:],(np.arange(2000)[:,None],draws),1.)
    assert np.all(w.sum(1)==n)
    return w
def compare(groups,w,med=False):
    d1,d2=(stats(gs,w,med) for gs in groups)
    rec={m:delta(d1[m],d2[m]) for m in d1}
    pairs=[[mean(b)-mean(a)] if a and b else [] for a,b in zip(*groups,strict=True)]
    rec['common_pocket_difference']=dict(n=sum(map(len,pairs)),**delta(np.zeros(len(w)),stats(pairs,w)['mean']))
    return rec

def diversity(by_id,w):
    # Aggregate ordered pair sums by original pocket for an exact clustered bootstrap.
    gs=[[FP.GetFingerprint(Chem.MolFromSmiles(x['smiles_2d'])) for x in g] for g in by_id]
    n=vec([len(g) for g in gs])
    fp=[f for g in gs for f in g]
    dist=np.array([1.-vec(DataStructs.BulkTanimotoSimilarity(f,fp)) for f in fp])
    index=np.repeat(np.arange(len(n)),n.astype(int))
    matrix=np.zeros((len(n),len(n)))
    if len(index):
        assert np.isfinite(dist).all() and np.allclose(dist,dist.T) and np.count_nonzero(np.diag(dist))==0
        np.add.at(matrix,(index[:,None],index[None,:]),dist)
    total=w@n
    pooled=ratio(((w@matrix)*w).sum(1),total*(total-1))
    within=ratio(np.diag(matrix),n*(n-1))
    macro=ratio(w@np.nan_to_num(within),w@(n>=2))
    within_pool=ratio(w@np.diag(matrix),w@(n*(n-1)))
    def val(x):return float(x[0]) if np.isfinite(x[0]) else None
    rec=dict(overall=val(pooled),overall_pairs=len(fp)*(len(fp)-1)//2,
        within_macro=val(macro),within_median=median(within[np.isfinite(within)]),
        within_pooled=val(within_pool),within_pockets=int((n>=2).sum()),within_pairs=int(sum(n*(n-1)/2)),
        per_pocket=[float(v) if np.isfinite(v) else None for v in within])
    return rec,dict(overall=pooled,within_macro=macro,within_pooled=within_pool)

def load():
    end=read('SCORE_DONE.json')
    assert sha(R/'VINA_DETAILS.jsonl.gz')==end['details_sha'] and sha(R/'MOLECULES.jsonl')==end['molecules_sha']
    rows={a:jsonl(R/a/'TASKS.jsonl') for a in ARMS}
    with gzip.open(R/'VINA_DETAILS.jsonl.gz','rt') as f:sc=[json.loads(l) for l in f]
    chem=jsonl(R/'MOLECULES.jsonl')
    assert len(chem)==len(sc)==100+2*sum(r['output']['success'] for vals in rows.values() for r in vals)
    scores={(x['method'],x['id'] if x['method']=='native' else x['slot'],x['kind']):x for x in sc}
    molecules={(x['method'],x['id'] if x['method']=='native' else x['slot'],x['kind']):x['values'] for x in chem}
    assert len(scores)==len(sc) and set(scores)==set(molecules)
    return rows,scores,molecules

def summarize(arm,ids,rows,scores,molecules,w):
    group=[rows[arm][10*i:10*i+10] for i in ids]
    flat=[x for g in group for x in g]
    assert all([x['seed'] for x in g]==SEEDS and len({x['id'] for x in g})==1 for g in group)
    out=[x['output'] for x in flat]
    values={};slots=defaultdict(dict)
    def field(name,fn,cond=lambda x:True):
        vs=values[name]=[]
        for g in group:
            arr=[];vs.append(arr)
            for x in g:
                if not cond(x):continue
                v=fn(x)
                if v is not None:
                    assert np.isfinite(v),name
                    arr.append(float(v));slots[name][x['slot']]=float(v)
    for key in GATES:field(key,lambda x:x[key] if key in x else x['output'][key])
    field('attempts',lambda x:x['attempts'])
    field('N',lambda x:len(x['bag']),lambda x:x['accepted'])
    field('added',lambda x:x['output']['added'],lambda x:x['output']['success'])
    for k,v in [('success','pass'),('strict','strict_pass')]:
        for n in (3,10):
            values[v+str(n)]=[[int(any(x['output'][k] for x in g[:n]))] for g in group]
    def passed(x):return x['output']['success']==1
    def decorated(x):return x['output']['strict']==1
    def molval(x,k='full'):return molecules[arm,x['slot'],k]
    def score(x,k='full'):return scores[arm,x['slot'],k]
    def native(x):return scores['native',x['id'],'native']
    for key in PROPS:
        for part in ('full','bare'):
            field(part+'.'+key,lambda x:molval(x,part).get(key),passed)
    for part in ('full','bare'):
        for k in ('unchanged_stereo','optimized_valid'):
            field(part+'.'+k,lambda x:score(x,part).get(k),passed)
        for label in ('raw_check','optimized_check'):
            field(part+'.'+label,lambda x:score(x,part).get(label,{}).get('pass_geometry'),passed)
            for c in ('protein','intra','new_protein','new_intra','added_angles_lt85'):
                field(part+'.'+label+'.'+c,lambda x:score(x,part).get(label,{}).get('contacts',{}).get(c),passed)
    for mode in MODES:
        def paired(x):
            a,b=score(x)[mode],native(x)[mode]
            return a-b if a is not None and b is not None else None
        def ha(x):
            d=paired(x)
            return None if d is None else int(d<0.)
        field(mode,lambda x:score(x)[mode],passed)
        field(mode+'.vs_native',paired,passed)
        field(mode+'.HA',ha,passed)
        values[mode+'.top1']=[[min(g)] if g else [] for g in values[mode]]
        if mode!='dock':
            field(mode+'.bare',lambda x:score(x,'bare')[mode],passed)
            def diff(x):
                a,b=score(x)[mode],score(x,'bare')[mode]
                return a-b if a is not None and b is not None else None
            field(mode+'.delta',diff,passed)
            field(mode+'.delta_added',diff,decorated)
    for name,key in [('bare_contacts','protein'),('bare_contacts','intra'),('final_contacts','new_protein'),('final_contacts','new_intra'),
                     ('final_contacts','protein'),('final_contacts','intra')]:
        field(name+'.'+key,lambda x:x['output'].get(name,{}).get(key))
    for lab in ('disconnected','invalid_bare','short','long','n_targets_bad','bad_direction','hard_overlaps','nonbond_clashes','pocket_clashes','escaped','excess','severe_motion_guard'):
        field('failure.'+lab,lambda x:int(lab in x['output']['failure']))
    summary={name:pack(v) for name,v in values.items()}
    counts={name:int(sum(map(sum,values[name]))) for name in GATES+['pass3','pass10','strict_pass3','strict_pass10']}
    assert counts['success']==summary['full.QED']['n'] and counts['strict']<=counts['success']<=counts['bare_success']
    assert counts['pass3']<=counts['pass10'] and counts['strict_pass10']<=counts['pass10']
    contacts={k:dict(pairs=int(sum(map(sum,v))),affected=sum(a>0 for g in v for a in g),assessed=summary[k]['n'])
              for k,v in values.items() if '_contacts.' in k}
    assert all(not s['pairs'] for k,s in contacts.items() if 'new_' in k)
    props=[[molval(x) for x in g if passed(x)] for g in group]
    div,rep=diversity(props,w)
    def hits(name):return sum(int(d[name]) for g in props for d in g if d[name] is not None)
    chosen=[q.get('suffix') if q['adopt'] else q.get('raw') for q in out]
    failed=Counter()
    for q in out:
        if not q['success']:failed.update(set(q['failure']))
    s=dict(pockets=len(ids),slots=len(flat),counts=counts,contacts=contacts,
        novelty_counts={k:hits(k) for k in ['molecule_novel','scaffold_novel','Lipinski']},
        unique_2d=len({d['smiles_2d'] for g in props for d in g}),unique_murcko=len({d['scaffold'] for g in props for d in g}),
        diversity=div,metrics=summary,
        failure=dict(status=Counter(q['status'] for q in out),failed_labels=failed,details_nonexclusive=True,
            proposal_rejections=Counter(f[0] for x in flat for f in x['proposal_failures']),
            attempts_histogram=Counter(x['attempts'] for x in flat),selected_bare_pairs={k:sum(q.get(k,0) for q in chosen if q) for k in ('pocket_clashes','nonbond_clashes','hard_overlaps','short','long','bad_direction','n_targets_bad')}),
        timing=dict(backend_s=sum(x['total_backend_s'] for x in flat),main_s=sum(x['raw_s'] for x in out),
            w1_s=sum(x['w1_s'] for x in out),solver_and_draw_s=sum(x['proposal_s'] for x in flat)))
    return s,values,slots,rep
def native_stats(ids,scores,molecules):
    info={}
    for key in MODES+('optimized_valid','unchanged_stereo'):
        vals=[scores['native',i,'native'].get(key) for i in ids]
        info[key]=pack([[v] if v is not None else [] for v in vals])
    for key in PROPS:
        if key=='Tanimoto':continue
        vals=[molecules['native',i,'native'].get(key) for i in ids]
        info[key]=pack([[v] if v is not None else [] for v in vals])
    return info
def aggregate(rows,scores,molecules,splits):
    groups={};bootstrap_stats={};scoring={}
    tables=[];cirows=[]
    for group in GROUPS:
        ids=splits[group]
        assert ids and len(set(ids))==len(ids)
        w=bootstrap(ids)
        summaries,vals,slot,di=zip(*(summarize(a,ids,rows,scores,molecules,w) for a in ARMS))
        groups[group]=dict(ids=ids,arms=dict(zip(ARMS,summaries)),native=native_stats(ids,scores,molecules))
        scoring[group]=dict(native=groups[group]['native'],arms={})
        for name,s in zip(ARMS,summaries):
            scoring[group]['arms'][name]={k:v for k,v in s['metrics'].items() if k.split('.')[0] in MODES or 'check' in k or 'optimized' in k or 'stereo' in k}
            tables.extend(dict(group=group,method=name,key=k,**v) for k,v in s['metrics'].items())
        assert vals[0].keys()==vals[1].keys()
        out={}
        for k in vals[0]:
            out[k]=compare([v[k] for v in vals],w,med=k.split('.')[0] in MODES or k.startswith('full.'))
            if k in ('score','min','dock','full.QED','full.SA','full.MW','full.SA_norm','full.LogP','full.Lipinski','full.molecule_novel','full.scaffold_novel','score.HA','min.HA','dock.HA','score.delta','min.delta','score.delta_added','min.delta_added'):
                shared=slot[0][k].keys()&slot[1][k].keys()
                dx=[[slot[1][k][j]-slot[0][k][j] for j in range(i*10,i*10+10) if j in shared] for i in ids]
                s=stats(dx,w)
                out[k]['matched_slots']=dict(n=len(shared),pockets=sum(bool(x) for x in dx),**delta(np.zeros(len(w)),s['mean']))
        for k in di[0]:out['diversity.'+k]=dict(mean=delta(di[0][k],di[1][k]))
        for k,z in out.items():
            for estimate,v in z.items():
                cirows.append(dict(group=group,key=k,estimate=estimate,delta=v['delta'],low=v['ci95'][0] if v['ci95'] else None,
                               high=v['ci95'][1] if v['ci95'] else None,draws=v['valid_draws'],n=v.get('n'),pockets=v.get('pockets')))
        wins={}
        for k in ('success','strict','pass3','pass10','strict_pass10','score','min','dock'):
            aa=vals[0][k];bb=vals[1][k]
            c=Counter()
            for g,h in zip(aa,bb):
                if not g or not h:c['missing']+=1;continue
                diff=(mean(h)-mean(g))*(-1 if k in MODES else 1)
                c['R1' if diff>0 else '4a-B' if diff<0 else 'tie']+=1
            wins[k]=c
        bootstrap_stats[group]=dict(pockets=len(ids),seed=642011,metrics=out,per_pocket_wins=wins)
    return groups,bootstrap_stats,scoring,tables,cirows
def selected_cases(rows,scores,splits):
    out={}
    for arm in ARMS:
        selected=[];used=set()
        for g in ('strict','missing23','strict','missing23','all'):
            for fallback in (g,'all'):
                pool=[]
                for x in rows[arm]:
                    i=x['id'];j=x['slot']
                    if i in used or i not in splits[fallback] or not x['output']['success']:continue
                    f=scores[arm,j,'full'].get('min');n=scores['native',i,'native'].get('min')
                    if f is None or n is None:continue
                    pool.append(((not x['output']['strict'],f-n,f,i,j%10),x))
                if pool:break
            rank,x=min(pool,key=lambda a:a[0])
            selected.append((g,x,rank));used.add(x['id'])
        assert len(used)==5
        out[arm]=selected
    return out
def cases(rows,scores,splits):
    from score5 import mol,native,load_proteins,sdf_check
    table=panel();pockets=load_proteins()
    checks=read('OFFICIAL100_POCKETS_AUDIT.json')['records']
    groups=[]
    for arm,chosen in selected_cases(rows,scores,splits).items():
        for n,(g,r,key) in enumerate(chosen,1):
            i=r['id'];slot=r['slot'];h=r['pocket']
            path=R/'cases'/arm/f'{n:02}_P{i:03}_S{r["seed"]}'
            path.mkdir(parents=True)
            structures=dict(bare_assembled=mol(r,'bare'),e2e_decorated=mol(r,'full'),native_ligand=native(i,table[i],checks[i]))
            files={label:sdf_check(m,path/(label+'.sdf'),f'{arm}_P{i:03}_{label}') for label,m in structures.items()}
            frame=pockets[h]['frame']
            full=scores[arm,slot,'full'];ref=scores['native',i,'native']
            item=dict(method=arm,id=i,slot=slot,seed=r['seed'],preference=g,folder=str(path.relative_to(R)),
                strict=i in splits['strict'],missing=i in splits['missing23'],added=r['output']['added'],
                score=full['score'],min=full['min'],dock=full['dock'],native_min=ref['min'],delta_min=key[1],
                max_error_A=max(d['max_error_A'] for d in files.values()),pocket=h)
            meta=dict(**item,files=files,frame='World angstrom. xyz = local @ axes.T + origin. No reference alignment.',
                 origin=frame['origin'].tolist(),axes=frame['axes'].tolist(),target=checks[i]['target'],pdb=checks[i]['pdb'],
                 protein_file=table[i]['pocket'],ligand_file=table[i]['ligand'],native_sha=checks[i]['ligand_sha'],
                 bare_fragment=r['output']['frag'],bare_to_full=list(range(structures['bare_assembled'].GetNumAtoms())))
            write(path/'metadata.json',meta)
            groups.append(item)
    assert len(groups)==10 and max(x['max_error_A'] for x in groups)<1e-4
    write('CASE_INDEX.json',dict(rule=read('CONFIG.json')['cases'],n=len(groups),checks=30,groups=groups))
def savecsv(filename,rows):
    with (R/filename).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def export_pockets(rows,scores,molecules,splits):
    # One row per arm and ID, including unscored/zero-success pockets.
    items=[]
    for i in range(100):
        for a in ARMLIST:
            z=rows[a][10*i:10*(i+1)]
            passers=[t for t in z if t['output']['success']]
            r=dict(id=i,method=a,pocket=z[0]['pocket'],missing23=int(i in splits['missing23']),strict_unseen=int(i in splits['strict']),
                  slots=len(z),first=sum(t['first_ok'] for t in z),accepted=sum(t['accepted'] for t in z),
                  connected=sum(t['output']['connected'] for t in z),physical=sum(t['output']['physical'] for t in z),
                  success=len(passers),strict=sum(t['output']['strict'] for t in z),pass3=int(any(t['output']['success'] for t in z[:3])),
                  pass10=int(bool(passers)),strict_pass10=int(any(t['output']['strict'] for t in z)))
            vals=[molecules[a,t['slot'],'full'] for t in passers]
            for k in PROPS:r[k]=mean([v[k] for v in vals if v[k] is not None])
            fp=[FP.GetFingerprint(Chem.MolFromSmiles(d['smiles_2d'])) for d in vals]
            r['within_diversity']=mean([1.-DataStructs.TanimotoSimilarity(s,t) for j,s in enumerate(fp) for t in fp[:j]])
            for k in MODES:
                native=scores['native',i,'native'][k]
                results=[scores[a,t['slot'],'full'][k] for t in passers]
                valid=[q for q in results if q is not None]
                r[k+'_n']=len(valid);r[k+'_native']=native
                r[k+'_mean']=mean(valid);r[k+'_median']=median(valid)
                r[k+'_top1']=min(valid,default=None)
                r[k+'_ha']=mean([x<native for x in valid]) if native is not None else None
                if k!='dock':
                    pairs=[(t['output']['added'],score,scores[a,t['slot'],'bare'][k]) for t,score in zip(passers,results) if score is not None and scores[a,t['slot'],'bare'][k] is not None]
                    r[k+'_delta']=mean([b-c for n,b,c in pairs])
                    r[k+'_delta_added']=mean([b-c for n,b,c in pairs if n])
            items.append(r)
    assert len(items)==200
    savecsv('PER_POCKET.csv',items)
def run():
    state('2-summary','开始按口袋配对自举，核对分母和汇总口径')
    rows,scores,molecules=load()
    exposure=read('EXPOSURE_OFFICIAL100.json');splits=exposure['groups']
    assert len(splits['strict'])==37 and len(splits['missing23'])==23
    groups,paired,scoring,tables,cirows=aggregate(rows,scores,molecules,splits)
    cfg=read('CONFIG.json')
    write('OFFICIAL100_RESULTS.json',dict(training_steps=0,arms=cfg['arms'],seeds=SEEDS,groups=groups,
          fields='mean/median = pooled by molecule. macro_mean/macro_median = mean/median of within-ID means. Top1 = minimum of eligible scores per ID. Rates as fractions. Chemistry conditional on final gate pass. Diversity computed from achiral Morgan-2048 r2.',task_audit=read('TASK_AUDIT.json')))
    write('PAIRED_4AB_VS_R1.json',dict(contrast='R1_CD_Reg minus 4a-B',bootstrap=cfg['bootstrap'],
          method='Paired resampling of IDs within each stratum, all 10 seeds and both arms retained. Pointwise percentile CIs; no multiple testing adjustment. Mean and macro estimands use arm-specific eligible denominators; common_pocket_difference restricts to shared IDs, matched_slots to paired ID/seed successes. For diversity use sums of all distances incl copies in resampled pockets.',
          groups=paired))
    write('SCORING_OFFICIAL100.json',dict(settings=cfg['scoring'],budget=read('DOCK_BUDGET.json'),audit=read('SCORE_DONE.json'),
        skipped=Counter(x['reason'] for x in scores.values() if x['status']!='OK'),groups=scoring))
    savecsv('TABLES.csv',tables);savecsv('PAIRED_CI.csv',cirows)
    export_pockets(rows,scores,molecules,splits)
    cases(rows,scores,splits)
    state('2-sdf','已核验 10 组共 30 份 SDF 及全部配对统计')
if __name__=='__main__':execute('2-summary',run)
