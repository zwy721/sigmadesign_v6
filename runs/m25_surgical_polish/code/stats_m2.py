"""Paired, whole-pocket resampling on immutable per-slot results."""
from blind_data import *
from collections import defaultdict,Counter
from scipy.stats import rankdata
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs
from itertools import combinations
import csv,io,math
from geometry import metrics
import warnings

BOOT=2000
CI_SEED=642011
def avg(values):
    a=[float(x) for x in values if x is not None]
    return float(np.mean(a)) if a else None

def sum_ratio(rows,num,den):
    n=sum(r[den] for r in rows)
    return sum(r[num] for r in rows)/n if n else None

def means(rows,names):
    return {k:avg(r.get(k) for r in rows) for k in names.split()}

def serial(path,items):
    write(path,json.dumps(items,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')

def key(r):
    return r.get('pocket',r.get('id')),int(r['seed'])

def paired(ci,panel,contrast,left,right,fields):
    a,b=[{key(x):x for x in rows} for rows in (left,right)]
    check(a.keys()==b.keys() and len(a)==len(left)==len(right),'pairing '+panel)
    for expr in fields.split():
        mode,_,field=expr.partition('/')
        if not field:mode,field='mean',mode
        groups=defaultdict(list)
        def val(v):
            if mode=='fraction':
                u,n=field.split(':')
                return [v[u],v[n]]
            return v.get(field)
        for k in sorted(a):
            x,y=val(a[k]),val(b[k])
            if x is not None and y is not None:groups[k[0]].append([x,y])
        if not groups:continue
        values=list(groups.values())
        n=len(values)
        maxsize=max(map(len,values))
        arr=np.full((n,maxsize,2,2) if mode=='fraction' else (n,maxsize,2),np.nan)
        for j,v in enumerate(values):arr[j,:len(v)]=v
        def calc(z):
            if mode=='fraction':
                totals=np.nansum(z,axis=(1,2))
                d=totals[:,:,0]/np.maximum(totals[:,:,1],1.)
            elif mode=='median':d=np.nanmedian(z.reshape(len(z),-1,2),axis=1)
            elif mode=='pass3':d=np.nanmax(z,axis=2).mean(1)
            else:d=np.nanmean(z,axis=(1,2))
            return d[:,0]-d[:,1]
        point=float(calc(arr[None])[0])
        idx=np.random.default_rng(CI_SEED).integers(n,size=(BOOT,n))
        lo,hi=np.quantile(calc(arr[idx]),[.025,.975])
        ci.append(dict(panel=panel,contrast=contrast,metric=expr,clusters=n,slots=sum(map(len,values)),delta=point,
            lo95=float(lo) if n>1 else None,hi95=float(hi) if n>1 else None,draws=BOOT,seed=CI_SEED))

def smstats(rows,mode1=False):
    check(len(rows)==90 and len(set(map(key,rows)))==90,'SM denominator')
    if mode1:
        return dict(n=90,median=float(np.median([r['RMSD'] for r in rows])),
                    **means(rows,'RMSD hit soft75 E85 Score'))
    valid=[r for r in rows if r['success']]
    byp=defaultdict(list)
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    for r in valid:
        m=Chem.MolFromSmiles(r['smiles'])
        check(m is not None,'archived SMILES')
        byp[r['pocket']].append(gen.GetFingerprint(m))
    def div(fps):return avg(1-DataStructs.TanimotoSimilarity(u,v) for u,v in combinations(fps,2))
    return dict(n=90,count=len(valid),pass3=len(byp)/30,diversity=div(sum(byp.values(),[])),
        same_pocket_diversity=avg(div(v) for v in byp.values()),
        **means(rows,'success strict'),**means(valid,'soft75 E85 Score Min Dock QED SA novel heavy DockPerHeavy'),
        nVina={k:sum(r.get(k) is not None for r in valid) for k in ['Score','Min','Dock']})

@lru_cache(None)
def old(panel,label='M1'):
    check(s.PHASE=='blind' and LOCK.exists(),'sealed')
    fixed(M1_ROOT/'ARTIFACTS.sha256','6a617fb08262311da71ccf0ce80cb44d244c84ae44938bae15e43bb95cf23c9a')
    fixed(M2ROOT/'ARTIFACTS.sha256',M2MF)
    root=M1_ROOT if label=='M1' else M2ROOT
    return [r for r in readrows(sealed(root,f'SLOTS_{label}.jsonl')) if r['panel']==panel]

def small(rows,ci,export):
    archived=readrows(sealed(H,'METRICS.jsonl'))
    result={}
    for tag in ['A','NN','A3']:
        name='A_U1' if tag=='A' else f'C_U1_{tag}_D2'
        ref=[r for r in archived if r['group']==name]
        cur=[r for r in rows if (r['panel']=='A' if tag=='A' else r['panel']=='C' and r['mode']==tag)]
        check({(r['slot'],*key(r)) for r in cur}=={(r['slot'],*key(r)) for r in ref},'U1 slots')
        baseline=old('1'+tag)
        m2=old('1'+tag,'M2')
        table=dict(U1=ref,M1=baseline,M2=m2,M25=cur)
        if tag!='A':
            for model,records in table.items():
                for r in records:
                    if not r['success']:continue
                    count=Chem.MolFromSmiles(r['smiles']).GetNumHeavyAtoms()
                    check(count==r.get('heavy',count),'atom correspondence')
                    r['heavy']=count
                    r['DockPerHeavy']=r['Dock']/count if r.get('Dock') is not None else None
        result[tag]={name:smstats(bank,tag=='A') for name,bank in table.items()}
        fields='RMSD median/RMSD hit soft75 E85 Score' if tag=='A' else 'success strict pass3/success soft75 E85 Score Min Dock QED SA novel heavy DockPerHeavy'
        for label,source in [('M1',baseline),('U1',ref),('M2',m2)]:
            paired(ci,'1A' if tag=='A' else '1C_'+tag,'M25-'+label,cur,source,fields)
        for r in cur:export.append(dict(panel='1'+tag,**{k:v for k,v in r.items() if k not in ['file','panel','token']}))
    a=result['A']['U1']
    check(round(a['median'],3)==1.219 and round(a['hit']*90)==70 and round(a['soft75']*90)==3,'U1 parity')
    return result

def dstat(rows):
    if not rows:return dict(n=0)
    rms=np.array([x['rmsd'] for x in rows])
    total=(rms**2).mean()
    c2=np.mean([x['centroid']**2 for x in rows])
    r2=np.mean([x['rotation2'] for x in rows])
    f2=np.mean([x['fold']**2 for x in rows])
    check(abs(c2+r2+f2-total)<1e-5,'squared decomposition')
    return dict(n=len(rows),median=float(np.median(rms)),flip=sum_ratio(rows,'flips','centers'),
        flips=sum(r['flips'] for r in rows),centers=sum(r['centers'] for r in rows),
        orientation=float(np.sqrt(r2)),translation_fraction=float(c2/total),rotation_fraction=float(r2/total),
        fold_fraction=float(f2/total),**means(rows,'rmsd hit2 hit4 soft E85 omega drift CN fold centroid cut ring ring_pass closure'))

def dock(ci,export):
    p5=read(sealed(P5,'EVAL_P5.json'))
    check(p5['decision']==sha(sealed(P5,'DECISION_LOCK.json')),'P5 lock')
    ref=[dict(zip(p5['columns'],q,strict=True)) for q in p5['rows']]
    new=sum([read(W/f'dock_{j}.json') for j in range(3)],[])
    table={}
    for group,keys in panels().items():
        cur=[r for r in new if r['id'] in keys]
        check(set(map(key,cur))==set(itertools.product(keys,PEP_SEEDS)),'peptide coverage')
        local=table[group]={'M25':dstat(cur)}
        for k in keys:
            x=load_pep(k)
            for r in [z for z in cur if z['id']==k]:
                y=np.array(read(W/'bench'/k/f"dock_{r['seed']}.json")['world'])
                err=metrics(y,x.xyz,x.ix)
                check(abs(err['rmsd_A']-r['rmsd'])<1e-6 and err['flips']==r['flips'],'M25 world QA')
                export.append(dict(panel='2A',group=group,**r))
        for label,arch in [('M2','M2'),('M1','M1'),('U1','U1'),('P4','P4_EMA'),('P5-A','A_PureNative'),('P5-B','B_GlobalSeqAttn')]:
            other=([r for r in old('2A',label) if r['id'] in keys] if label in ['M1','M2'] else
                   [r for r in ref if r['arm']==arch and r['id'] in keys])
            local[label]=dstat(other)
            paired(ci,'2A_'+group,'M25-'+label,cur,other,
              'rmsd median/rmsd hit2 hit4 soft E85 omega drift CN fold centroid cut ring ring_pass closure fraction/flips:centers')
    return table

def auc(y,s):
    p=y.sum();n=len(y)-p
    return float((rankdata(s)[y==1].sum()-p*(p+1)/2)/(p*n)) if p*n else None
def paired_inverse(items,threshold,ci,base):
    root=M1_ROOT if base=='M1' else M2ROOT
    # M1 per-residue traces are local. Verify against the archived aggregate and
    # require identical residue labels, order, seeds and perturbation types.
    previous=read(sealed(root,'SUMMARY_'+base+'.json'))['inverse']['LNR']
    records=[]
    for row in items:
        ref=read(root/'.work/bench'/row['id']/'inverse.json')
        check(row['seq']==ref['seq'] and row['id']==ref['id'],'inverse pairs')
        def signature(d):
            return [(a['seed'],a['mode'],a['y']) for a in d['mutations']]
        check(signature(row)==signature(ref),'mutation label order')
        records.append((row,ref))
    def stats(indices,arm,cut):
        n=loss=0
        truth=[];risks=[]
        for j in indices:
            v=records[j][arm]
            n+=len(v['nll']);loss+=sum(v['nll'])
            truth.extend(x['y'] for x in v['mutations'])
            risks.extend(x['risk'] for x in v['mutations'])
        y=np.array(truth);s=np.array(risks)
        z=s>=cut
        return np.array([math.exp(loss/n),auc(y,s),2*(z*y).sum()/(z.sum()+y.sum())])
    metrics=['perplexity','auroc','f1']
    n=len(items)
    a=stats(range(n),1,previous['threshold'])
    check(max(abs(a[i]-previous[k]) for i,k in enumerate(metrics))<1e-8,'M1 mutation archive')
    def delta(idx):return stats(idx,0,threshold)-stats(idx,1,previous['threshold'])
    point=delta(range(n))
    lo,hi=np.quantile([delta(idx) for idx in np.random.default_rng(CI_SEED).integers(n,size=(BOOT,n))],[.025,.975],axis=0)
    for j,k in enumerate(metrics):
        ci.append(dict(panel='2B_LNR',contrast='M25-'+base,metric=k,clusters=n,slots=n,
            delta=point[j],lo95=lo[j],hi95=hi[j],draws=BOOT,seed=CI_SEED))

    def positions(arm,sub):
        cells=[(a==b,e) for item in records for v in [item[arm]]
               for a,b,e in zip(v['seq'][sub],v['greedy'][sub],v['nll'][sub],strict=True)]
        return dict(count=len(cells),correct=sum(x for x,_ in cells),mean_nll=avg(e for _,e in cells))
    breakdown={label:dict(first=positions(i,slice(0,1)),rest=positions(i,slice(1,None))) for i,label in enumerate(['M25',base])}
    check(sum(t['correct'] for t in breakdown[base].values())==round(previous['greedy']*previous['n']),'M1 AAR alignment')
    return breakdown

def inverse(threshold,ci,export):
    meta=read(W/'chains.json')
    freq=Counter(a for k in read(W/'sets.json')['train'] for a in meta[k]['seq'])
    top=freq.most_common(1)[0][0]
    out={}
    for group,keys in panels().items():
        if group=='CPSea' or not keys:continue
        items=[read(W/'bench'/k/'inverse.json') for k in keys]
        mut=[q for r in items for q in r['mutations']]
        y=np.array([q['y'] for q in mut],int);s=np.array([q['risk'] for q in mut])
        hit=(s>=threshold)
        pairs=[]
        for q in items:
            seq=q['seq']
            calc=lambda candidate:sum(i==j for i,j in zip(seq,candidate,strict=True))
            a=dict(id=q['id'],seed=PEP_SEEDS[0],n=len(seq),greedy=calc(q['greedy']),
                sampled=avg(calc(v) for v in q['sampled']),uncalibrated=sum(q['uncalibrated']),positions=q['positions'],nll_by_position=q['nll'],raw_by_position=q['uncalibrated'],most=seq.count(top),random=.05*len(seq),
                freq=sum(freq[t]/sum(freq.values()) for t in seq),nll=sum(q['nll']))
            pairs.append(a);export.append(dict(panel='2B',group=group,**a))
        n=sum(p['n'] for p in pairs)
        out[group]=dict(n=n,complexes=len(items),**{k:sum_ratio(pairs,k,'n') for k in ('greedy','sampled','freq','most','random')},
            top=top,perplexity=math.exp(sum_ratio(pairs,'nll','n')),threshold=threshold,mutation_N=len(y),positives=int(y.sum()),
            auroc=auc(y,s),f1=float(2*(hit*y).sum()/(hit.sum()+y.sum())))
        z=out[group]
        z['positions']={}
        z['raw_perplexity']=math.exp(sum_ratio(pairs,'uncalibrated','n'))
        z['rollout_first_nll']=avg(q['nll'][q['positions'][0]] for q in items)
        z['rollout_rest_nll']=avg(q['nll'][i] for q in items for i in q['positions'][1:])
        for label in ('M1','M2'):
            z['positions'].update(paired_inverse(items,threshold,ci,label))
            other=[r for r in old('2B',label) if r['id'] in keys]
            paired(ci,'2B_'+group,'M25-'+label,pairs,other,'fraction/greedy:n fraction/sampled:n fraction/nll:n')
        paired(ci,'2B_'+group,'M25-calibration',pairs,[dict(v,nll=v['uncalibrated']) for v in pairs],'fraction/nll:n')
        for label in ['freq','random','most']:
            base=[dict(v,greedy=v[label],sampled=v[label]) for v in pairs]
            paired(ci,'2B_'+group,'M25-'+label,pairs,base,'fraction/greedy:n fraction/sampled:n')
    return out

def generation_stats(rows,single=False):
    per=defaultdict(list)
    for r in rows:per[r['id']].append(r)
    def distance(a,b):return np.mean([i!=j for i,j in zip(a['seq'],b['seq'],strict=True)])
    n=len(rows)
    check(all(len(g)==(1 if single else 3) for g in per.values()),'seed count')
    return dict(n=n,newly_passing=sum(bool(r['success']) and not r['old_center'] for r in rows),
        lost_on_contacts=sum(bool(r['old_center']) and not r['success'] for r in rows),
        geometry_only=sum(r['valid'] and r['connected'] and r['assembled'] and
                          not any(r[j] for j in ('hard_prot','hard_intra','flips')) for r in rows),
        pass3=None if single else avg(max(r['success'] for r in g) for g in per.values()),
        **means(rows,'strict old_center blind_pass atom_hit geom'),passes=sum(r['success'] for r in rows),assembled_count=sum(r['assembled'] for r in rows),
        rama=sum_ratio(rows,'rama_allowed','rama_total'),flip=sum_ratio(rows,'flips','centers'),
        flips=sum(r['flips'] for r in rows),centers=sum(r['centers'] for r in rows),
        aar_micro=sum(r['aar']*r['length'] for r in rows)/sum(r['length'] for r in rows),
        diversity=avg(distance(a,b) for g in per.values() for a,b in combinations(g,2)),
        attempted=sum(r.get('attempted',False) for r in rows),accepted=sum(r.get('accepted',False) for r in rows),
        available=sum(r.get('deltaScore') is not None and r.get('deltaMin') is not None for r in rows),
        **means(rows,'valid connected cut assembled omega hard_prot hard_intra soft E85 center inside coverage receptor_fraction aar novel train_novel success Score Min NativeScore NativeMin deltaScore deltaMin IMPScore IMPMin'))

def generation(rows,ci,export):
    out={}
    fields='success strict pass3/success old_center cut assembled omega hard_prot hard_intra soft E85 center inside coverage aar novel Score Min deltaScore deltaMin IMPMin IMPScore fraction/flips:centers fraction/rama_allowed:rama_total'
    def distance_by_pocket(data):
        groups=defaultdict(list)
        for row in data:groups[row['id']].append(row['seq'])
        def distance(x,y):return sum(i!=j for i,j in zip(x,y,strict=True))/len(x)
        return [dict(id=k,seed=0,diversity=avg(distance(x,y) for x,y in combinations(v,2))) for k,v in groups.items()]
    for group in ['LNR']:
        selected=[r for r in rows if r['group']==group]
        if not selected:continue
        by={}
        for p,m in itertools.product(['I','II'],['NN','A3Pep']):
            v=by[p+'_'+m]=[r for r in selected if r['pipe']==p and r['mode']==m]
            check(len(v)==3*len(panels()[group]),'panel3 slots')
            for r in v:
                export.append(dict(panel='3',**{k:x for k,x in r.items() if k not in ('file','tag')}))
        for a,b in [('II_NN','I_NN'),('II_A3Pep','I_A3Pep'),('I_A3Pep','I_NN'),('II_A3Pep','II_NN')]:
            paired(ci,'3_'+group,a+'-'+b,by[a],by[b],fields)
            paired(ci,'3_'+group,a+'-'+b,distance_by_pocket(by[a]),distance_by_pocket(by[b]),'diversity')
        for m in ('NN','A3Pep'):
            by['Best3_II'+m]=[r for r in by['II_'+m] if r['best3']]
        for name,v in by.items():
            single=name.startswith('Best3')
            pipe,mode=v[0]['pipe'],v[0]['mode']
            keys={key(r) for r in v}
            for label in ('M1','M2'):
                other=[]
                for q in old('3',label):
                    if key(q) not in keys or q['pipe']!=pipe or q['mode']!=(mode.replace('Pep','') if label=='M1' else mode):continue
                    geom=int(q['valid'] and q['connected'] and q['assembled'] and not any(q[k] for k in ['hard_intra','hard_prot','flips']))
                    ok=int(geom and q['coverage']>=.5)
                    other.append(dict(q,geom=geom,old_center=q.get('old_center',q['success']),success=ok,strict=int(ok and not q['soft'])))
                paired(ci,'3_'+group,name+'-'+label,v,other,fields if not single else fields.replace('pass3/success',''))
                if not single:
                    paired(ci,'3_'+group,name+'-'+label,distance_by_pocket(v),distance_by_pocket(other),'diversity')
                    out.setdefault(label,{})[name]=generation_stats(other)
                elif label=='M2':
                    # Retrospective II_NN replay uses the same reference-free fields as M25.
                    pool=[r for r in old('3','M2') if r['pipe']=='II' and r['mode']==mode]
                    def rank(r):return (-r['blind_pass'],-r['geom'],r['max_risk'],r['E85'],r['cut'],r['seed'])
                    picks=[min([r for r in pool if r['id']==k],key=rank) for k in panels()['LNR']]
                    if mode=='A3Pep':check(all(r['best3'] for r in picks),'M2 A3 archive')
                    out['M2'][name]=generation_stats(picks,True)
                    paired(ci,'3_'+group,name+'-M2selected',[dict(r,seed=0) for r in v],
                           [dict(r,seed=0) for r in picks],fields.replace('pass3/success',''))
            native=[dict(r,Score=r['NativeScore'],Min=r['NativeMin']) for r in v]
            paired(ci,'3_'+group,name+'-native',v,native,'Score Min')
        out[group]={label:generation_stats(v,label.startswith('Best3')) for label,v in by.items()}
        for label,v in by.items():
            paired(ci,'3_'+group,label+'-old_center',v,[dict(r,success=r['old_center']) for r in v],'success')
    return out

def write_case(group,index,sm,pep):
    k=pep['id']
    folder=W/'vina_pep'/k
    f=R/'cases'/f'{group}_{index}.sdf'
    f.parent.mkdir(exist_ok=True)
    prot=f.with_suffix('.pdb')
    txt=(folder/'reference.pdb').read_text()
    write(prot,'\n'.join(l.rstrip() for l in txt.splitlines())+'\n')
    cfg=read(folder/'score_plan.json')
    coords=[]
    with Chem.SDWriter(str(f)) as writer:
        writer.SetForceV3000(True)
        for kind,r in [('SM',sm),('PEP',pep)]:
            mol=molecule(r['file'])
            coords.append(mol.GetConformer().GetPositions().copy())
            mol.SetProp('_Name',f"M25 {kind} {k} {pep['seed']}")
            for label,item in dict(pocket=k,seed=r['seed'],frame='source world, raw, unaligned',receptor=prot.name,
                    center=cfg['center'],box=cfg['size'],sequence=r.get('seq',''),pipeline=r.get('pipe','C'),
                    pass_raw=r['success'],Score=r.get('Score'),Min=r.get('Min'),E85=r.get('E85')).items():
                mol.SetProp(label,str(item))
            writer.write(mol)
    write(f,'\n'.join(v.rstrip() for v in f.read_text().splitlines())+'\n')
    check_mols=list(Chem.SDMolSupplier(str(f),sanitize=False,removeHs=False))
    err=max(float(np.linalg.norm(x-m.GetConformer().GetPositions(),axis=1).max()) for x,m in zip(coords,check_mols,strict=True))
    check(err<1e-4,'SDF roundtrip')
    return dict(pocket=k,seed=sm['seed'],file=str(f.relative_to(R)),protein=str(prot.relative_to(R)),max_error_A=err)

def cross(rows,peptide,win,ci,export):
    result={};examples=[]
    a=list(dict.fromkeys(j['pocket'] for j in jobs()))[:10]
    for group,keys,seeds in [('LNR',panels()['LNR'][:10],PEP_SEEDS),('SM',a,SM_SEEDS)]:
        x={key(r):r for r in rows if r['pocket'] in keys and r['panel']!='A' and r['mode']=='A3'}
        y={key(r):r for r in peptide if r['id'] in keys and r['pipe']+'_'+r['mode']==win}
        check(set(x)==set(y)==set(itertools.product(keys,seeds)),'panel 4 pairs')
        used=set()
        for k,sd in itertools.product(keys,seeds):
            r=x[k,sd];q=y[k,sd]
            if r['success'] and k not in used and len(used)<3:
                used.add(k)
                examples.append(write_case(group,len(used),r,q))
            for mod,obj in [('SM',r),('pep',q)]:
                export.append(dict(panel='4',group=group,pocket=k,seed=sd,modality=mod,success=obj['success'],
                            soft=obj.get('soft',obj.get('soft75')),Score=obj.get('Score'),Min=obj.get('Min'),
                            coverage=obj.get('coverage'),receptor_fraction=obj.get('receptor_fraction')))
        check(len(used)==3,'fewer than three paired cases')
        fields='coverage receptor_fraction Score Min'
        common=[k for k in x if x[k]['success']]
        entry=result[group]=dict(slots=30,paired_available=len(common),
               SM=dict(pass_rate=avg(z['success'] for z in x.values()),soft=avg(z.get('soft75') for z in x.values()),
                   **means(x.values(),fields)),
               PEP=means(y.values(),fields+' success soft'),
               SM_matched=means([x[k] for k in common],fields+' soft75'),
               PEP_matched=means([y[k] for k in common],fields+' soft'))
        paired(ci,'4_'+group,'peptide-SM',list(y.values()),[dict(r,soft=r.get('soft75')) for r in x.values()],fields+' soft success')
    return result,examples

def main():
    lock=locked()
    sc=read('SCORING.json')
    fixed(W/'scored.json',sc['rows'])
    fixed(R/'GENERATION_LOCK.json',sc['generation_lock'])
    win=read('GENERATION_LOCK.json')['winner']
    data=read(W/'scored.json')
    scores=data['sm'];pep=data['pep']
    ci=[];rows=[]
    a=small(scores,ci,rows)
    b=dock(ci,rows)
    c=inverse(lock['winner']['pep']['threshold'],ci,rows)
    d=generation(pep,ci,rows)
    e,examples=cross(scores,pep,win,ci,rows)
    stats=dict(weight=lock['sha256'],selection=lock['winner'],bag_validation=read('VAL_BAG.json'),editor_step=lock['step'],base=lock['init'],frozen_unchanged=lock['frozen_unchanged'],small=a,docking=b,
        inverse=c,M2_inverse=read(sealed(M2ROOT,'SUMMARY_M2.json'))['inverse']['LNR'],M1_inverse=read(sealed(M1_ROOT,'SUMMARY_M1.json'))['inverse']['LNR'],generation=d,cross=e,case_files=examples,chosen_for_cross=win,
        bootstrap=dict(n=BOOT,seed=CI_SEED,unit='whole complex with all seeds, both arms valid on conditional metrics'),
        scoring=sc)
    write('SUMMARY_M25.json',stats)
    write('SLOTS_M25.jsonl',''.join(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n' for v in rows))
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=ci[0],lineterminator='\n')
    writer.writeheader();writer.writerows(ci)
    write('PAIRED_CI.csv',buf.getvalue())
    status('STATISTICS',rows=len(rows),comparisons=len(ci),cases=len(examples))
if __name__=='__main__':guard(main)
