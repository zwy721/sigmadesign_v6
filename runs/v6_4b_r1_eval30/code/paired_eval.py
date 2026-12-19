"""Resample target pockets jointly. Adapted from the archived paired_b.py helper.
No inference or fitting. Fixed marginal denominators for planned endpoints.
"""
from fixed_eval import A,U,R,GROUPS,SEEDS,read,oldread,sha,SEAL,sealed,write,execute,state,snapshot,upgrade
from collections import Counter
import gzip,csv
from itertools import combinations
import json
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
import numpy as np
from functools import lru_cache

@lru_cache(None)
def draw_counts(n):
    rng=np.random.default_rng(642011)
    ids=rng.integers(0,n,(2000,n),dtype=np.int32)
    return np.stack([np.bincount(i,minlength=n) for i in ids]).astype('f8')

FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
BINARY=['first_ok','backend','connected','physical','bare_success','valid_final','success','strict']
CHEM=['molecule_novel','scaffold_novel','MW','QED','SA','Tanimoto']
SCORE=['before','after']
def rows(root,name):
    with (root/name).open() as f:
        return [json.loads(line) for line in f]

def summarize(arr,n,p):
    if arr is None or not n:
        return dict(n=0,pockets=0,value=None,ci95=None,valid_replicates=0,reason='no comparable observations or insufficient pairs')
    point,draws=arr
    ok=[float(x) for x in draws if x is not None]
    assert np.isfinite(ok).all() and np.isfinite(point)
    return dict(n=int(n),pockets=int(p),value=float(point),ci95=np.percentile(ok,[2.5,97.5]).tolist() if ok else None,
                valid_replicates=len(ok))

def effect(x,y):
    if x is None or y is None:return None
    return (x[0]-y[0],[a-b if a is not None and b is not None else None for a,b in zip(x[1],y[1],strict=True)])

def fractions(num,den):
    if den[0]==0:return None
    valid=den>0
    vals=np.divide(num,den,out=np.zeros_like(num,dtype='f8'),where=valid)
    assert np.isfinite(vals).all()
    return vals[0],[float(k) if good else None for k,good in zip(vals[1:],valid[1:],strict=True)]

def clustered(items,hs):
    # Every key is (target pocket identifier, seed). One record per shared
    # seed, or one per pocket under the key (h,None) for Pass@3 and diversity.
    ids={h:j for j,h in enumerate(hs)}
    sums=np.zeros((len(hs),2))
    for (h,_),value in items.items():
        if value is not None:sums[ids[h]]+=[float(value),1.]
    vals=np.vstack((sums.sum(0),draw_counts(len(hs))@sums))
    return fractions(vals[:,0],vals[:,1]),int(vals[0,1]),int(np.count_nonzero(sums[:,1]))

def observed(items,hs):
    return summarize(*clustered(items,hs))

def matching(x,y,hs):
    keys=x.keys()&y.keys()
    return observed({k:x[k]-y[k] for k in sorted(keys) if x[k] is not None and y[k] is not None},hs)

def diversity(info,hs):
    # All ordered pairs, except a molecule paired with itself. Identical
    # repeated clusters contribute zero distances for identical copies.
    fp=[FP.GetFingerprint(Chem.MolFromSmiles(m['smiles'])) for m in info.values()]
    if len(fp)<2:return None,len(fp),len(set(h for h,s in info)),{}
    host=[h for h,s in info]
    assign=np.array([[float(h==g) for g in hs] for h in host]).reshape(len(fp),len(hs))
    counts=assign.sum(0)
    d=np.zeros((len(fp),len(fp)))
    for i,f in enumerate(fp):
        d[i,:i]=1.-np.asarray(DataStructs.BulkTanimotoSimilarity(f,fp[:i]))
    total=assign.T@(d+d.T)@assign
    w=np.vstack([np.ones(len(hs)),draw_counts(len(hs))])
    n=w@counts
    full=fractions(((w@total)*w).sum(1),n*(n-1))
    within={(h,None):total[i,i]/(counts[i]*(counts[i]-1)) for i,h in enumerate(hs) if counts[i]>1}
    return full,len(fp),int(sum(counts>0)),within

def compare(x,y,hs):
    marginal={};paired={}
    for k in x:
        if k=='diversity_global':
            a,na,pa=x[k];b,nb,pb=y[k]
        else:
            a,na,pa=clustered(x[k],hs)
            b,nb,pb=clustered(y[k],hs)
            paired[k]=matching(x[k],y[k],hs)
        z=summarize(effect(a,b),min(na,nb),min(pa,pb))
        z.pop('n');z.pop('pockets')
        z.update(left_n=na,right_n=nb,left_pockets=pa,right_pockets=pb)
        marginal[k]=z
    return dict(difference_in_means=marginal,common_pairs=paired)


STRATA=('all','proposer_double_unseen')
def assert_same(x,y):
    assert x==y or (x is not None and y is not None and abs(x-y)<1.e-9),(x,y)

def members():
    plan=oldread('TEST_REFERENCES.json')
    known=set()
    for name in ['train_tokens','geom_train_tokens']:
        with gzip.open(A/(name+'.csv.gz'),'rt') as f:
            known.update(row['scaffold'] for row in csv.DictReader(f))
    both=[r['pocket'] for r in plan if r['scaffold'] not in known]
    all_=[r['pocket'] for r in plan]
    assert len(both)==9 and len(set(all_))==30
    return dict(all=sorted(all_),proposer_double_unseen=sorted(both))

def panel_input(root):
    plan=oldread('TEST_TASKS.json')['slots']
    jobs=rows(root,'TASKS.jsonl')
    assert len(jobs)==len(plan)==360
    for i,(row,r) in enumerate(zip(jobs,plan,strict=True)):
        assert {k:row[k] for k in r}==r and row['slot']==i and row['backend_target']==r['pocket']
        assert row['accepted']==bool(row['output']['backend'])
    mol=rows(root,'MOLECULES.jsonl')
    full={v['slot']:v['metrics'] for v in mol if v['kind']=='full' and v['passed']}
    bare={v['slot']:v['metrics'] for v in mol if v['kind']=='bare' and v['passed']}
    assert set(full)=={i for i,t in enumerate(jobs) if t['output']['success']}
    assert set(bare)=={i for i,t in enumerate(jobs) if t['output']['bare_success']}
    assert set(full)<=set(bare)
    score=read(root/'SCORING.json')
    assert score['status'] in ('COMPLETED','PARTIAL')
    detailed=read(root/'scoring/details.json')
    ok={(x['slot'],x['kind']):x for x in detailed if x['status']=='OK' and x['kind']!='native'}
    native={x['pocket']:x for x in detailed if x['status']=='OK' and x['kind']=='native'}
    assert len(ok)+len(native)==score['n'] and len(detailed)==score['attempted']
    targets={t['pocket'] for t in jobs if t['output']['success']}
    assert set(t['pocket'] for t in detailed if t['kind']=='native')==targets
    assert {(i,k) for i in full for k in ('bare','full')}=={(x['slot'],x['kind']) for x in detailed if x['kind']!='native'}
    pairs=read(root/'scoring/pairs.json')
    for arm,rr in pairs.items():
        for x in rr:
            i=x['slot']
            assert i in full and x['pocket']==jobs[i]['pocket'] and jobs[i]['method']==arm
            assert x['added']==jobs[i]['output']['added']
            for st in SCORE:
                for t in ('full','bare'):
                    assert x[st][t]==ok[i,t][st][0]
                assert_same(x[st]['change'],x[st]['full']-x[st]['bare'])
                if x['pocket'] in native:
                    assert x[st]['native']==native[x['pocket']][st][0]
                    assert_same(x[st]['vs_native'],x[st]['full']-x[st]['native'])
    return dict(jobs=jobs,full=full,bare=bare,score=score,pairs=pairs,details=ok,native=native,
        results=read(root/'DENOVO_30_RESULTS.json'),reference=read(root/'REFERENCE_RESULTS.json'))

def extract(data,subset,hs):
    agg=data['results']['groups'][subset]
    assert agg['n']==len(hs)
    with np.load(A/'core_static.npz') as static:heavy=static['heavy'].astype(int).tolist()
    ref={h:data['reference'][h]['bare']['heavy'] for h in hs}
    summary={};vectors={};context={}
    for method in GROUPS:
        metrics=agg['metrics'][method]
        tr=[x for x in data['jobs'] if x['method']==method and x['pocket'] in hs]
        n=len(tr)
        assert n==3*len(hs)==metrics['slots']
        slots={x['slot']:(x['pocket'],x['seed']) for x in tr}
        assert sorted(slots.values())==sorted((h,s) for h in hs for s in SEEDS)
        v=vectors[method]={}
        for k in BINARY+['valid_bare','trigger','adopt','added']:
            v[k]={slots[x['slot']]:int(x['first_ok'] if k=='first_ok' else x['output'][k]) for x in tr}
            assert sum(v[k].values())==metrics['counts'][k]
        for k in ('success','strict','bare_success'):
            v[k+'_pass3']={(h,None):max(v[k][h,s] for s in SEEDS) for h in hs}
            assert sum(v[k+'_pass3'].values())==metrics['pass3'][k]
        v['backend_conditional']={key:v['success'][key] for key,ok in v['backend'].items() if ok}
        v['attempts']={slots[x['slot']]:x['attempts'] for x in tr}
        assert sum(v['attempts'].values())==metrics['proposals']
        contacts={}
        for phase in ['bare_contacts','final_contacts']:
            for k in ['protein','intra','new_protein','new_intra']:
                label=phase+'_'+k
                v[label]={slots[t['slot']]:t['output'][phase][k] for t in tr if phase in t['output']}
                contacts[label]=sum(v[label].values())
                assert contacts[label]==metrics['contacts'][phase]['pair_or_angle_counts'][k]
                if k.startswith('new_'):assert contacts[label]==0
        accepted={}
        for label,attr in [('first','first_bag'),('accepted','bag')]:
            z={slots[x['slot']]:abs(sum(heavy[t] for t in x[attr])-ref[x['pocket']]) for x in tr
               if label=='first' or x['accepted']}
            v['bare_MAE_'+label]=z
            if label=='accepted':accepted=z
        info={slot:data['full'][i] for i,slot in slots.items() if i in data['full']}
        v['bare_MAE_passed']={slot:abs(data['bare'][i]['heavy']-ref[slot[0]]) for i,slot in slots.items() if i in data['full']}
        assert all(accepted[k]==val for k,val in v['bare_MAE_passed'].items())
        assert len(info)==metrics['counts']['success']
        for k in CHEM:
            v[k]={key:x[k] for key,x in info.items() if x.get(k) is not None}
        glob,ng,pg,v['within_pocket_diversity']=diversity(info,hs)
        matched=[t for t in data['pairs'][method] if t['pocket'] in hs]
        for st in SCORE:
            for k in ('full','bare','change','native','vs_native'):
                v[st+'_'+k]={slots[t['slot']]:t[st][k] for t in matched if t[st][k] is not None}
            v[st+'_high_affinity']={k:int(x<0.) for k,x in v[st+'_vs_native'].items()}
            v[st+'_change_added']={slots[t['slot']]:t[st]['change'] for t in matched if t['added']>0}
        v['post_pass_both']={slots[t['slot']]:int(t['post_valid']) for t in matched}
        for which in ['bare','full']:
            other={slots[i]:data['details'][i,which] for i in slots if (i,which) in data['details']}
            v['post_pass_'+which]={k:int(z['optimized_valid']) for k,z in other.items()}
            for part in ('protein','intra'):
                v['post_'+which+'_'+part]={k:z['optimized_check']['contacts'][part] for k,z in other.items()}
        report=summary[method]={k:observed(x,hs) for k,x in v.items()}
        v['diversity_global']=glob,ng,pg
        report['diversity_global']=summarize(glob,ng,pg)
        actual=metrics['molecules']['full']['passed']
        if actual['n']:
            for k in CHEM+['within_pocket_diversity','diversity_global']:
                direct=actual['diversity'] if k=='diversity_global' else actual[k] if k=='within_pocket_diversity' else actual['means'][k]
                assert_same(direct,report[k]['value'])
        assert_same(report['bare_MAE_first']['value'],metrics['bags']['first']['metrics']['heavy_MAE'])
        if subset=='all':
            for st in SCORE:
                for k in ['full','bare','change','native','vs_native']:
                    assert_same(report[st+'_'+k]['value'],data['score']['by_method'][method]['paired'][st][k]['mean'])
        context[method]=dict(counts=metrics['counts'],pass3=metrics['pass3'],contacts=contacts,scored=len(matched),
            vs_native_n=len(v['after_vs_native']),stronger={st:sum(v[st+'_high_affinity'].values()) for st in SCORE},
            post_pass_full=sum(v['post_pass_full'].values()),post_pass_bare=sum(v['post_pass_bare'].values()),
            joint_post_pass=sum(v['post_pass_both'].values()),failures=metrics['failure_slots'],outcomes=metrics['status'],
            added_scored=len(v['after_change_added']),post_contacts={k:sum(d.values()) for k,d in v.items() if k.startswith(('post_full_','post_bare_'))})
    return vectors,summary,context

def reference_check(first,now):
    paired=[];restored=[]
    ref=GROUPS[-1]
    before={t['slot']:t for t in first['pairs'][ref]}
    after={t['slot']:t for t in now['pairs'][ref]}
    for a,b in zip(first['jobs'],now['jobs'],strict=True):
        assert tuple(a[k] for k in ('slot','pocket','seed','method'))==tuple(b[k] for k in ('slot','pocket','seed','method'))
        if a['method']!=ref:continue
        assert a['bag']==b['bag'] and a['attempts']==b['attempts']==1
        i=a['slot'];x=a['output'];y=b['output']
        if x['backend']:
            assert y['backend'] and a['layout_total']==b['layout_total']
            for key in ['input_sha','prior_sha','seeds']:
                assert x[key]==y[key],(i,key)
            same={k:x.get(k)==y.get(k) for k in ('connected','physical','valid_bare','valid_final','selected',
                'bare_success','success','strict','links','added','failure','bare_contacts','final_contacts')}
            output_files={k:a['files'].get(k,{}).get('sha256')==b['files'].get(k,{}).get('sha256') for k in a['files'].keys()|b['files'].keys()}
            scored=i in before and i in after
            paired.append(dict(slot=i,input_prior_seed_match=True,same=same,file_bytes=output_files,
                score_match=all(before[i][st]==after[i][st] for st in SCORE) if scored else None))
        else:
            assert 'budget_exceeded' in x['failure']
            restored.append(dict(slot=i,pocket=b['pocket'],seed=b['seed'],entered=y['backend'],success=y['success'],
                strict=y['strict'],reason=y['failure'],status=y['status']))
    assert len(paired)==75 and len(restored)==15 and len(set(x['pocket'] for x in restored))==5
    return dict(shared=len(paired),same_fields=sum(all(x['same'].values()) for x in paired),
        matching_files=sum(all(x['file_bytes'].values()) for x in paired),compared_files=sum(len(x['file_bytes']) for x in paired),
        identical_files=sum(sum(x['file_bytes'].values()) for x in paired),
        matched_scores=sum(x['score_match'] is True for x in paired),scored=sum(x['score_match'] is not None for x in paired),
        entered=sum(x['entered'] for x in restored),success=sum(x['success'] for x in restored),strict=sum(x['strict'] for x in restored),
        pass3=len(set(x['pocket'] for x in restored if x['success'])),old_budget=restored,common=paired)

def differences(vb,va,hs):
    contrast={m:compare(vb[m],va[m],hs) for m in GROUPS}
    within={l+'_minus_'+r:compare(vb[l],vb[r],hs) for l,r in combinations(GROUPS,2)}
    decisions={}
    for m in GROUPS:
        decisions[m]={}
        for k in ('success','strict','success_pass3','strict_pass3','first_ok','backend'):
            x,y=vb[m][k],va[m][k]
            decisions[m][k]={t:sum((x[key],y[key])==bits for key in x)
                    for t,bits in [('both',(1,1)),('R1_only',(1,0)),('4a_only',(0,1)),('neither',(0,0))]}
    return contrast,within,decisions

def run():
    doc=sealed()
    assert (R/'logs/score4.exit').read_text().strip()=='0'
    state('paired','汇总全部、双未见子集及每个共同口袋和种子，重算配对区间与分母')
    snapshot()
    original=panel_input(A);trial=panel_input(R)
    assert original['reference']==trial['reference']
    a,b=original['score'],trial['score']
    assert a['versions']==b['versions'] and a['settings']==b['settings']==doc['scoring']
    # A target with no passing tasks has no score request, and stays in the
    # planned success denominator. Check all prepared targets against 4a.
    assert b['targets'].keys()<=a['targets'].keys()
    assert all(a['targets'][h]==val for h,val in b['targets'].items())
    assert trial['native'].keys()<=original['native'].keys()
    natives={}
    for h,y in trial['native'].items():
        x=original['native'][h]
        natives[h]=dict(before=y['before'][0],after=y['after'][0],matched=all(x[k]==y[k] for k in SCORE),
            original_geometry=y['raw_check']['pass_geometry'],optimized_geometry=y['optimized_valid'])
    assert all(x['matched'] for x in natives.values())
    rep=reference_check(original,trial)
    assert rep['entered']==read('WITNESS_UPGRADE_TESTS.json')['reference_slots_recovered']
    out=dict(scope=read('CONFIG.json')['scope'],unit='matched target pocket and seed. Pocket bootstrap of all seeds and methods.',
        signs='R1 minus 4a or left minus right. Vina lower is favorable. Change is full minus bare. vs_native is full minus native.',
        n_bootstrap=2000,seed=642011,CI='two-sided paired percentile 95%. Skip only undefined replicates, report valid count.',
        difference_in_means='All observed rows per method. Recompute numerator and denominator and Morgan diversity for each resample.',
        common_pairs='Intersection of matched pocket and seed among eligible outcomes. Within-pocket diversity and Pass@3 are paired by target.',
        high_affinity='fraction of scorable matched full molecules strictly below matched native for each Vina stage',
        heavy='First or accepted multiset mass in heavy atom counts, or observed assembled core heavy atoms in final passes, vs locked native core.',
        model_selection='User-fixed post-hoc diagnostic only. Does not change the failed Stage 3 temperature gate.',
        reference_replay=rep,protocol_sha=sha(R/(SEAL+'.json')),native=natives,panels={})
    for subset,hs in members().items():
        va,sa,ca=extract(original,subset,hs)
        vb,sb,cb=extract(trial,subset,hs)
        contrast,within,table=differences(vb,va,hs)
        crystal={k:observed({(h,None):natives[h][k] for h in hs if h in natives},hs) for k in ['before','after','original_geometry','optimized_geometry']}
        out['panels'][subset]=dict(pockets=hs,n=len(hs),slots=3*len(hs),old=sa,new=sb,old_counts=ca,new_counts=cb,
            vs_4a=contrast,within_R1=within,paired_binary=table,native=crystal)
    all_=out['panels']['all']
    effect=all_['vs_4a'][GROUPS[0]]['difference_in_means']
    # Report the earlier decision margins only as descriptive criteria.
    criteria=read('CONFIG.json')['promotion']
    real=all_['new'][GROUPS[0]]
    indicators=dict(scaffold_novel_ci_lower_positive=effect['scaffold_novel']['ci95'][0]>0,
        within_pocket_diversity_ci_lower_positive=effect['within_pocket_diversity']['ci95'][0]>0,
        full_rate_at_least_83pct=real['success']['value']>=criteria['complete_min'],
        optimized_change_at_most_0_20=effect['after_full']['value']<=criteria['optimized_deterioration_max'])
    out['descriptive_criteria']=indicators
    out['outcome_gate_source']='v6-4b descriptive margins. Historical temperature and eligibility were not recalibrated.'
    write('PAIRED_VS_4A.json',out)
    state('paired','两套面板、共同槽和组内配对统计核验完成。未做额外采样。')
if __name__=='__main__':execute('paired',run)
