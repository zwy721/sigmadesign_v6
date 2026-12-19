"""Repeated-panel paired estimates and promotion decision. Runs only after all slot outcomes."""
from common_b import A,R,SEAL,manifest,sealed,sha,read,write,state,execute
from itertools import combinations
import json
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
import numpy as np
from metrics_b import draw_counts

FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
BINARY=['first_ok','backend','connected','physical','bare_success','valid_final','success','strict']
CHEM=['molecule_novel','scaffold_novel','MW','QED','SA','Tanimoto']
SCORE=['before','after']
def rows(root,name):
    with (root/name).open() as f:
        return [json.loads(line) for line in f]

def summarize(arr,n,p):
    if arr is None or not n:
        return dict(n=0,pockets=0,value=None,ci95=None,valid_replicates=0,reason='no comparable observations')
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

def panel_rows(root,plan,doc):
    jobs=rows(root,'TASKS.jsonl')
    assert len(jobs)==360
    order=[(p,s,arm) for p in plan for s in doc['seeds'] for arm in doc['sampler']['groups']]
    assert [(r['pocket'],r['seed'],r['method']) for r in jobs]==order
    assert all(i==r['slot'] for i,r in enumerate(jobs))
    mol={m['slot']:m for m in rows(root,'MOLECULES.jsonl') if m['kind']=='full' and m['passed']}
    assert set(mol)=={r['slot'] for r in jobs if r['output']['success']}
    score=read(root/'SCORING.json')
    assert score['status'] in ('COMPLETED','PARTIAL')
    by_score=read(root/'scoring/pairs.json')
    details=read(root/'DENOVO_30_RESULTS.json')['groups']['all']['metrics']
    hs=sorted(plan)
    vectors={};summary={}
    for arm in doc['sampler']['groups']:
        picked=[x for x in jobs if x['method']==arm]
        slots={x['slot']:(x['pocket'],x['seed']) for x in picked}
        assert len(slots)==90 and len(set(slots.values()))==90
        vectors[arm]=v={}
        ref=details[arm]
        for k in BINARY:
            v[k]={slots[x['slot']]:int(x['first_ok'] if k=='first_ok' else x['output'][k]) for x in picked}
            assert sum(v[k].values())==ref['counts'][k]
        for k in ('success','strict'):
            v[k+'_pass3']={(h,None):max(v[k][h,s] for s in doc['seeds']) for h in hs}
            assert sum(v[k+'_pass3'].values())==ref['pass3'][k]
        info={key:mol[i]['metrics'] for i,key in slots.items() if i in mol}
        for k in CHEM:v[k]={key:m[k] for key,m in info.items() if m.get(k) is not None}
        full,n,p,v['within_pocket_diversity']=diversity(info,hs)
        for st in SCORE:
            for metric in ('full','bare','change','native'):
                v[st+'_'+metric]={}
            v[st+'_added_only']={}
        for pair in by_score.get(arm,[]):
            key=slots[pair['slot']]
            assert key[0]==pair['pocket'] and v['success'][key]
            for st in SCORE:
                for which in ('full','bare','change','native'):
                    if pair[st][which] is not None:
                        v[st+'_'+which][key]=pair[st][which]
                if pair['added']:v[st+'_added_only'][key]=pair[st]['change']
                assert abs(pair[st]['change']-(pair[st]['full']-pair[st]['bare']))<1.e-9
        summary[arm]={k:observed(x,hs) for k,x in v.items()}
        vectors[arm]['diversity_global']=(full,n,p)
        summary[arm]['diversity_global']=summarize(full,n,p)
        raw=ref['molecules']['full']['passed']
        if raw['n']:
            for k in CHEM+['within_pocket_diversity','diversity_global']:
                val=raw['diversity'] if k=='diversity_global' else raw[k] if k=='within_pocket_diversity' else raw['means'][k]
                point=summary[arm][k]['value']
                assert val==point or abs(val-point)<1.e-7,(k,val,point)
        for st in SCORE:
            for k in ('full','bare','change','native'):
                val=score['by_method'][arm]['paired'][st][k]['mean']
                point=summary[arm][st+'_'+k]['value']
                assert val==point or abs(val-point)<1.e-7,(st,k,val,point)
        for k in ('new_protein','new_intra'):
            assert ref['contacts']['final_contacts']['pair_or_angle_counts'][k]==0
    return vectors,summary,score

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

def run():
    doc=sealed()
    assert (R/'logs/score4.exit').read_text().strip()=='0'
    for n,h in doc['test_locked'].items():assert sha(A/n)==manifest()[n]==h,n
    plan=read('TEST_TASKS.json')['pockets']
    assert len(set(plan))==30
    hs=sorted(plan);arms=doc['sampler']['groups']
    va,sa,original=panel_rows(A,plan,doc)
    vb,sb,current=panel_rows(R,plan,doc)
    assert current['settings']==original['settings']==doc['scoring']
    common=sorted(current['targets'].keys()&original['targets'].keys())
    assert all(current['targets'][h]==original['targets'][h] for h in common)
    across={k:compare(vb[k],va[k],hs) for k in arms}
    within={a+'_minus_'+b:compare(vb[a],vb[b],hs) for a,b in combinations(arms,2)}
    real=arms[0]
    nll=read('TEST_B_POCKET_ABLATION.json')['results']['double_unseen']['paired_recipes'][doc['recipe']+'_minus_Proposer_B']['Real']['macro']
    margins=across[real]['difference_in_means']
    criteria=read('CONFIG.json')['promotion']
    def positive(z):return bool(z['ci95'] and z['ci95'][0]>0.)
    vina=margins['after_full']['value']
    win=dict(lower_double_unseen_nll=nll['value']<0,
             higher_scaffold=positive(margins['scaffold_novel']),
             higher_diversity=positive(margins['within_pocket_diversity']),
             adequate_success=sb[real]['success']['value']>=criteria['complete_min'],
             adequate_vina=vina is not None and vina<=criteria['optimized_deterioration_max'])
    output=dict(
      repeated_test=True,scope='same 30 test_dev pockets, same 3 seeds, second use. Not an independent benchmark.',
      sign='new minus historical or first minus second. Vina change is full minus bare, negative favorable.',
      unit='PCG64(642011), 2000 shared pocket bootstrap replicates, keep all seed rows. Two-sided percentile 95% CI.',
      difference_in_means='All passing observations per arm, recompute denominators and diversity in each replicate.',
      common_pairs='Same target and seed with usable outcomes on both sides. Pass@3 and within-pocket diversity match by target.',
      score_coverage_targets=len(common),selected=doc['recipe'],old=sa,new=sb,vs_v6_4a=across,within_v6_4b=within,
      selection_sha=sha(R/(SEAL+'.json')),double_unseen_delta=nll,gates=criteria,met=win,promote=all(win.values()))
    write('PAIRED_30.json',output)
    state('4-paired','完成配对统计、条件分母复核和晋级门槛判定')
if __name__=='__main__':execute('4-paired',run)
