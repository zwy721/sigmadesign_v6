"""CPU evidence from completed records, without another forward pass or docking call."""
from base7 import *
import numpy as np

def verify():
    require(done(2) and read('FROZEN_AFTER.json')['stage']=='3-GPU','GPU incomplete')
    s1,s2=(lines(R/f'STAGE{i}_VAL.jsonl') for i in (1,2))
    require(s2[0]['static']==min(s1,key=lambda r:r['score'])['static'],'static replay')
    for i,seq,model in [(1,s1,S1),(2,s2,S2)]:
        v=min(seq,key=lambda r:r['score'])
        require(sha(model)==v['best_sha']==read(f'STAGE{i}_DONE.json')['best_sha'],'selection')
    dag=read('STAGE2_DAGGER_AUDIT.json')
    fixed=read('FIXED_IDS.json')
    require(sha(BIG/'dagger_states.pt')==dag['sha256'] and len(set(fixed['dagger']))==1000,'cache')
    require(not set(dag['hard_ids']).intersection(dag['success_ids']) and set(dag['hard_ids']+dag['success_ids'])<=set(fixed['dagger']),'balanced train only')
    require(len(dag['proxy_ids'])==128 and set(dag['proxy_ids']).isdisjoint(fixed['static']),'proxy split')
    tasks=lines(R/'TASKS.jsonl')
    groups=[[v for v in tasks if v['arm']==arm] for arm in ARMS]
    audit=dict(sha=sha(R/'TASKS.jsonl'),static_best_replayed=True,trajectories={},comparison={},validation_proxy_original=dag['proxy_ids']==fixed['proxy'])
    old={v['slot']:v for v in lines(locked(OLD,'STAGE1.jsonl')) if v['arm']==BACK}
    with gzip.open(R/'SCORE_DETAILS.jsonl.gz','rt') as f:scores=list(map(json.loads,f))
    db={(v['arm'],v['slot'],v['kind']):v for v in scores}
    require(len(db)==len(scores)==540 and len(tasks)==270,'coverage')
    trace={}
    for arm,group in zip(ARMS,groups):
        require(len(group)==90 and len({x['pocket'] for x in group})==30,'roster')
        trace[arm]={}
        counts=collections.Counter()
        for idx,r in enumerate(group):
            slot=r['slot']
            b=old[slot]
            require(slot==idx*4 and r['seed']==PANEL[idx%3] and all(b[k]==r[k] for k in ('seed','pocket','streams','bag','input_sha','prior_sha')),'historical pairing')
            y=r['output']
            raw=y['raw']
            t=read(BIG/'paired'/arm/str(slot)/'M2_OPEN_BASE.json')
            require(t['row']==raw and t['steps'][0]['pre']==r['prior_sha'],'trajectory check')
            trace[arm][slot]=t
            counts['main_success']+=raw['success']
            counts['rescued']+=int(not raw['success'] and y['success'])
            counts['lost_after_main']+=int(raw['success'] and not y['success'])
            for key in ['success','strict','connected','physical']:counts[key]+=y[key]
            for kind in ('bare','full'):
                s=db[arm,slot,kind]
                if kind in r['files']:
                    require(s['status']=='OK' and np.isfinite([s['Score'],s['Min']]).all(),'score completeness')
                    counts[kind+'_scored']+=1
                else:
                    require(s['status']=='NA' and not y['connected'],'NA audit')
            if arm==ARMS[0]:
                require(y['success']==b['output']['success'] and all(y[k]==b['output'][k] for k in ('strict','physical','connected','adopt')),'base replay')
        audit['trajectories'][arm]=counts
    audit['base_max_A']=max(q for r in groups[0] for q in r['A3_max_abs_A'].values())
    audit['base_molecules_compared']=sum(len(r['A3_max_abs_A']) for r in groups[0])
    scored=[v for v in scores if v['arm']==ARMS[0] and v['kind']=='full' and old[v['slot']]['output']['success']]
    ref=historical(OLD,'STAGE1_SELECTION.json')['stage1'][BACK]
    require(len(scored)==ref['n'] and all(abs(np.mean([v[k] for v in scored])-ref[k])<1e-10 for k in ('Score','Min')),'baseline Vina means')
    audit['baseline_vina_matches']=True
    rng=np.random.default_rng(642011)
    idx=rng.integers(30,size=(2000,30))
    ci=list(csv.DictReader((R/'PAIRED_CI.csv').open()))
    for i,j in itertools.combinations(range(3),2):
        left,right=ARMS[i],ARMS[j]
        c=collections.Counter()
        changes=[]
        for u,v in zip(groups[i],groups[j],strict=True):
            k=u['slot']
            a,b=trace[left][k],trace[right][k]
            f,g=a['decisions']['0']['graph'],b['decisions']['0']['graph']
            c['k0_different_edges']+=int(f.keys()!=g.keys())
            c['k0_same_edges_different_directions']+=int(f.keys()==g.keys() and f!=g)
            c['first_pose_different']+=int(a['steps'][0]['post']!=b['steps'][0]['post'])
            c['terminal_edges_different']+=int(a['decisions']['17']['graph'].keys()!=b['decisions']['17']['graph'].keys())
            change=v['output']['success']-u['output']['success']
            c['lost']+=int(change<0)
            c['gained']+=int(change>0)
            changes.append(change)
        independent=np.asarray(changes).reshape(30,3)[idx].mean((1,2))
        check=next(q for q in ci if q['reference']==left and q['arm']==right and q['metric']=='success')
        require(np.allclose(np.quantile(independent,[.025,.975]),[float(check[k]) for k in ('diff_low','diff_high')],atol=1e-12,rtol=0),'paired CI recomputation')
        audit['comparison'][right+' vs '+left]=c
    audit['independent_pass_bootstrap']=True
    write('FINAL_AUDIT.json',audit)
    return audit
if __name__=='__main__':print(verify())
