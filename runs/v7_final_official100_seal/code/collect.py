"""Locked structure to full 8,000-slot ledger. Scoring is read-only here."""
from plan_cpu import *
import io
from functools import lru_cache
from collections import defaultdict
FEATURES='smiles smiles_2d heavy MW QED SA SA_norm LogP Lipinski Lipinski_le1 HBD HBA molecule_novel scaffold_novel undefined_stereo'.split()
def properties():
    training=[set(),set()]
    for name in ('train.csv.gz','geom_train_tokens.csv.gz'):
        with gzip.open(checked(A,name),'rt') as f:
            for x in csv.DictReader(f):
                training[0].add(x['inchi14']);training[1].add(x['scaffold'])
    union=read(checked(FIVE,'VINA_INPUTS.json'))['training_union']
    require(list(map(len,training))==[union['inchi14'],union['murcko']],'training union')
    return training,union
def localchecks():
    if (BIG/'joined.json').exists():return
    state('2c','逐分子药化、新颖度和局部优化后立体与几何复核')
    pk,boxes0=setup()
    lock,old,active,cores,registry,prior,bare,lookup,jobs=inputs()
    plan=read('PLAN.json')
    require(plan['jobs']=={h:[i,t,k,a] for h,(i,t,m,k,a) in jobs.items()},'locked mapping')
    training,uni=properties()
    import vocab4,witness_b
    vocab4.R=A;sol=witness_b.Solver()
    history={prior[q['method'],q['slot'],'full']:q['values'] for q in lines(checked(O,'MOLECULES.jsonl')) if q['method']!='native' and q['kind']=='full'}
    for q in lines(checked(B2,'SCORED.jsonl.gz')):
        if q['policy']!=ACTIVE:continue
        h=lookup[lock['index']['Active'][q['slot']],'ArmA_D0']
        require(all(registry[h][k]==q[k] for k in MODES),'Active full parity')
        history[h]=q['properties']
    test,ref=native_table()
    props={}
    def chemistry(h,m):
        if h not in props:
            d=chem(m,training)[0]
            props[h]={k:d[k] for k in FEATURES}
            if h in history:
                require(all(history[h][k]==d[k] for k in FEATURES),'historical chemistry '+h)
        return props[h]
    records=[];seen=set();bare_sources=Counter()
    with Chem.SDWriter(io.StringIO()) as wr:
        for panel,variants in [('Base',['Base']),*DESIGN.items()]:
            for j in range(1000):
                i=j//10
                key=lock['index'][panel][j] if panel!='Base' else None
                edited=bool(key and key[0]=='e')
                r=old['Base',j] if panel=='Base' else (active[j]['edit'] if edited else old[BASE,j])
                y=r['output'];g=r['geometry']
                success=bool(y['success'])
                if panel!='Base':require(success==bool(key),'failure retention')
                task=r
                if edited:
                    selected=read(EDIT/'edit'/str(j)/(r['selected']+'.json'))['row']
                    task=dict(r,id=i,output=dict(y,adopt=0,raw=selected))
                if success:
                    bh=exact(i,obj(r['files']['bare'],EDIT)) if edited else prior['Base' if panel=='Base' else BASE,j,'bare']
                    bq=bare.get(bh) or registry.get(bh)
                    bs='ID24' if i==24 else 'bare' if bh in bare else 'exact_full' if bh in registry else 'not_archived'
                    bare_sources[panel+'.'+bs]+=1
                for name in variants:
                    a='Base' if panel=='Base' else panel+'/'+name
                    z=y if panel=='Base' or not success else lock['records'][key][name]
                    ok=int(success and z['success'])
                    row=dict(arm=a,id=i,slot=j,seed=r['seed'],edited=int(edited),key=key,connected=y['connected'],physical=y['physical'],
                             success=ok,strict=int(ok and z['strict']),failure='' if ok else '|'.join(y['failure']) or 'decoration')
                    require((a,j) not in seen,'duplicate');seen.add((a,j))
                    records.append(row)
                    if not ok:continue
                    full=g['full'] if panel=='Base' else z['geometry']
                    extra=full['pairs75']-g['bare']['pairs75']
                    require(extra>=0 and (panel=='Base' or extra==z['post']['pairs']),'added soft pairs')
                    row.update(full,added=z['added'],clash75=int(full['pairs75']>0),extra_pairs=extra,new_clash=int(extra>0),
                               bare_pairs=g['bare']['pairs75'],bare_sha=bh,bare_source=bs,bare_score=bq['score'] if bq else None,bare_min=bq['min'] if bq else None)
                    if panel=='Base':
                        h=prior['Base',j,'full']
                        m=obj(r['files']['full'],EXT/'R1_CD_Reg')
                    else:
                        h=lookup[key,name];m=obj(z['full'])
                    row.update(exact_sha=h,**chemistry(h,m))
                    row.update({k:None for k in [*MODES,'optimized_valid','optimized_geometry','unchanged_stereo']})
                    if i==24:
                        row.update(origin='ID24_NA')
                        continue
                    if h in registry:q=registry[h]
                    else:
                        idx,tag,src,_,_=jobs[h]
                        require(i==idx,'id mismatch')
                        if h in bare:
                            q=bare[h]
                            require(q['score'] is not None and q['min'] is not None,'partial cache')
                            row['origin']='bare_local+new_dock'
                        else:
                            loc=read(OUT/f'P{i:03}'/(tag+'.local.json'))
                            q=dict(tag=tag,score=None,min=None)
                            if loc['status']=='OK':
                                recheck_opt(q,loc,src,m,pk[r['pocket']],task,sol,wr)
                            else:row['local_reason']=loc.get('reason')
                            row['origin']='new'
                        row['dock_tag']=tag
                    if h in registry:
                        row.update(origin=q['origin'],dock=q['dock'])
                    for k in ('score','min','optimized_valid','unchanged_stereo'):
                        if q.get(k) is not None:row[k]=int(q[k]) if isinstance(q[k],bool) else q[k]
                    if q.get('optimized_check'):
                        row['optimized_geometry']=int(q['optimized_check']['pass_geometry'])
                        require(row['optimized_valid']==int(row['optimized_geometry'] and row['unchanged_stereo']),'post-Min gate')
    require(len(seen)==8000,'all arms')
    write(BIG/'joined.json',dict(rows=records,training_union=uni,local_structures=len(props),bare_sources=bare_sources))
    state('2c','8000 条记录已核对，所有未通过槽保留')
def csvout(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def finalize():
    lock=sealed()
    require(sha(R/'PLAN.json')==read('DONE_DOCK.json')['plan'],'dock receipt')
    plan=read('PLAN.json');report=read(BIG/'joined.json')
    rows=report.pop('rows')
    detail={};byarm=defaultdict(Counter)
    for h,(i,t,k,a) in plan['jobs'].items():
        local,dock=results(OUT,i,t)
        detail[t]=dict(dock=dock.get('dock'),key=h,local_sha=sha(OUT/f'P{i:03}'/(t+'.local.json')),dock_sha=sha(OUT/f'P{i:03}'/(t+'.dock.json')))
    aliases={r['exact_sha']:r for r in rows if r.get('origin')=='new' and r.get('score') is not None}
    # Full-only requests can coincide exactly with a precursor. Keep these separate from historical coverage.
    match=set()
    for r in rows:
        cnt=byarm[r['arm']]
        cnt['slots']+=1
        if not r['success']:continue
        if r['bare_source']=='not_archived' and r['bare_sha'] in aliases:
            v=aliases[r['bare_sha']]
            require(r['id']==v['id'],'same receptor')
            r.update(alias_full_tag=v['dock_tag'],alias_full_score=v['score'],alias_full_min=v['min'])
            match.add(r['slot'])
        if 'dock_tag' in r:
            v=detail[r['dock_tag']]
            require(v['key']==r['exact_sha'],'dock identity')
            r['dock']=v['dock']
        cnt[r['origin']]+=1
        for k in MODES:
            if r['id']==24:require(r[k] is None,'NA')
            if r[k] is not None:
                require(math.isfinite(r[k]),'nonfinite scoring');cnt[k]+=1
    require(len(byarm)==8 and all(x['slots']==1000 for x in byarm.values()),'denominators')
    csvout(R/'SCORES.csv',rows)
    write(BIG/'records.json',rows)
    write('SCORING.json',dict(report,counts=byarm,postlock_bare_matches=len(match),protocol=read('CONFIG.json')['vina'],control_sha=sha(R/'CONTROL.json'),
         exact='ID, stereo, graph and unrounded world XYZ, independent of order',new_local=plan['new_unique']-plan['overlap_bare'],
         new_dock=plan['new_unique'],local_reused_bare=plan['overlap_bare'],unique_historical_full=plan['reused_unique'],
         raw_worker_sha=digest(detail),done=read('DONE_DOCK.json'),decisions=sha(R/'DECISION_LOCK.json'),
         file=sha(R/'SCORES.csv'),valid_receptors=99,boxes=sha(O/'VINA_INPUTS.json'),archives={p.name:sha(p) for p in [O/'VINA_DETAILS.jsonl.gz',B2/'NEW_DETAILS.jsonl.gz',B2/'SCORED.jsonl.gz']}))
    write('DONE_2.json',dict(scores=sha(R/'SCORING.json'),records=sha(BIG/'records.json'),time=now()))
    state('2','评分及 8 组完整分母账本已封存')
if __name__=='__main__':protect('2c',localchecks if sys.argv[1:]!=['finish'] else finalize)
