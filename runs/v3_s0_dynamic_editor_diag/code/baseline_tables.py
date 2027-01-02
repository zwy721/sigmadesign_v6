from plan import *
import io,math,statistics
import pandas as pd
import numpy as np
from collections import defaultdict
GATES=read('PREREGISTERED_GATES.json')
PANEL=['D1','D2','C2','ALL']
def csvout(name,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    w.writeheader()
    for row in rows:
        w.writerow({k:json.dumps(v,separators=(',',':')) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    write(name+'.csv',s.getvalue())
def mean(x):
    a=[float(v) for v in x if v is not None and np.isfinite(v)]
    return statistics.mean(a) if a else None
def group(r):
    return 'fail_internal' if not int(r.a['success']) else 'ok_pb22_pass' if int(r.a['joint']) else 'ok_pb22_fail'
def index(r):
    return dict(panel=r.panel,slot=r.slot,pocket=r.pocket,seed=r.seed,k=len(r.bag),slot_group=group(r))
def attribution(rows):
    records=[]
    buckets=defaultdict(list)
    for r in rows:
        x=slot(r)
        h=read(TMP/'risks'/(r.key+'.json'))
        check(x['terminal']==r.a['terminal']==h['terminal'],'audit')
        frags=x['fragments']
        for f,risk in zip(frags,h['risk'],strict=True):
            records.append(dict(**index(r),**f,editor_risk=risk,slot_failure=r.a['failure'],PB22=int(r.a['PB22']),
                              **x['stats']))
        leaves=[f for f in frags if f['is_deletable']]
        def has(orphan,local):
            return int(any(f['is_orphan_single']==orphan and (not local or f['single_leaf_localizable']) for f in leaves))
        row=dict(any_deletable=int(bool(leaves)),leaf=has(0,False),orphan=has(1,False),
              local_leaf=has(0,True),local_orphan=has(1,True),single_leaf_localizable=int(any(f['single_leaf_localizable'] for f in leaves)),
              zero_contact_solvent=int(any(f['zero_contact_solvent'] and f['graph_degree']==1 for f in leaves)),**x['stats'])
        failures=set(r.a['failure'].split('|'))-{''}
        failures.update(a[0] for a in x['pb'])
        for p in (r.panel,'ALL'):
            for name in ['all']+sorted(failures):buckets[p,group(r),name].append(row)
    out=[]
    for (p,g,name),items in sorted(buckets.items()):
        q=dict(panel=p,slot_group=g,failure_type=name,n=len(items))
        for k in ['any_deletable','leaf','orphan','single_leaf_localizable','local_leaf','local_orphan','zero_contact_solvent']:
            q[k]=sum(a[k] for a in items)
            q[k+'_frac']=q[k]/len(items)
        for tail in (0,1):
            for k in ('Score','LE','heavy'):
                q[f'{k}_tail{tail}']=mean(a.get(k) for a in items if a['zero_contact_solvent']==tail)
        out.append(q)
    csvout('FRAGMENT_ATTRIBUTION_S0',records)
    csvout('DELETE_ATTRIBUTION_SUMMARY_S0',out)
    return out
def stage2(slots,ports):
    g=GATES['stage2_add']
    s=[x for x in slots if x['panel']=='C2' and x['joint']]
    check(len(s)==g['primary_n'],'primary')
    yes=[a for a in s if a['has_true_subpocket']]
    no=[a for a in s if not a['has_true_subpocket']]
    true=sum(a['True-Subpocket'] for a in s)
    clear=true+sum(a['Solvent-Exposed'] for a in s)
    B=g['go']
    h=B['economic_headroom_any_of']
    deltas={k:mean(a[k] for a in yes)-mean(a[k] for a in no) if yes and no else None for k in ['heavy','k','Score','LE']}
    under=sum(a['heavy']<=24 or a['Score']>-6.5 for a in yes)
    room=(under>=h['min_underoccupied_slot_count'] or bool(no and yes and (deltas['heavy']<=h['max_delta_mean_heavy'] or
         deltas['k']<=h['max_delta_mean_k'] or deltas['Score']>=h['min_delta_mean_vina_score'])))
    coverage=len(yes)/len(s)
    purity=true/clear if clear else 0
    high=len(yes)>=B['min_slot_coverage_count'] and coverage>=B['min_slot_coverage_frac']
    decision='GO' if high and room and purity>=B['min_true_over_all_clear4A_port_frac'] else (
        'CONDITIONAL' if len(yes)>=g['conditional']['slot_coverage_count_low'] and coverage>=g['conditional']['slot_coverage_frac_low'] else 'NO_GO')
    return dict(decision=decision,n=len(s),covered=len(yes),coverage=coverage,true=true,clear=clear,purity=purity,underoccupied=under,headroom=room,delta=deltas)
LABELS=['Blocked','Marginal-3.5to4.0','Solvent-Exposed','True-Subpocket']
def ports(rows):
    items=[]
    slots=[]
    for r in rows:
        if not int(r.a['success']):continue
        s=read(TMP/'ports'/(r.key+'.json'))
        ps=s.pop('ports')
        check(s['terminal']==r.a['terminal'],'probe terminal')
        ct=Counter(x['label'] for x in ps)
        st=slot(r)['stats']
        row=dict(**index(r),**st,joint=int(r.a['joint']),**s)
        slots.append(dict(row,**{k:ct[k] for k in LABELS},has_true_subpocket=int(ct[LABELS[-1]]>0)))
        for x in ps:items.append(dict(row,**x))
    check(len(slots)==198 and sum(x['joint'] for x in slots)==172,'ports counts')
    csvout('OPEN_PORTS_S0',items)
    csvout('OPEN_PORT_SLOTS_S0',slots)
    ports=pd.DataFrame(items)
    frame=pd.DataFrame(slots)
    out=[]
    for p,cohort in itertools.product(PANEL,['internal','PB22']):
        def sub(q):
            if p!='ALL':q=q[q.panel==p]
            if cohort=='PB22':q=q[q.joint==1]
            return q
        s=sub(frame)
        a=sub(ports)
        base=dict(panel=p,cohort=cohort,n=len(s),ports=len(a),slots_with_ports=int((s.template_open_ports>0).sum()),
                  H_sites=int(s.rdkit_open_H_sites.sum()),uncovered_H_sites=int(s.uncovered_H_sites.sum()),
                  slots_uncovered=int(s.has_uncovered_H_site.sum()),decorated=int(a.decorated_in_final.sum()))
        for rad in [2.2,2.,2.5]:
            suffix='' if rad==2.2 else '_R'+str(rad)
            def col(k):return a[k+suffix].to_numpy()
            label=col('label')
            true=label==LABELS[-1]
            clear=col('d_clear_eff')>=4
            check(np.array_equal(clear,(label==LABELS[-2])|true),'class partitions')
            keys=(a.panel+'_'+a.slot.astype(str)).to_numpy()
            def summary(mask,free):
                n=len(set(keys[mask]))
                return dict(true_slots=n,coverage=n/len(s),true_ports=int(mask.sum()),clear_ports=int(free.sum()),
                         purity=float(mask.sum()/free.sum()) if free.any() else None)
            out.append(dict(kind='primary' if not suffix else 'radius',**base,radius=rad,**summary(true,clear),
                            **{k:int((label==k).sum()) for k in LABELS}))
            for dist,u,h in itertools.product([3.5,4.,4.5,5.],[3,5,8],[.35,.4,.5]):
                ok=col('d_clear_eff')>=dist
                hit=ok&(col('free')==1)&(col('probe_within_pocket_guard')==1)&(col('unocc_prot_atoms_5A')>=u)&(col('enclosure_8A')>=h)
                if (dist,u,h)==(4.,5,.4):check(np.array_equal(hit,true),'grid')
                out.append(dict(kind='sensitivity',**base,radius=rad,min_clear=dist,min_unocc=u,min_enclosure=h,**summary(hit,ok)))
        groups=defaultdict(list)
        for t in s.to_dict('records'):
            key=(t['k'],int(t['heavy']//5)*5,math.floor(t['Score']),round(math.floor(t['LE']*20)/20,2))
            groups[key].append(t)
        for (k,heavy,v,le),ts in sorted(groups.items()):
            out.append(dict(kind='cross',panel=p,cohort=cohort,k=k,heavy_lower=heavy,vina_lower=v,LE_lower=le,
              n=len(ts),ports=sum(t['template_open_ports'] for t in ts),true_slots=sum(t['has_true_subpocket'] for t in ts),
              coverage=mean(t['has_true_subpocket'] for t in ts),**{k:sum(t[k] for t in ts) for k in LABELS}))
    csvout('SUBPOCKET_SUMMARY_S0',out)
    return stage2(slots,items),out
if __name__=='__main__':
    fixed(R/'PREREGISTERED_GATES.json',PINS[R/'PREREGISTERED_GATES.json'])
    check(read('GATE0.json')['passed'],'gate')
    rs=data()
    att=attribution(rs)
    g,out=ports(rs)
    write(TMP/'stage2.json',g)
    status('BASE_TABLES',**g)
