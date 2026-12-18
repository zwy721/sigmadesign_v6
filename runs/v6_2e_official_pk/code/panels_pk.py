"""Align published baselines to the same case IDs, seeds and prior hashes."""
from collections import Counter,defaultdict
import json,statistics,math,hashlib
from sigmadesign6.common import D,F,read,write,path,rows,table,sha
import numpy as np
R,OLD,PRE,BIG=map(path,('R','OLD','PRE','BIG'))
NAMES=['C0_v62b','C1b_v62b','C1b_edge_C0_dir_v62b','C0_v61a_reuse']
SHORT=['C0','C1b','Hybrid','Reuse']
HIST=['v5','v6-1a','v6-2a']
MODELS=HIST+SHORT
MODES=('raw','gated')
FIELDS=('connected','physical','success','topology','success_topology')
FAIL=('disconnected','collision','protein','nonbond','overlap','absolute','target','direction','outside','invalid','incomplete',
      'short','long','unbonded_hard','collision_only','bond_only')
CHEM=('tanimoto','qed','sa')
METRICS=('valid','physical_final','protein_clash','intra_clash','new_protein_clash','new_intra_clash','fallbacks',
         'attached','decorated','e2e_success','strict','exact_2d','exact','pass3','strict_pass3','e2e_topology')
def mean(x):
    x=list(x)
    return float(statistics.mean(x)) if x else None

def fixtures():
    data=rows(R/'EXPOSURE_49.csv')
    exposure={int(d['id']): {k: v if k in ('panel','scaffold_sha256') else int(v) for k,v in d.items()} for d in data}
    jobs={(int(x['id']),int(x['seed'])):x['prior'] for x in rows(R/'PRIORS.csv')}
    assert list(jobs)==[(i,s) for i in exposure for s in [14317,28109,46703]]
    groups={}
    for label in ['all','p1','p2']:
        pool=[r for r in exposure.values() if label=='all' or r['panel']==('unlocked' if label=='p1' else 'subset')]
        g=lambda key,fn:groups.update({key:[r['id'] for r in pool if fn(r)]})
        g(label,lambda r:True)
        g(label+'_both',lambda r:r['both_strict'])
        g(label+'_c0_seen',lambda r:r['c0_parent'])
        g(label+'_c0_unseen',lambda r:not r['c0_parent'])
        g(label+'_c0_unseen_scaf_seen',lambda r:not r['c0_parent'] and r['c0_scaffold'])
        g(label+'_c0_strict',lambda r:r['c0_strict'])
        g(label+'_c1b_seen_scaf',lambda r:not r['c1b_strict'])
        g(label+'_c1b_strict',lambda r:r['c1b_strict'])
        g(label+'_arma_strict',lambda r:r['armA_strict'])
        g(label+'_all_strict',lambda r:r['all_strict'])
        g(label+'_cd_inchi14',lambda r:r['cd_parent_inchi14'])
        g(label+'_cd_no_inchi14',lambda r:not r['cd_parent_inchi14'])
        g(label+'_N1',lambda r:r['N']==1)
        g(label+'_N2-3',lambda r:2<=r['N']<=3)
        g(label+'_N4-6',lambda r:4<=r['N']<=6)
        g(label+'_N7+',lambda r:r['N']>=7)
    assert len(groups['p2_both'])==9 and len(groups['all_both'])==12
    assert groups['all_both']==groups['all_all_strict']
    return exposure,jobs,groups

def fail(q):
    # Multiple simultaneous violations are counted. Empty edge sets have no length/angle violations.
    def val(k):return int(q.get(k,0))
    collision=int(any(val(k) for k in ['hard_overlaps','nonbond_clashes','pocket_clashes']))
    link=int(any(val(k) for k in ['short','long','n_targets_bad','bad_direction']))
    rest=val('connected') and val('complete') and val('valid') and val('region_ok')
    assert val('hard_overlaps')>=val('short')
    return dict(disconnected=int(not val('connected')),collision=collision,
        protein=int(val('pocket_clashes')>0),nonbond=int(val('nonbond_clashes')>0),overlap=int(val('hard_overlaps')>0),
        absolute=int(bool(val('short') or val('long'))),target=int(val('n_targets_bad')>0),
        direction=int(val('bad_direction')>0),outside=int(val('complete') and not val('region_ok')),
        invalid=int(val('complete') and not val('valid')),incomplete=int(not val('complete')),
        short=int(val('short')>0),long=int(val('long')>0),unbonded_hard=int(val('hard_overlaps')>val('short')),
        collision_only=int(rest and collision and not link),bond_only=int(rest and not collision and link))

def v5(jobs,expo):
    fp=F/'official/PER_TRAJECTORY_RESULTS.csv'
    locked={name:h for h,name in (line.split('  ',1) for line in (F/'DELIVERABLES.sha256').read_text().splitlines())}
    assert sha(fp)==locked['./official/PER_TRAJECTORY_RESULTS.csv']
    hfile=OLD/'PAIRED_CHEMISTRY.json'
    assert sha(hfile)+'  PAIRED_CHEMISTRY.json' in (OLD/'ARTIFACTS.sha256').read_text().splitlines()
    data=read(hfile)
    assert data['archive_sha256']==locked['./official/structures/M2_OPEN_W1_TRIG.sdf']
    ref={(x['id'],x['seed']):x for x in data['records']}
    out={}
    for r in rows(fp):
        k=int(r['id']),int(r['seed'])
        if r['arm']!='M2_OPEN_W1_TRIG' or k not in ref:continue
        assert r['prior']==jobs[k] and expo[k[0]]['panel']=='subset'
        assert int(r['parent'])==expo[k[0]]['parent'] and int(r['N'])==expo[k[0]]['N']
        assert k not in out
        m=ref[k]
        assert m['full_success']==int(r['success']) and m['full_connected']==int(r['connected'])==bool(m['full'])
        q={j:int(r[j]) for j in ['connected','physical','success','trigger','adopt','valid','raw_success']}
        q.update(topology=None,success_topology=None,failure=fail(r),scored=int(bool(m['full'])),gated=dict(
            valid=int(bool(m['full'])),e2e_success=m['full_success'],**m['full']))
        out[k]=q
    assert len(out)==126
    return out

def align(arm,jobs,expo):
    if arm=='v5':return v5(jobs,expo)
    if arm in HIST:
        src=OLD if arm=='v6-1a' else PRE
        a=read(src/'ASSEMBLY.json')
        b=read(src/'E2E_TRAJECTORIES.json')['trajectories']
    else:
        long=NAMES[SHORT.index(arm)]
        a=read(OLD/'ASSEMBLY.json' if arm=='Reuse' else R/('ASSEMBLY_'+long+'.json'))
        b=read(R/('E2E_'+long+'.json'))
    out={}
    for k,h,d in zip(jobs,a,b,strict=True):
        assert k==(h['id'],h['seed'])==(d['id'],d['seed']) and h['raw']['init']==jobs[k]
        s=h['gated']
        assert s['N']==expo[k[0]]['N'] and s['parent']==expo[k[0]]['parent']
        assert s==(h['suffix'] if h['adopt'] else h['raw'])
        assert h['trigger']==int(bool(h['raw'].get('eligible') and not h['raw']['success']))
        if h['trigger']:assert h['suffix']['init']==h['raw']['terminal']
        assert d['scored']==int(bool(s.get('complete') and s.get('connected') and s.get('valid')))
        topo=d['bare'].get('reference_constitution',0)
        ports={x for pair in d['ports'] for x in pair['atoms']}
        if d['scored']:
            assert ports==set(d['occupied']) and not d['occupied_edits'] and not d.get('chiral_nonzero')
        item=dict(connected=int(s.get('connected',0)),valid=int(s.get('valid',0)),physical=s['physical'],
               success=s['success'],topology=topo,success_topology=topo*s['success'],scored=d['scored'],
               trigger=h['trigger'],adopt=h['adopt'],failure=fail(s),raw_success=h['raw']['success'],
               raw_connected=int(h['raw'].get('connected',0)),terminal=s.get('terminal'),output_hash=s.get('output_hash'),
               bare_tanimoto=d['bare'].get('tanimoto'))
        for mode in MODES:
            m=d[mode]
            assert m['e2e_success']==int(bool(s['success'] and m.get('physical_final',0)))
            edits=m.get('edits',[[x['anchor'],x['slot'],x['top'],x['chosen']] for x in m.get('actions',[])])
            assert not ports.intersection(e[0] for e in edits)
            assert sum(e[3]!=0 for e in edits)==m.get('attached',0)
            assert sum(e[3]!=e[2] for e in edits)==m.get('fallbacks',0)
            if mode=='gated':assert not (m.get('new_protein_clash',0) or m.get('new_intra_clash',0))
            val={j:m.get(j,0) for j in METRICS}
            val.update({j:m.get(j) for j in CHEM})
            val.update(decorated=int(val['attached']>0),strict=int(val['e2e_success'] and val['attached']>0),
                e2e_topology=val['e2e_success']*topo,labels=[e[3] for e in edits if e[3]])
            item[mode]=val
        out[k]=item
    return out

def summarize(z,arm):
    full=arm=='v5'
    n=len(z);nc=len({i for i,_ in z})
    assert n==3*nc and nc
    def passed(pred):return len({k[0] for k,q in z.items() if pred(q)})
    main={key:sum(v[key] for v in z.values()) for key in (*FIELDS,'trigger','adopt','scored','valid','raw_success') if z[next(iter(z))][key] is not None}
    main['pass3']=passed(lambda v:v['success'])
    main.update(n=n,cases=nc,topology_given_scored=main.get('topology',0)/main['scored'] if main['scored'] and not full else None)
    for j in (*FIELDS,'valid','pass3'):
        if j in main:main[j+'_rate']=main[j]/(nc if j=='pass3' else n)
    main['failures']={k:sum(v['failure'][k] for v in z.values()) for k in FAIL}
    main['failures_connected']={k:sum(v['failure'][k] for v in z.values() if v['connected']) for k in FAIL}
    main['bare_T']=None if full else mean(v['bare_tanimoto'] for v in z.values() if v['scored'])
    for mode in (('gated',) if full else MODES):
        vals=[v[mode] for v in z.values()]
        num={k:sum(v.get(k,0) for v in vals) for k in (('valid','e2e_success','exact_2d','exact') if full else METRICS)}
        num['pass3']=passed(lambda v:v[mode]['e2e_success'])
        if not full:
            num['strict_pass3']=passed(lambda v:v[mode]['strict'])
            num['labels']={s:sum(v['labels'].count(i) for v in vals) for i,s in enumerate(['H','F','Cl','CH3','OH','NH2']) if i}
            num['attached_per_valid']=num['attached']/num['valid'] if num['valid'] else None
        num['valid_given_scored']=num['valid']/main['scored'] if main['scored'] else None
        for k in ('valid','e2e_success','strict','pass3','strict_pass3','e2e_topology','exact','exact_2d'):
            if k in num:num[k+'_rate']=num[k]/(nc if 'pass3' in k else n)
        for field in CHEM:
            num[field]=mean(v[field] for v in vals if v['valid'])
            num[field+'_passed']=mean(v[field] for v in vals if v['e2e_success'])
        main[mode]=num
    return main

def controls(groups,layers,expo):
    old=read(OLD/'TRUE_BARE_CONTROL.json')
    new=read(R/'TRUTH_ARMA.json')
    out={}
    for name in ('all','p1','p2','p2_both','all_both','p2_c0_seen','p2_c0_unseen'):
        ids=groups[name]
        for label,ii in [(name,ids),(name+'_v61a_scored',[i for (i,s),r in layers['Reuse'].items() if i in ids and r['scored']])]:
            rec=out[label]=dict(n=len(ii),cases=len(set(ii)),ref_added=mean(old[str(i)]['ref_added'] for i in ii))
            for arm in ('observed','clear','ArmA'):
                rec[arm]={}
                for mode in MODES:
                    vv=[(new[str(i)] if arm=='ArmA' else old[str(i)][arm])[mode] for i in ii]
                    assert all(v['valid'] for v in vv)
                    q={k:mean(v[k] for v in vv) for k in (*CHEM,'attached')}
                    q.update({k:sum(v[k] for v in vv) for k in ('exact_2d','exact','new_protein_clash','new_intra_clash','fallbacks','valid')})
                    rec[arm][mode]=q
    paired=out['p2_v61a_scored']
    assert paired['n']==119 and round(paired['observed']['gated']['tanimoto'],4)==.6846 and round(paired['clear']['gated']['tanimoto'],4)==.6468
    return out
