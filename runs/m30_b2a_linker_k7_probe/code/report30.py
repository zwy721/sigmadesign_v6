"""Use m29's sorted pocket grouping, paired statistics and denominators."""
from panel30 import *
import io,numpy as np
ENERGY=['Score','Min','Dock']
FAIL=['bad_direction','escaped','short','long','disconnected','hard_overlaps','absolute_intra_clash','absolute_protein_clash']
def dump(name,rows):
    buf=io.StringIO()
    check(len(rows)>0,'empty table')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    write(name+'.csv',buf.getvalue())

def number(v):
    if v in (None,''):return None
    return round(float(v),6) if np.isfinite(float(v)) else None

def paired(title,a,b,metrics,plan):
    check(len(a)==len(b) and all((x['pocket'],x.get('seed'))==(y['pocket'],y.get('seed')) for x,y in zip(a,b)),'pairs')
    pockets=sorted(set(x['pocket'] for x in a))
    ids=np.array([pockets.index(x['pocket']) for x in a])
    check(len(pockets)==30 and (np.bincount(ids)==len(a)//30).all(),'blocks')
    n=plan['repetitions']
    draws=np.random.default_rng(plan['seed']).integers(0,len(pockets),size=(n,len(pockets)))
    for k in metrics:
        def get(x):
            if k=='conditional':return x['pb_pass'] if x['success'] else None
            if k in ENERGY+['internal_steric_clash'] and not x['success']:return None
            return x.get(k)
        x,y=[np.array([get(z) for z in table],dtype=float) for table in (a,b)]
        unit=1 if k in ENERGY else 100
        if k=='conditional':mx,my=np.isfinite(x),np.isfinite(y)
        else:mx=my=np.isfinite(x)&np.isfinite(y)
        def estimate(vals,mask):
            s=np.bincount(ids,weights=np.where(mask,vals,0))
            c=np.bincount(ids,weights=mask.astype(float))
            with np.errstate(invalid='ignore',divide='ignore'):
                return unit*s.sum()/c.sum(),unit*s[draws].sum(1)/c[draws].sum(1)
        before,u=estimate(x,mx)
        after,v=estimate(y,my)
        dif=v-u
        dif=dif[np.isfinite(dif)]
        lo,hi=np.quantile(dif,[.025,.975]) if len(dif) else (None,None)
        if k=='joint':check(len(dif)==n,'paired coverage')
        yield dict(comparison=title,metric=k,units='pp' if unit==100 else 'kcal/mol',before=number(before),
            after=number(after),delta=number(after-before),lo=number(lo),hi=number(hi),n0=int(mx.sum()),n1=int(my.sum()),
            draws=len(dif),seed=plan['seed'],increased_count=int((y>x).sum()),decreased_count=int((y<x).sum()))

def mean(a,key):
    q=[float(x[key]) for x in a if x.get(key)!=None]
    return number(np.mean(q)) if q else None
def summary(name,a):
    passed=[x for x in a if x['success']]
    n=len(a)
    joint=sum(x['joint'] for x in a)
    row=dict(name=name,n=n,success=len(passed),joint=joint,joint_pct=number(100*joint/n) if n else None,
             conditional_pct=number(100*joint/len(passed)) if passed else None,
             pb_evaluable=sum(x['pb_evaluable'] for x in a),pb_pass=sum(x['pb_pass'] or 0 for x in a))
    for k in FAIL:
        if any(k in x for x in a):row[k]=sum(x[k] for x in a)
    row['internal_clash_fail_all_evaluable']=sum(x.get('internal_steric_clash')==0 for x in a)
    row['internal_clash_fail_success']=sum(x.get('internal_steric_clash')==0 for x in passed)
    for k in ENERGY:
        for label,sub in [('all',a),('success',passed)]:
            row[k+'_'+label+'_n']=sum(x.get(k)!=None for x in sub)
            row[k+'_'+label+'_mean']=mean(sub,k)
    return row

PLAN={'seed':642011,'repetitions':2000}
def controls(data):
    refs={}
    old=[r for r in table(B/'SLOTS.csv') if r['arm']=='0']
    journals=[read(M29/'.work/baseline_pb'/f"{r['panel']}_{r['slot']}.json") for r in old if r['world_sha']]
    check(digest(journals)==read(M29/'PB_BASELINE_AUDIT.json')['results'],'M25 PB records')
    byslot={(r['panel'],r['slot']):r for r in journals}
    for suffix,rows in [('M25',old),('B1',table(M29/'SLOTS_B1.csv'))]:
        for panel in data:
            name=panel+'_'+suffix
            idx={int(x['slot']):x for x in rows if x['panel']==panel and x['arm'] in ('0',name)}
            out=refs[name]=[]
            for r in data[panel]:
                v=idx[r['slot']]
                u=dict(pocket=r['pocket'],seed=r['seed'],slot=r['slot'])
                for k in ['pb_pass','success','pb_evaluable','internal_steric_clash',*FAIL]:
                    u[k]=int(v[k]) if v[k] else None
                for k in ENERGY:u[k]=number(v[k])
                if suffix=='M25' and v['world_sha']:
                    j=byslot[panel,r['slot']]
                    check(v['world_sha']==j['source'],'M25 source')
                    u.update(pb_pass=j['strict'],internal_steric_clash=j['tests']['internal_steric_clash'])
                u['joint']=int(u['success'] and u['pb_pass'])
                out.append(u)
            check(sum(x['joint'] for x in out)==dict(D1_B1=71,D2_B1=23,D1_M25=62,D2_M25=22)[name],name)
    check(sum(x['bad_direction'] for x in refs['D2_B1'])==26,'B1 bad direction')
    return refs

def collect(data,arms,boxes,tests):
    records={}
    for name in arms:
        out=records[name]=[]
        for r in data[name[:2]]:
            doc=read(folder(name,r)/'summary.json')
            v=doc['row'];t=v['output'];trace=doc['trace']
            check(doc['lock']==sha(R/'DECISION_LOCK.json') and v['initial']==r['prior_sha'] and r['bag']==v['bag'],'slot lock')
            ref=v['files'].get('full')
            x=dict(arm=name,pocket=r['pocket'],seed=r['seed'],slot=r['slot'],k=len(r['bag']),initial=v['initial'],
                success=int(t['success']),failure='|'.join(t['failure']),selected=v['selected'],main_success=int(doc['main']['success']),
                pb_evaluable=int(bool(ref)),pb_pass=None,joint=0)
            x.update({k:int(k in t['failure']) for k in FAIL})
            for a,b in [(10,12),(12,14),(14,16),(16,17),(10,17)]:
                if str(a) in trace and str(b) in trace:x[f'change_{a}_{b}']=int(trace[str(a)]!=trace[str(b)])
            if name.endswith('earlylock'):check(not x.get('change_10_17'),'late topology')
            if ref:
                fixed(TMP/ref['path'],ref['sha256'])
                d=TMP/'energy'/digest([x['pocket'],ref['sha256']])
                pb=read(d/'pb.json');res=read(d/'result.json')
                for p,h in res['hashes'].items():fixed(d/p,h)
                fixed(d/'raw.sdf',pb['sdf'])
                q=boxes[x['pocket']]
                check(pb['source']==ref['sha256'] and list(pb['tests'])==tests and len(tests)==22 and
                    pb['passed']==int(all(pb['tests'].values())) and pb['receptor']==q['protein'] and
                    res['hashes']['receptor.pdbqt']==q['pdbqt'] and res['hashes']['mol.sdf']==pb['ligand'],'measurement')
                x.update(world_sha=ref['sha256'],pb_pass=pb['passed'],joint=int(x['success'] and pb['passed']),
                    pb_missing='|'.join(k for k,w in pb['tests'].items() if w is None),**pb['tests'])
                for k in ENERGY:x[k]=number(res[k])
                x.update(score_status=res['score_status'],dock_status=res['dock_status'])
            else:check(not x['success'],'file missing')
            out.append(x)
    return records
def decision(a,b,lo):
    guard=a['joint']>=69 and a['joint']>=.88*a['success']
    if guard and b['joint']>=32 and lo>0:return 'Go_D2_Solved'
    if guard and (27<=b['joint']<=31 or b['bad_direction']<=21):return 'Partial_Warmstart_For_B2b'
    return 'No-Go_LinkerOnly_Ceiling'
def proof(d):
    from link30 import torch,fingerprint
    start=torch.load(START,map_location='cpu',weights_only=False)['model']
    chosen=torch.load(TMP/d['file'],map_location='cpu',weights_only=False)['model']
    check(start.keys()==chosen.keys() and all(v.shape==chosen[k].shape and v.dtype==chosen[k].dtype for k,v in start.items()),'tensor schema')
    keys=fingerprint(start)
    check(keys==fingerprint(chosen)==read('FROZEN_SHA256.json'),'frozen comparison')
    check(any(not torch.equal(v,chosen[k]) for k,v in start.items() if k.startswith('linker_head.')),'unchanged head')
    return dict(nonlinker_tensors=len(keys),changed=0,baseline_digest=digest(keys),selected_digest=digest(fingerprint(chosen)),
        per_tensor_file_sha256=sha(R/'FROZEN_SHA256.json'),start_sha256=sha(START),selected_sha256=sha(TMP/d['file']))
def run():
    d=locked()
    data=panels()
    tr=read('EARLY_TRIGGER.json')
    arms=FIRST+(programs(True) if tr['triggered'] else [])
    rows=collect(data,arms,read(B/'BOXES.json'),read(B/'SCORING_PROTOCOL.json')['tests'])
    ref=controls(data)
    allrows=ref|rows
    summaries={k:summary(k,v) for k,v in allrows.items()}
    ci=[]
    for name in arms:
        for base in [name[:2]+'_B1',name[:2]+'_M25']+(['D2_B2a'] if name==FIRST[2] else [FIRST[2]] if name==EXTRA else []):
            ci.extend(paired(name+'_minus_'+base,allrows[base],rows[name],
                ['success','joint','conditional',*FAIL,'internal_steric_clash',*ENERGY],PLAN))
    dump('SUMMARY_B2A',list(summaries.values()))
    dump('SLOTS_B2A',[x for rr in rows.values() for x in rr])
    dump('PAIRED_CI_B2A',ci)
    def pair(a,b):
        return next(t for t in ci if t['comparison']==a+'_minus_'+b and t['metric']=='joint')
    a,b,c=[summaries[k] for k in FIRST]
    check(tr['delta']==c['joint']-b['joint'] and tr['triggered']==(tr['delta']>=3),'trigger')
    result=decision(a,b,pair(FIRST[1],'D2_B1')['lo'])
    late={}
    for row,early in zip(rows[FIRST[1]],rows[FIRST[2]],strict=True):
        state=str(row.get('change_10_17','NA'))
        q=late.setdefault(state,dict(n=0,base=0,early=0,gained=0,lost=0))
        q['n']+=1;q['base']+=row['joint'];q['early']+=early['joint']
        q['gained']+=int(row['joint']<early['joint']);q['lost']+=int(row['joint']>early['joint'])
    write('LATE_CHANGES.json',dict(step10_to_terminal=late,
        changes={k:sum(x.get(k,0) for x in rows[FIRST[1]]) for k in ['change_10_12','change_12_14','change_14_16','change_16_17']}))
    g=read('GATE0.json')
    check(g['passed'] and read('FIT_STATS.json')['steps']==4000,'completion')
    checks=dict(passed=True,decision=result,gate_sha=sha(R/'GATE0.json'),selection=sha(R/'DECISION_LOCK.json'),
        split=sha(R/'SPLIT_AUDIT.json'),device=CARD,canaries=boundary_tests(),official_access=False,weights=proof(d),
        PB_policy='PoseBusters 0.6.5 dock all 22 observed and true',vina='1.2.5 seed 642014',paired=PLAN,
        strict_joint={k:q['joint'] for k,q in summaries.items()},earlylock=tr,generated=90*len(arms))
    checks.update(guard_D1_passed=a['joint']>=69 and a['joint']>=.88*a['success'],
        D2_B2a_minus_B1=pair(FIRST[1],'D2_B1'),earlylock_minus_default=pair(FIRST[2],FIRST[1]),
        training_seconds=read('FIT_STATS.json')['seconds'],scored_slots={k:summaries[k]['pb_evaluable'] for k in arms},
        missing_pb_slots={k:sum(bool(x.get('pb_missing')) for x in rows[k]) for k in arms})
    for k in arms:
        check(all(summaries[k][e+'_all_n']==summaries[k]['pb_evaluable'] for e in ENERGY),'Vina incomplete')
    from chinese30 import render
    write('REPORT_B2A_LINKER_ZH.md',render(checks,summaries,ci))
    write('FINAL_CHECKS.json',checks)
if __name__=='__main__':run()
