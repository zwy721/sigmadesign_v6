"""Descriptive case export after decision and score seals. No policy selection."""
from metrics import evaluate
from closed import *
from scoring import native_table,native,molecule,sdf_check,Chem
def select(rows,scores):
    groups=config()['panels']
    def mask(s):return int(s//10 in groups['strict'])+2*int(s//10 in groups['missing23'])
    rescued=[r['slot'] for r in rows if r['use'][ACTIVE] and not r['base']['output']['success']]
    broken=[s for s in rescued if 'disconnected' in rows[s]['base']['output']['failure']]
    better={}
    for r in rows:
        s=r['slot']
        if not r['use'][ACTIVE] or not r['base']['output']['success']:continue
        a,b=scores[BASE,s],scores[ACTIVE,s]
        if any(x[t] is None for x in [a,b] for t in ('score','dock')):continue
        better[s]=tuple(a[t]-b[t] for t in ('score','dock'))
    ranked=sorted(better,key=lambda s:(-min(better[s]),-sum(better[s]),s))
    # Reserve a disconnected rescue, then solve the coverage constraint on the ranked paired wins.
    import itertools
    first=broken or rescued or [None]
    best=None;choice=[]
    for s0 in first:
        ids=set([s0//10]) if s0 is not None else set()
        n=4 if ids else 5
        cap=n+len(ids)
        short=[]
        for flag in range(4):
            seen=set()
            for s in ranked:
                if mask(s)!=flag or s//10 in seen:continue
                seen.add(s//10);short.append(s)
                if len(seen)>=cap:break
        for chosen in itertools.combinations(sorted(short,key=ranked.index),min(n,len(short))):
            take=([s0] if ids else [])+list(chosen)
            cover=0
            for s in take:cover|=mask(s)
            key=(-sum(min(better[s])>0 for s in chosen),-cover.bit_count(),-len({s//10 for s in take}),s0,tuple(ranked.index(s) for s in chosen))
            if best is None or key<best:best=key;choice=take
    if len(choice)<5:choice.extend([x for x in ranked+rescued if x not in choice][:5-len(choice)])
    return choice,dict(disconnected_rescues=broken,all_rescues=rescued,scorable_paired=len(ranked),both_improve=sum(min(v)>0 for v in better.values()),
          rule=config()['cases'],shortage='No disconnected rescue available' if not broken else None)
def export():
    state('4','导出预先规定类型的换核案例，核验 SDF 回读')
    rows,scores,nat=evaluate()
    chosen,policy=select(rows,scores)
    ids=config()['panels']
    table,checks=native_table()
    records=[]
    for s in chosen:
        r=rows[s];i=r['id']
        path=R/'cases'/f'ID{i:03}_slot{s:04}'
        path.mkdir(exist_ok=True,parents=True)
        statuses=r['base']['output']['failure']
        dis='disconnected' in statuses
        success=r['base']['output']['success']
        if dis:
            m=Chem.Mol((BIG/'broken'/f'{s}.rdmol').read_bytes())
            require(len(Chem.GetMolFrags(m))>1,'broken case')
            Chem.SanitizeMol(m)
        else:m=molecule(r['base'],False)
        n=native(i,table[i],checks[i])
        edited=molecule(r['edit'],True)
        sdf={name:sdf_check(obj,path/(name+'.sdf'),name) for name,obj in [('base',m),('edit',edited),('native_ligand',n)]}
        a=triple(scores[BASE,s]) if success else dict.fromkeys(MODES)
        b=triple(scores[ACTIVE,s])
        gain={k:a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in MODES}
        rec=dict(id=i,slot=s,seed=r['seed'],pocket=r['pocket'],panels=[k for k,v in ids.items() if i in v],policy=ACTIVE,
                 kind='disconnected rescue' if dis else 'rescue' if not success else 'paired improvement' if min(gain['score'],gain['dock'])>0 else 'paired example',
                 base_pass=success,edit_pass=r['edit']['output']['success'],base_failure=statuses,decision=r['decision'],fragment=r['i'],old=r['old'],new=r['candidate'],
                 base=a,edit=b,gain=gain,native=triple(nat[i]),base_geometry=r['base']['geometry'],edit_geometry=r['edit']['geometry'],coords='world Angstrom',
                 base_source='recomposed from verified terminal, disconnected, not scored' if dis else 'frozen full conformer',sdf=sdf,folder=str(path.relative_to(R)))
        write(path/'metrics.json',rec);records.append(rec)
    seen={k for q in records for k in q['panels']}
    write('CASE_INDEX.json',dict(selection=policy,cases=records,panel_coverage=sorted(seen),n=len(records),
        max_error_A=max((v['max_error_A'] for q in records for v in q['sdf'].values()),default=None)))
    mark('4',f'{len(chosen)} 组世界坐标案例导出并校验',index=sha(R/'CASE_INDEX.json'))
if __name__=='__main__':protect('4',export)
