"""Use m29's sorted pocket grouping, paired statistics and denominators."""
from panel31 import *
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
def measured(x,f,boxes,tests):
    x.update(pb_evaluable=int(bool(f)),pb_pass=None,joint=0)
    if not f:
        check(not x['success'],'successful slot missing structure')
        return x
    h=x['pocket']
    fixed(TMP/f['path'],f['sha256'])
    d=TMP/'energy'/digest([h,f['sha256']])
    pb=read(d/'pb.json')
    sc=read(d/'result.json')
    for file,s in sc['hashes'].items():fixed(d/file,s)
    fixed(d/'raw.sdf',pb['sdf'])
    check(pb['source']==f['sha256'] and list(pb['tests'])==tests and len(tests)==22 and
        pb['passed']==all(pb['tests'].values()) and pb['receptor']==boxes[h]['protein'] and
        sc['hashes']['receptor.pdbqt']==boxes[h]['pdbqt'] and sc['hashes']['mol.sdf']==pb['ligand'],'score join')
    x.update(world_sha=f['sha256'],pb_pass=pb['passed'],joint=int(x['success'] and pb['passed']),
            score_status=sc['score_status'],dock_status=sc['dock_status'],**pb['tests'])
    for k in ENERGY:x[k]=number(sc[k])
    return x

def growing(boxes,tests,summ):
    rows=[]
    for tag in ['CD','crystal']:
        group=[]
        for i in range(30):
            doc=read(TMP/'growing'/tag/str(i)/'summary.json')
            check(doc['i']==i and doc['eligible']==(doc['k']>=4),'growing identity')
            x=dict(panel=tag,**{k:doc[k] for k in ('i','pdb','lig_pdb','pocket','k','provenance','eligible')})
            rows.append(x)
            if not doc['eligible']:continue
            check(len(set(doc['anchors']))==2,'growing anchor count')
            x.update({k:doc[k] for k in ('full_rmsd','rmsd','max_bond','max_tip','cos')})
            g=doc['geometry']
            x.update(anchors='|'.join(map(str,doc['anchors'])),protein=g['protein'],intra=g['intra'],
                bad_angles=g['cross_angles_lt85'],free_hit=int(doc['rmsd']<2),hit=int(doc['full_rmsd']<2))
            x['success']=0
            measured(x,doc['ref'],boxes,tests)
            x['success']=int(not(g['protein'] or g['intra'] or g['cross_angles_lt85']) and
                x['bond_angles'] and x['bond_lengths'] and x['internal_steric_clash'])
            x['joint']=int(x['pb_pass'] and x['success'])
            group.append(x)
        if tag=='crystal':check(len(group)==30,'independent crystals')
        out=summary('Growth_'+tag,group)
        out.update({k:mean(group,k) for k in ('rmsd','full_rmsd','max_bond','max_tip','cos')})
        out.update(hit=sum(x['hit'] for x in group),free_hit=sum(x['free_hit'] for x in group))
        summ.append(out)
    dump('GROWING_B2B',rows)
    return rows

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

def redocking(ci,summary_rows):
    from dock31 import panel,path
    ids,_,prior=panel()
    manifest(M29,'PB30_B1.csv')
    old={r['pocket']:r for r in table(M29/'PB30_B1.csv') if r['model']=='B1'}
    base=table(M28/'task1a/PB308_M25_10A_PER_COMPLEX.csv')
    bands={r['id']:r['bin'] for r in base if r['model']=='M2.5_M2.6_Unified'}
    check(len(old)==30 and len(bands)==30 and sorted(Counter(bands.values()).values())==[10]*3,'PB30')
    rows=read(TMP/'redock.json')
    check(len(rows)==600,'coverage')
    before=[];after=[]
    for k in ids:
        rs=sorted([r for r in rows if r['id']==k],key=lambda r:r['seed'])
        check([r['seed'] for r in rs]==list(range(20)),'seed coverage')
        for r in rs:
            fixed(path(k,r['seed'])/'pred.sdf',r['pred'])
            check(r['prior']==prior[k,r['seed']] and r['rank']==-r['vinardo']*r['pb5']**4 and
                r['joint']==int(r['rmsd']<2 and r['valid']),'prior/ranking')
        best=max(rs,key=lambda r:r['rank'])
        before.append(dict(pocket=k,band=bands[k],joint=int(old[k]['joint']),oracle=int(old[k]['oracle'])))
        after.append(dict(pocket=k,band=bands[k],oracle=max(v['joint'] for v in rs),selected_seed=best['seed'],
            matched_B1_joint=int(old[k]['joint']),**{key:best[key] for key in ['joint','rmsd','valid','pb5','vinardo','rank','pred','prior']}))
    check(sum(r['joint'] for r in before)==19,'PB30_B1 baseline')
    for label,data in [('B1',before),('B2b',after)]:
        for band in [None,*sorted(set(bands.values()))]:
            sub=[r for r in data if band is None or r['band']==band]
            summary_rows.append(dict(name='PB30_'+label+('_'+band if band else ''),n=len(sub),
                joint=sum(r['joint'] for r in sub),joint_pct=number(100*mean(sub,'joint')),oracle=sum(r['oracle'] for r in sub)))
    ci.extend(paired('PB30_B2b_minus_B1',before,after,['joint','oracle'],PLAN))
    dump('PB30_B2B',after)

def growth_ci(rows,ci,summary_rows):
    manifest(M29,'GROWING_B1.csv')
    base={(x['panel'],int(x['i'])):x for x in table(M29/'GROWING_B1.csv')}
    for tag,expected in [('CD',15),('crystal',23)]:
        a=[];b=[]
        for x in rows:
            if x['panel']!=tag:continue
            y=base[tag,x['i']]
            check(y['pocket']==x['pocket'] and int(y['k'])==x['k'] and y['eligible']==str(x['eligible']),'growth identity')
            if x['eligible']:check(y['anchors']==x['anchors'],'same growth anchors')
            a.append(dict(pocket=x['pocket'],pb_pass=int(y['pb_pass']) if x['eligible'] else None))
            b.append(dict(pocket=x['pocket'],pb_pass=x.get('pb_pass')))
        n=sum(x['pb_pass'] is not None for x in a)
        check(n==(15 if tag=='CD' else 30) and sum(x['pb_pass'] or 0 for x in a)==expected,'growth baseline')
        ci.extend(paired('Growth_'+tag+'_B2b_minus_B1',a,b,['pb_pass'],PLAN))
        summary_rows.append(dict(name='Growth_'+tag+'_B1',n=n,pb_pass=expected))

def decide(t,lo):
    d1=t['D1_B2b']
    d2=t['D2_B2b']['joint']
    redock=t['PB30_B2b']['joint']
    cd,xtal=[t['Growth_'+tag]['pb_pass'] for tag in ['CD','crystal']]
    guards=dict(D1=d1['joint']>=69 and d1['joint']>=.89*d1['success'],PB30=redock>=19,
        growing=cd>=14 and xtal>=22,frozen=True)
    noninferior=(d1['joint']>=71 and d1['joint']*78>=71*d1['success'] and redock>=19 and cd>=15 and xtal>=23)
    go=all(guards.values()) and ((d2>=30 and lo>0) or (d2>=28 and noninferior))
    return dict(decision='Go_Seal_B2b' if go else 'Fallback_Seal_B1',guards=guards,alternative_parity=noninferior)

def evaluate():
    d=locked()
    data=panels()
    boxes=read(M29/'.work/score_boxes.json')
    tests=read(B/'SCORING_PROTOCOL.json')['tests']
    refs=controls(data)
    new=collect(data,FIRST,boxes,tests)
    dump('SLOTS_B2B',[row for name in FIRST for row in new[name]])
    summ=[summary(key,x) for key,x in (refs|new).items()]
    ci=[]
    for name in FIRST:
        for ref in ['B1','M25']:
            ci.extend(paired(name+'_minus_'+ref,refs[name[:2]+'_'+ref],new[name],
                ['success','joint','conditional',*FAIL,'internal_steric_clash',*ENERGY],PLAN))
    growth_ci(growing(boxes,tests,summ),ci,summ)
    redocking(ci,summ)
    dump('SUMMARY_B2B',summ)
    dump('PAIRED_CI_B2B',ci)
    t={row['name']:row for row in summ}
    delta,=[r for r in ci if r['comparison']=='D2_B2b_minus_B1' and r['metric']=='joint']
    return decide(t,delta['lo'])|dict(counts={k:t[k]['joint'] for k in FIRST+['PB30_B2b']},
            conditional_d1=t['D1_B2b']['conditional_pct'],growth={k:t['Growth_'+k]['pb_pass'] for k in ['CD','crystal']},D2_CI=delta)
