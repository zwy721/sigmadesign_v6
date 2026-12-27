"""Pair by input and seed. Resample pocket blocks. No scores enter the choice."""
from probes import *
import numpy as np
tests=read(B/'SCORING_PROTOCOL.json')['tests']
fail=['bad_direction','escaped','hard_overlaps','short','long','disconnected','absolute_intra_clash','nonbond_clashes','pocket_clashes','absolute_protein_clash','n_targets_bad','invalid_final','invalid_bare','excess']
energies=['Score','Min','Dock','QED','SA_norm']
def save(name,rows):
    with (B/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for x in rows for k in x)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def number(v):
    return round(float(v),6) if v is not None and np.isfinite(v) else None
def summarize(a):
    n=len(a)
    passed=[x for x in a if x['success']]
    valid=[x for x in a if x['pb_evaluable']]
    def rate(k,z):return number(100*sum(x[k] for x in z)/len(z)) if z else None
    t=dict(n=n,success=len(passed),success_pct=rate('success',a),pb_evaluable=len(valid),pb_all_valid_pct=rate('pb_pass',valid),
           pb_condition_pct=rate('pb_pass',passed),pb_e2e=sum(x['joint'] for x in a),pb_e2e_pct=rate('joint',a),
           seconds_mean=number(np.mean([x['time_s'] for x in a])),seconds_median=number(np.median([x['time_s'] for x in a])))
    for k in fail+['fallback','trigger','extra_trigger','excluded_disconnected','selected_W','protected_raw','rescued','main_success','main_bad_direction','main_escaped','main_short','main_hard_overlaps']:
        t[k]=sum(x[k] for x in a)
    for k in energies:
        for label,group in [('',passed),('all_valid_',valid)]:
            q=[x[k] for x in group if x[k]!=None]
            t[label+k+'_n']=len(q)
            for stat,fn in [('mean',np.mean),('median',np.median)]:t[label+k+'_'+stat]=number(fn(q)) if q else None
    return t
def gather(r,i):
    z=read(result(r,i));row=z['row'];o=row['output'];raw=z['main']
    h=r['pocket']
    x=dict(panel=r['panel'],slot=r['slot'],pocket=h,seed=r['seed'],k=len(r['bag']),arm=i,name=ARMS[i],
        success=o['success'],main_success=raw['success'],trigger=int(z['normal']),extra_trigger=int(z['expanded']),
        excluded_disconnected=int(z['disconnected_target']),selected_W=int(row['selected']!='M2_OPEN_BASE'),
        fallback=int(z['fallback']),protected_raw=int(row['selection']=='protect_raw_success'),rescued=int(row['selection']=='rescued'),
        selection=row['selection'],initial=row['initial'],terminal=row['terminal'],time_s=number(z['time_s']),
        W_s=number(z['W_s']),status=o['status'],failure='|'.join(o['failure']),**z['peak'])
    for k in fail:x[k]=int(k in o['failure'])
    for k in ['bad_direction','escaped','short','hard_overlaps']:x['main_'+k]=int(bool(raw.get(k)))
    f=row['files'].get('full')
    x.update(pb_evaluable=int(bool(f)),pb_pass=None,joint=0)
    if f:
        fixed(TMP/f['path'],f['sha256'])
        d=TMP/'energy'/digest([h,f['sha256']])
        pb=read(d/'pb.json');sc=read(d/'result.json')
        for key,v in sc['hashes'].items():fixed(d/key,v)
        fixed(d/'raw.sdf',pb['sdf'])
        check(pb['source']==f['sha256'] and list(pb['tests'])==tests and pb['passed']==all(pb['tests'].values())
             and pb['receptor']==boxes[h]['protein'] and sc['hashes']['receptor.pdbqt']==boxes[h]['pdbqt'],'score join')
        x.update(world_sha=f['sha256'],pb_pass=pb['passed'],joint=int(x['success'] and pb['passed']),
                 score_status=sc['score_status'],dock_status=sc['dock_status'],**pb['tests'])
        for k in energies:x[k]=number(pb[k] if k in pb else sc[k])
    check(not x['success'] or f,'no output')
    return x
def compare(panel,rows,i,j,policy):
    # One multinomial draw per replicate across unique pockets.
    a=rows[i];b=rows[j]
    p=sorted(set(x['pocket'] for x in a))
    ids=np.array([p.index(x['pocket']) for x in a])
    check(len(p)==30 and (np.bincount(ids)==3).all(),'blocks')
    rng=np.random.default_rng(642011)
    sample=rng.integers(0,len(p),size=(2000,len(p)))
    for k in ['success','joint','pb_condition','time_s',*fail[:7],'main_bad_direction','main_escaped','main_short','main_hard_overlaps',
              'internal_steric_clash','bond_angles','minimum_distance_to_protein',*energies]:
        def values(x):
            if k=='pb_condition':return x['pb_pass'] if x['success'] else None
            if k in energies+tests and not x['success']:return None
            return x.get(k)
        x,y=[np.array([values(z) for z in table],dtype=float) for table in (a,b)]
        unit=1 if k in energies+['time_s'] else 100
        if k=='pb_condition':
            mx,my=np.isfinite(x),np.isfinite(y)
        else:mx=my=np.isfinite(x)&np.isfinite(y)
        def estimate(v,m):
            s=np.bincount(ids,weights=np.where(m,v,0))
            n=np.bincount(ids,weights=m.astype(float))
            with np.errstate(invalid='ignore',divide='ignore'):
                return unit*s.sum()/n.sum(),unit*s[sample].sum(1)/n[sample].sum(1)
        m0,u=estimate(x,mx);m1,v=estimate(y,my)
        dif=v-u;dif=dif[np.isfinite(dif)]
        lo,hi=np.quantile(dif,[.025,.975]) if len(dif) else (None,None)
        yield dict(panel=panel,policy=policy,from_arm=i,to_arm=j,metric=k,units='pp' if unit==100 else 'native',
            from_n=int(mx.sum()),to_n=int(my.sum()),before=number(m0),after=number(m1),delta=number(m1-m0),lo=number(lo),hi=number(hi),
            draws=len(dif),increase=int((y>x).sum()),decrease=int((y<x).sum()))
def main():
    global boxes
    boxes=read(B/'BOXES.json')
    check(read(B/'GENERATION.json')['passed'] and read(B/'SCORED.json')['complete'],'stage')
    summaries=[];binary=[];slots=[];ci=[];recovery=[];strata=[]
    for inputs in load_panels():
        panel=inputs[0]['panel']
        a=[[gather(r,i) for r in inputs] for i in range(6)]
        for j in range(len(inputs)):
            check(len({t[j]['initial'] for t in a})==1,'pairing')
        slots.extend(itertools.chain.from_iterable(a))
        for policy in ['direct','protect_base']:
            out=[]
            for i,z in enumerate(a):
                picked=[]
                for x,b in zip(z,a[0]):
                    check(x['fallback']==int(b['success'] and not x['success']),'fallback')
                    y=x
                    if policy=='protect_base' and x['fallback']:
                        y=dict(b,fallback=1,time_s=x['time_s'])
                    if policy=='protect_base':check(not b['success'] or y['success'],'protection')
                    picked.append(y)
                out.append(picked)
                tag=dict(panel=panel,policy=policy,arm=i,name=ARMS[i])
                summaries.append(dict(tag,**summarize(picked)))
                for k in sorted({x['k'] for x in picked}):
                    subset=[x for x in picked if x['k']==k]
                    s=summarize(subset)
                    strata.append(dict(tag,k=k,**{k:s[k] for k in ['n','success','pb_e2e',*fail[:7]]}))
                for group,sub in [('gate_pass',[x for x in picked if x['success']]),('all_valid',[x for x in picked if x['pb_evaluable']])]:
                    binary.append(dict(tag,group=group,n=len(sub),**{k:sum(1-x[k] for x in sub) for k in tests}))
            for i,j in [(0,1),(0,2),(0,3),(1,2),(2,3),(0,4),(0,5),(4,1),(5,1)]:
                ci.extend(compare(panel,out,i,j,policy))
        for i in [0,1,2,3]:
            for k in ['main_bad_direction','main_escaped','main_success']:
                sub=[x for x in a[i] if x[k]]
                recovery.append(dict(panel=panel,arm=i,group=k,n=len(sub),trigger=sum(x['trigger'] for x in sub),
                    excluded=sum(x['excluded_disconnected'] for x in sub),extra=sum(x['extra_trigger'] for x in sub),
                    gate_pass=sum(x['success'] for x in sub),joint=sum(x['joint'] for x in sub)))
    for name,rows in [('SLOTS',slots),('SUMMARY',summaries),('PB22_FAILURES',binary),('BOOTSTRAP',ci),('RESCUE',recovery),('BY_K',strata)]:save(name,rows)
if __name__=='__main__':main()
