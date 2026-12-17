"""Aggregate the sample, then freeze the missing-SMILES ranking before official comparison."""
import csv,json,os,hashlib,statistics
from collections import Counter,defaultdict
from pathlib import Path
from schema import save,P,N,sha
from sigmadesign6.common import D,A,T,L,F,DATA,read,rows
from sigmadesign6.chemistry import LABELS
B=Path(os.environ['B'])
O=Path(os.environ['O'])
Ks=(50,200,500,1000)
REASONS=['unknown_core','missing_bare_body','quarantined_920']
def table(filename,data):
    with (P/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)
def rate(k,n):
    return dict(n=k,total=n,rate=k/n if n else None)
def freq(seq):
    return dict(sorted(Counter(seq).items()))
def band(n):
    return 'single' if n==1 else '2-3' if n<=3 else '4-6' if n<=6 else '7+'
def fragments(data):
    total=sum(t['n'] for t in data)
    f=Counter(m['reason'] for t in data for m in t['missing'])
    assert set(f)<=set(REASONS)
    hits=total-sum(f.values())
    return dict(fragments=total,hits=rate(hits,total),physical_bank_hits_before_920_guard=hits+f['quarantined_920'],
                failures={r:f[r] for r in REASONS},all_fragments_hit=rate(sum(r['full'] for r in data),len(data)))
def rank(data,ring=False):
    miss=Counter(m['smiles'] for t in data for m in t['missing'] if m['reason']!='quarantined_920' and (not ring or m['ring']))
    return sorted(miss,key=lambda k:(-miss[k],k)),miss
def rescued(r,chosen):
    return all(x['reason']!='quarantined_920' and x['smiles'] in chosen for x in r['missing'])
def fold(r):
    return int(hashlib.sha256(r['group'].encode()).hexdigest()[:8],16)%5
def expansion(data):
    allkeys,counts=rank(data)
    rings,rc=rank(data,True)
    multi=[r for r in data if r['n']>=2]
    hist=defaultdict(Counter);mols=Counter();solo=Counter()
    for r in data:
        keys={m['smiles'] for m in r['missing']}
        for m in r['missing']:
            hist[m['smiles']][m['reason']]+=1
        mols.update(keys)
        if r['n']>=2 and len(keys)==1:solo.update(keys)
    top=[dict(rank=i+1,bare_smiles=k,is_ring=int(k in rc),fragment_count=counts[k],
              molecule_count=mols[k],multi_rescued_by_this_key_alone=solo[k],
              unknown_core=hist[k]['unknown_core'],missing_bare_body=hist[k]['missing_bare_body']) for i,k in enumerate(allkeys)]
    table('missing_cores_top200.csv',top[:200])
    cv={i:rank([t for t in data if fold(t)!=i])[0] for i in range(5)}
    def evaluate(k):
        add=set(allkeys[:k]);ringadd=set(rings[:k]);oof={i:set(keys[:k]) for i,keys in cv.items()}
        def lift(seq,fn):
            baseline=sum(t['full'] for t in seq);hit=sum(rescued(t,fn(t)) for t in seq)
            return dict(**rate(hit,len(seq)),gained=hit-baseline)
        return dict(requested=k,unique_added=len(add),rings_in_top=len(add&set(rings)),
          missing_occurrences_covered=rate(sum(counts[x] for x in add),sum(len(t['missing']) for t in data)),
          multi=lift(multi,lambda r:add),all=lift(data,lambda r:add),
          ring_only_multi=lift(multi,lambda r:ringadd),ring_only_added=len(ringadd),
          five_fold_multi=lift(multi,lambda r:oof[fold(r)]),five_fold_k=[len(oof[i]) for i in range(5)])
    report=dict(rank_universe='clean read_observation successes, all fragment occurrences, quarantine excluded',
        tie_break='frequency descending, canonical isomeric bare SMILES ascending',
        assumptions='All occurrences of an added bare SMILES become available across core IDs. No fit, port or pattern recovery assumed.',
        distinct=len(allkeys),singletons=sum(n==1 for n in counts.values()),ring_distinct=len(rings),ring_occurrences=sum(rc.values()),
        out_of_fold='5 folds by first 8 hex digits of SHA256(InChIKey-14) mod 5. For each held-out fold rank on the other four.',
        curve=[evaluate(k) for k in (0,*Ks)],
        frozen_top500_sha256=hashlib.sha256(('\n'.join(allkeys[:500])+'\n').encode()).hexdigest())
    save('tmp/ranking.json',top)
    return report,allkeys

def official_check(keys):
    # No modification of the frozen ranking. Use the same capped fragment identity
    # as for train, since the old unresolved field contains release core keys.
    import probe
    probe.bank=probe.BareBank.load(B)
    probe.excluded=set(read(A/'VOCAB_LOCK.json')['exceptions'])
    lib=probe.library()
    records=rows(O/'test_manifest.csv')
    tags=[r for r in rows(A/'official_23.csv') if r['historical']=='no_core_id']
    assert len(tags)==13
    chosen=set(keys[:500]);details=[]
    for row in tags:
        i=int(row['id']);source=records[i];assert int(source['id'])==i
        obs=probe.rg.read_observation(lib,DATA/source['ligand'])
        _,missing,*_=probe.extract(obs)
        unknown=[x for x in missing if x['reason']=='unknown_core']
        legacy=[s.split('/',1)[1] for s in json.loads(row['unresolved']) if s.startswith('no_core/')]
        assert sorted(legacy)==sorted(x['raw_key'] for x in unknown) and unknown
        matched=[x for x in unknown if x['smiles'] in chosen]
        details.append(dict(id=i,unknown_count=len(unknown),unknown_matched=len(matched),
             matches_any=bool(matched),matches_all_unknown=len(matched)==len(unknown),
             all_fragment_gaps_covered=rescued(dict(missing=missing),chosen),
             legacy_raw_key_exact=any(k in chosen for k in legacy)))
    return dict(complexes=len(tags),any_match=sum(r['matches_any'] for r in details),
            all_unknown_match=sum(r['matches_all_unknown'] for r in details),
            all_gaps_covered=sum(r['all_fragment_gaps_covered'] for r in details),
            legacy_key_overlap=sum(r['legacy_raw_key_exact'] for r in details),records=details)

def reach(sub):
    pop=[r for r in sub if r['n']>=2 and r['full']]
    assert all(t['checked'] for t in pop)
    def fit(r):return r['fit_max_A']<=.5
    def pairs(r):return r['true_pairs_available']
    def tree(r):return r['true_tree_assignable']
    def count(fn):return rate(sum(bool(fn(r)) for r in pop),len(pop))
    gaps=Counter(reason for t in pop for a,b,reason in t['missing_edges'])
    return dict(n=len(pop),fit_max_A_le_050=count(fit),true_pairs_available=count(pairs),true_tree_assignable=count(tree),
        reference_double_bond_molecules=count(lambda r:r['nonsingle']),strict_pairs=count(lambda r:pairs(r) and not r['nonsingle']),
        strict_tree=count(lambda r:tree(r) and not r['nonsingle']),fit_and_tree=count(lambda r:fit(r) and tree(r)),
        fit_and_strict_tree=count(lambda r:fit(r) and tree(r) and not r['nonsingle']),
        capacity_shortfalls=sum(not t['capacity_ok'] for t in pop),
        strict_eligible_with_fit=sum(fit(t) and not t['nonsingle'] for t in pop),
        strict_eligible_failures=freq(t['reason'] for t in pop if fit(t) and not t['nonsingle']),
        fit_and_strict_pairs=count(lambda r:fit(r) and pairs(r) and not r['nonsingle']),
        fit_and_pairs=count(lambda r:fit(r) and pairs(r)),frozen_dp_comparisons=len(pop),
        max_fit_A_percentiles={str(q):float(__import__('numpy').percentile([r['fit_max_A'] for r in pop],q)) for q in (50,90,95,99,100)} if pop else {},
        endpoint_failure_partition=freq(r['reason'] for r in pop),reference_edges=sum(t['edge_count'] for t in pop),
        individually_missing_edges=sum(gaps.values()),missing_edge_reasons=gaps)
def render(seq,keys):
    result=[]
    ranknum={v:i+1 for i,v in enumerate(keys)}
    for t in seq:
        clean=t['clean'];ok=t['read_ok'];kept=clean and ok
        gap=t.get('missing',[]) if kept else []
        r=dict(train_index=t['id'],elements=int(t['elements']),connected=int(t['connected']),heavy=t['heavy'],
            residual_h=t['residual_h'],sdf_h_change=int(t.get('residual_h_sdf_change',False)),
            overlap='|'.join(t['hits']),clean=int(clean),read_ok=int(ok),reason=t.get('reason',''),
            deco=t.get('deco',''),roundtrip=int(t['roundtrip']) if ok else '',active_sites=t.get('open_sites',''),
            active_directions=t.get('directions',''),N=t.get('n','') if kept else '',fold=fold(t) if kept else '',
            missing_ranks='|'.join(str(ranknum.get(m['smiles'],0)) for m in gap),
            missing_reasons='|'.join(m['reason'] for m in gap),
            cap_fallback=sum(int(m['cap_fallback']) for m in gap),
            all_hit=int(t['full']) if kept else '',fit_max_A=t.get('fit_max_A',''),
            pairs=int(t['true_pairs_available']) if 'true_pairs_available' in t else '',
            tree=int(t['true_tree_assignable']) if 'true_tree_assignable' in t else '',
            reference_double_bonds=t['cross_bond_orders'].count(2) if kept else '',
            capacity_ok=int(t['capacity_ok']) if 'capacity_ok' in t else '',double_checked=int(t.get('checked',False)))
        r.update({k[1:]:t['mods'].get(k,0) if ok else '' for k in LABELS[1:]})
        result.append(r)
    table('molecule_audit.csv',result)

def main():
    rec=sorted(map(json.loads,(P/'tmp/raw.jsonl').read_text().splitlines()),key=lambda r:r['id'])
    assert len(rec)==N and [r['id'] for r in rec]==list(map(int,(P/'train_indices.txt').read_text().split()))
    assert not any('error' in r for r in rec)
    schema=read(P/'SOURCE_SCHEMA.json');n=schema['schemas']['train']['molecules']
    mult=n/N
    basic=[t for t in rec if t['elements'] and t['size'] and t['connected']]
    clean=[t for t in rec if t['clean']]
    read_ok=[t for t in clean if t['read_ok']]
    deco=[t for t in read_ok if t['deco']=='usable']
    assert all(not t['hits'] for t in clean)
    def overlaps(pop):
        return dict(union=sum(bool(t['hits']) for t in pop),**{
            name:dict(any=sum(any(h.startswith(name+'_') for h in r['hits']) for r in pop),
                       **{k:sum(name+'_'+k in r['hits'] for r in pop) for k in ('smiles','inchi14','murcko')})
                       for name in ('official100','val512')})
    f1=dict(sample=N,distinct_inchi14_raw=len({t['group'] for t in rec}),distinct_inchi14_clean=len({t['group'] for t in clean}),element_allowed=['C','N','O','F','P','S','Cl','Br','I'],heavy_range=[8,50],
        failures_nonexclusive={k:sum(not t[k] for t in rec) for k in ('elements','size','connected')},
        residual_H_after_RemoveHs=sum(t['residual_h']>0 for t in rec),
        sdf_H_change_rows=[r['id'] for r in rec if r.get('residual_h_sdf_change')],
        after_elements=sum(t['elements'] for t in rec),after_connected=sum(t['elements'] and t['connected'] for t in rec),
        basic_pass=len(basic),overlap_raw=overlaps(rec),overlap_after_basic=overlaps(basic),overlap_retained=overlaps(clean),
        passed=rate(len(clean),N))
    cd=read(P/'tmp/crossdocked.json')
    classes={}
    for label in LABELS[1:]:
        def occ(seq):return sum(t.get('mods',{}).get(label,0) for t in seq)
        v=occ(deco)
        classes[label]=dict(raw_observed=occ(rec),clean_observed=occ(read_ok),clean_usable=v,
          molecules=sum(label in r['mods'] for r in deco),per_1000_sample=v/N*1000,projected_train=v*mult,
          crossdocked_train_parent_count=cd['per_parent'][label],crossdocked_train_pair_count=cd['per_pair'][label],
          vs_train_parents=v*mult/cd['per_parent'][label],vs_train_pairs=v*mult/cd['per_pair'][label])
    f2=dict(read_observation_raw=rate(sum(t['read_ok'] for t in rec),N),read_observation_clean=rate(len(read_ok),len(clean)),
        failures=[dict(train_index=t['id'],reason=t['reason'],detail=t['detail'],clean=t['clean']) for t in rec if not t['read_ok']],
        open_ring_sites=sum(t['open_sites'] for t in deco),active_directions=sum(t['directions'] for t in deco),
        roundtrip=sum(t['roundtrip'] for t in read_ok),clean_outcomes=freq(t['deco'] for t in read_ok),
        geom_deco=rate(len(deco),N),given_read=rate(len(deco),len(read_ok)),projected_train_deco=len(deco)*mult,
        projected_with_positive=sum(bool(r['mods']) for r in deco)*mult,with_positive=sum(bool(r['mods']) for r in deco),
        frequency=classes,train_parent_denominator=cd['train_parents'],train_pair_denominator=cd['train_pairs'])
    multi=[t for t in read_ok if t['n']>=2]
    groups={k:[r for r in read_ok if band(r['n'])==k] for k in ('single','2-3','4-6','7+')}
    f3=dict(all=fragments(read_ok),multi=fragments(multi),by_n={k:fragments(v) for k,v in groups.items()},
        deco_only=fragments(deco),deco_multi=fragments([t for t in deco if t['n']>=2]),
        unknown_stereo_cap_rows=[t['id'] for t in read_ok if any(m['cap_fallback'] for m in t['missing'])])
    x,keys=expansion(read_ok)
    print('groups',f3['all'],f3['multi'],flush=True)
    print('new keys',len(keys),[(v['requested'],v['multi']['n'],v['five_fold_multi']['n']) for v in x['curve']],flush=True)
    render(rec,keys)
    f4=reach(multi)
    f4['by_n']={k:reach(v) for k,v in groups.items() if k!='single'}
    f4['deco_only']=reach(deco)
    f4['vs_all_multi']=rate(f4['fit_and_strict_tree']['n'],len(multi))
    f4['projected_train_fit_and_strict_tree']=f4['fit_and_strict_tree']['n']*mult
    gap=Counter((min(a,b),max(a,b),reason) for t in multi for a,b,reason in t.get('missing_edges',[]))
    table('port_gaps_top50.csv',[dict(core_a=a,core_b=b,reason=r,edges=v) for (a,b,r),v in
                 sorted(gap.items(),key=lambda x:(-x[1],x[0]))[:50]])
    timing=read(P/'tmp/timing.json')
    timing.update(scan_and_hash_s=schema['scan_and_sha_s'],projected_train_parallel_s=n/timing['mol_per_second'],
      projected_train_with_scan_and_startup_s=schema['scan_and_sha_s']+timing['startup_s']+n/timing['mol_per_second'],
      scope='One first conformer per train row, includes read, identity, partition, fitting and both reachability checks. No cache build or model.')
    print('starting post-ranking official overlap',flush=True)
    x['official_13_top500']=official_check(keys)
    assert keys==[v['bare_smiles'] for v in read(P/'tmp/ranking.json')]
    inputs={q.name:sha(q) for q in [A/'official_23.csv',A/'VOCAB_LOCK.json',A/'release_rows.csv',T/'parents.csv',T/'SPLIT_AUDIT.json',
       O/'test_manifest.csv',B/'bodies_bare_union.pt',B/'BANK_AUDIT.json',F/'code/tree_dp.py',
       D/'sigmadesign6/bare_bank.py',D/'sigmadesign6/chemistry.py',P/'SOURCE_SCHEMA.json',P/'train_indices.txt']}
    save('PROBE_5000.json',dict(inputs=inputs,train_rows=n,train_only=True,funnel1=f1,funnel2=f2,
          funnel3=f3,expansion=x,funnel4=f4,throughput=timing))
    print('complete',f4['fit_and_strict_tree'],x['official_13_top500']['any_match'])
if __name__=='__main__':main()
