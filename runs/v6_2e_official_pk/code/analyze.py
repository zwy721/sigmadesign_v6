"""Read the final locked results and compute all case/parent level comparisons."""
from paired_pk import *
from cases_pk import export

def comparisons(layers,groups):
    out={}
    for group in ('all','p1','p2','all_both','p2_both'):
        selected={a:{} for a in SHORT}
        for a in SHORT:
            arr=[(k,v) for k,v in layers[a].items() if k[0] in groups[group]]
            hist=read(OLD/'TRUE_BARE_CONTROL.json')
            valid=[(k,v) for k,v in arr if v['gated']['valid']]
            d=selected[a]
            d['ref_added']=mean(hist[str(k[0])]['ref_added'] for k,v in valid)
            d['ref_qed']=mean(hist[str(k[0])]['ref']['qed'] for k,v in valid)
            d['ref_sa']=mean(hist[str(k[0])]['ref']['sa'] for k,v in valid)
            d['bare_T']=mean(v['bare_tanimoto'] for k,v in valid)
            d['gated_T']=mean(v['gated']['tanimoto'] for k,v in valid)
            d['retained_counts']=dict(higher=sum(v['gated']['tanimoto']>v['bare_tanimoto'] for k,v in valid),
               lower=sum(v['gated']['tanimoto']<v['bare_tanimoto'] for k,v in valid),
               same=sum(v['gated']['tanimoto']==v['bare_tanimoto'] for k,v in valid))
            d['mean_absolute_count_error']=mean(abs(v['gated']['attached']-hist[str(k[0])]['ref_added']) for k,v in valid)
            for tag,test in [('right_topology',1),('wrong_topology',0)]:
                subset=[v['gated'] for k,v in valid if v['topology']==test]
                d[tag]={'n':len(subset),**{k:mean(v[k] for v in subset) for k in CHEM}}
        out[group]=selected
    return out

def reference_support(expo,groups,layers):
    """Join the sealed port feasibility audit only after every sampling decision."""
    src=D/'runs/v6_2b_geom_cache/official_49_static.csv'
    digest=sha(src)
    assert digest=='a7bd3533f33166af7f6c0abad7423c56da579b6aa0da5e19f03373455a57eb88'
    data=[]
    for row in rows(src):
        i=int(row['id'])
        assert row['panel']==expo[i]['panel'] and int(row['N'])==expo[i]['N']
        rec=dict(id=i,panel=row['panel'],N=int(row['N']),both_strict=expo[i]['both_strict'],
                 pairs_available=int(row['support3_pairs']),tree_assignable=int(row['support3_tree']))
        for a in SHORT[:3]:
            items=[layers[a][i,s] for s in (14317,28109,46703)]
            for field in ('topology','success','success_topology'):
                rec[a+'_'+field]=sum(x[field] for x in items)
        data.append(rec)
    assert len(data)==49 and {x['id'] for x in data}==set(expo)
    table(R/'REACHABILITY.csv',data)
    result={}
    for group in ('all','all_both','p1','p2','p2_both'):
        for ok in (1,0):
            batch=[x for x in data if x['id'] in groups[group] and x['tree_assignable']==ok]
            result[group+('_feasible' if ok else '_infeasible')]=dict(
                ids=[x['id'] for x in batch],n=3*len(batch),
                **{k:sum(x[k] for x in batch) for k in data[0] if k.startswith(('C0_','C1b_','Hybrid_'))})
    return dict(source=str(src.relative_to(D)),sha256=digest,bank='support3',groups=result,
        caveat='Fixed reference fragments, links and admissible port assignments. Not an upper bound on graph recovery via other mappings.')

def run():
    assert read(R/'INFERENCE_DONE.json')['training_steps']==0
    assert (R/'logs/EXIT_CODE').read_text().strip()=='0'
    device=read(R/'DEVICE.json')
    assert str(device['pid']) not in (R/'tmp/after.csv').read_text().splitlines()
    assert device['runtime_checked'] and not device['matmul_tf32'] and not device['cudnn_tf32']
    expo,jobs,groups=fixtures()
    layers={a:align(a,jobs,expo) for a in MODELS}
    for k in jobs:
        x,y=layers['Reuse'][k],layers['v6-1a'][k]
        assert all(x[j]==y[j] for j in x if j not in MODES)
    matrix=aggregate(layers,expo,jobs,groups)
    lines=ledger(expo,jobs,layers)
    assert len(lines)==1008
    for group in ('all','p1','p2','all_both','p2_both'):
        print(group,[(a,s['connected'],s['physical'],s['success'],s.get('topology'),s['gated']['e2e_success'],s['gated'].get('strict')) for a,s in matrix[group]['models'].items()])
    assert matrix['all']['models']['v6-1a']['gated']['e2e_success']==111
    assert matrix['all']['models']['v6-2a']['gated']['e2e_success']==107
    paired=controls(groups,layers,expo)
    timing=times()
    percase={}
    for i in expo:
        percase[i]={a:summarize({k:v for k,v in layer.items() if k[0]==i},a) for a,layer in layers.items() if (i,14317) in layer}
    write(R/'BY_CASE.json',percase)
    selected=export(expo,groups,layers,jobs)
    meta=dict(arms=dict(zip(SHORT,NAMES)),seeds=[14317,28109,46703],raw='ungated decoration on deployed W1 decision',
        denominators='All trajectories except chemistry means on RDKit-valid connected outputs. pass3 is per complex.',
        v5='known full fragments on p2 only. Gated columns for v5 are direct final outputs, no new decoration. No bare topology or strict-addition comparison.',
        paired='first minus second. Parent-cluster percentile bootstrap with replacement, variable denominators. Chemistry on jointly valid outputs only.',
        bootstrap_replicates=NBOOT,bootstrap_seed=SEED,exposure='C0 history vs full C1b and Arm A training pools. See EXPOSURE_49.csv.',
        topology='RDKit canonical non-isomeric SMILES of bare core',fingerprint='Morgan r=2, 2048 bits, no chirality',
        failure='overlapping flags. absolute, target, direction require actual measured violations; no edge is not a length error.',
        device=4,worker_released=True,training_steps=0)
    res=dict(method=meta,inputs=read(R/'INPUT_LOCK.json'),exposure=read(R/'EXPOSURE.json'),groups=matrix,
        truth=paired,decoration=comparisons(layers,groups),timing=timing,cases=selected,
        reference_support=reference_support(expo,groups,layers))
    write(R/'RESULTS_PK.json',res)
    print('SDF',selected['files'],selected['max_atom_distance_A'])
if __name__=='__main__':run()
