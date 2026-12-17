"""CPU-only. Reference candidate trees live here and in the post-hoc scorer only."""
import time, resource, shutil
from itertools import product
import networkx as nx
from panels import *
import assembly
from sigmadesign6.bare_bank import BareBank
OLD=path('OLD')

def support(s,obs,parts,z):
    owner={a:f for f,p in enumerate(parts) for a in p['source_kept']}
    cross=[(a,b) for e in obs.molecule.GetBonds() for a,b in [(e.GetBeginAtomIdx(),e.GetEndAtomIdx())]
           if a in owner and b in owner and owner[a]!=owner[b]]
    assert len(cross)==s.n-1
    maps=[];start=0
    for p in parts:
        ix=p['source_kept']
        required=sorted({a for pair in cross for a in pair if a in ix})
        alternatives=set()
        for order in atom_orders(p['mol'],assembly.reference(p['key'])):
            mp={ix[int(v)]:j+start for j,v in enumerate(order)}
            alternatives.add(tuple((a,mp[a]) for a in required))
        maps.append(sorted(alternatives));start+=len(ix)
    lookup={tuple(sorted(x)):j for j,x in enumerate(s.atoms.tolist())}
    scores=[np.zeros(n) for n in s.count]
    legal=set();supported=[]
    for item in product(*maps):
        mp=dict(x for m in item for x in m)
        edges=[lookup.get(tuple(sorted((mp[a],mp[b])))) for a,b in cross]
        if None not in edges:legal.add(tuple(sorted(edges)))
    for edges in sorted(legal):
        if z.assign(s,list(edges),scores) is not None:supported.append(list(edges))
    return sorted(legal),supported

def graph_meta(s):
    g=nx.Graph()
    g.add_nodes_from(range(s.n))
    for a,b in s.l.pairs.tolist():g.add_edge(s.l.ends[a][0],s.l.ends[b][0])
    return nx.is_connected(g),len(g.edges)

def run():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    audit=read(R/'BANK_AUDIT.json')
    assert audit['chemistry_gate']
    artifacts=R/'tmp/control'
    artifacts.mkdir(exist_ok=True)
    shutil.copyfile(OLD/'panel_selection.csv',artifacts/'panel_selection.csv')
    assembly.R=artifacts
    ids=assembly.build_inputs()
    assembly.R=R
    z=assembly.z
    prev=read(OLD/'TEMPLATE_MAPPING.json')
    fresh=read(artifacts/'TEMPLATE_MAPPING.json')
    assert prev==fresh and len(ids)==49
    assert ids==[q['id'] for q in read(OLD/'ASSEMBLY.json')[::3]]
    old=z.c.m2.bodies
    selected=sorted({p['key'] for parts in prev['fragments'].values() for p in parts})
    control={key:old[key] for key in selected}
    oldrefs={key:z.c.refs[key] for key in selected}
    torch.save(dict(bodies=control,refs=oldrefs),artifacts/'layout.pt')
    lib,_=catalogue()
    _,test=official()
    saved_meta={};rows2=[];refs={}
    cache=OLD/'tmp/official/inputs'
    for i in ids:
        fp=assembly.OUT/'inputs'/f'{i}.pt'
        assert sha(fp)==z.rows[i]['input_sha']
        if cache.exists():
            assert sha(cache/fp.name)==sha(fp),i
        row=z.rows[i]
        saved_meta[i]={k:row[k] for k in ('id','complex','parent','N','stratum','mono','panel','input_sha')}
        obs,parts,_=fragments(lib,test[i])
        assert [p['key'] for p in parts]==list(z.sample(i).keys)
        refs[i]=obs,parts
    write(R/'tmp/sampler_inputs.json',saved_meta)
    bank=BareBank.load(R)
    mismatch=[]
    for k,b in control.items():
        if k not in bank.bodies:raise KeyError(k)
        delta={f:float((b[f]-bank.body(k)[f]).abs().max()) if b[f].numel() else 0.
               for f in ['q','x','edge','attr'] if not torch.equal(b[f],bank.body(k)[f]) and b[f].shape==bank.body(k)[f].shape}
        if delta:mismatch.append(dict(key=k,changes=delta))
        assert torch.equal(b['q'],bank.body(k)['q']),(k,delta)
        assert smi(Chem.Mol(bytes.fromhex(oldrefs[k])))==smi(bank.reference_mol(k))
    z.c.m2=bank.layouts()
    z.c.refs=bank.refs
    z.select_bank(assembly.BASELINE)
    oldgraphs={int(q['id']):q for q in rows(OLD/'candidate_graphs.csv')}
    summary=[];alltrees={}
    for r in prev['summary']:
        i=r['id']
        tick=time.perf_counter()
        s=z.sample(i)
        layout_s=time.perf_counter()-tick
        connected,edges=graph_meta(s)
        tick=time.perf_counter()
        pairs,trees=support(s,*refs[i],z)
        assess_s=time.perf_counter()-tick
        legal,ok=assembly.reachable(s,*refs[i])
        assert (bool(legal),bool(ok))==(bool(pairs),bool(trees))
        alltrees[i]=dict(pair_combinations=pairs,feasible=trees)
        new=dict(r,pairs=len(s.atoms),options=len(s.opt),true_pairs_available=legal,true_tree_assignable=ok)
        summary.append(new)
        rows2.append(dict(id=i,panel=r['panel'],N=s.n,strict=r['strict'],old_edges=r['pairs'],union_edges=len(s.atoms),
            old_fragment_edges=int(oldgraphs[i]['edges']),union_fragment_edges=edges,old_graph_connected=int(oldgraphs[i]['connected']),
            union_graph_connected=int(connected),old_options=r['options'],union_options=len(s.opt),
            old_true_pairs_available=r['true_pairs_available'],union_true_pairs_available=legal,
            old_true_tree_assignable=r['true_tree_assignable'],union_true_tree_assignable=ok,
            pair_combinations=len(pairs),feasible_combinations=len(trees),layout_s=layout_s,reach_s=assess_s))
        print(i,r['pairs'],len(s.atoms),len(s.opt),legal,ok,len(trees),flush=True)
    write(R/'REFERENCE_SUPPORT.json',alltrees)
    table(R/'reachability_compare.csv',rows2)
    write(R/'TEMPLATE_MAPPING.json',dict(summary=summary,fragments=prev['fragments'],note='Fragment entries describe v6-1a keys and prior sources. Union statistics in bank_by_core.csv.'))
    scopes={}
    for name,cond in [('six',lambda r:r['panel']=='unlocked' and r['N']>1),('subset',lambda r:r['panel']=='subset'),
                      ('old_unreachable',lambda r:r['panel']=='subset' and not r['old_true_tree_assignable']),
                      ('old_reachable',lambda r:r['panel']=='subset' and r['old_true_tree_assignable'])]:
        vals=[r for r in rows2 if cond(r)]
        scopes[name]=dict(n=len(vals),**{k:sum(r[k] for r in vals) for k in vals[0] if 'true_' in k},
            recovered=[r['id'] for r in vals if not r['old_true_tree_assignable'] and r['union_true_tree_assignable']],
            lost=[r['id'] for r in vals if r['old_true_tree_assignable'] and not r['union_true_tree_assignable']])
    assert scopes['six']['n']==6 and scopes['six']['old_true_tree_assignable']==0
    assert scopes['subset']['n']==42 and scopes['subset']['old_true_tree_assignable']==31
    audit.update(static_gate=True,reachability=scopes,verified_input_keys=len(selected),geometry_changes=mismatch,
                 layout_max_s=max(r['layout_s'] for r in rows2),reach_max_s=max(r['reach_s'] for r in rows2),
                 max_options=max(r['union_options'] for r in rows2),static_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                 input_manifest=sha(R/'tmp/sampler_inputs.json'),control_sha256=sha(artifacts/'layout.pt'))
    write(R/'BANK_AUDIT.json',audit)
    print('scopes',scopes,flush=True)
if __name__=='__main__':run()
