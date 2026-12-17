"""Post-hoc chemistry and port reachability diagnostics. No sampling or model calls."""
from decorate import compare,props
from panels import *
from statistics import mean
import networkx as nx

def main():
    src=F/'official/structures/M2_OPEN_W1_TRIG.sdf'
    hashes=dict((name,h) for h,name in (line.split('  ',1) for line in (F/'DELIVERABLES.sha256').read_text().splitlines()))
    assert sha(src)==hashes['./official/structures/M2_OPEN_W1_TRIG.sdf']
    molecules=list(Chem.SDMolSupplier(str(src),sanitize=True,removeHs=False,strictParsing=True))
    assert len(molecules)==231 and all(m is not None for m in molecules)
    mols={m.GetProp('_Name'):m for m in molecules}
    assert len(mols)==231
    records=read(R/'E2E_TRAJECTORIES.json')['trajectories']
    mapping={int(v['id']):v for v in read(R/'TEMPLATE_MAPPING.json')['summary']}
    data=rows(OFF/'test_manifest.csv')
    results=[]
    for r in records:
        if r['panel']!='subset':continue
        i=r['id'];seed=r['seed']
        truth=Chem.MolFromSmiles(data[i]['canonical'])
        m=mols[f'M2_OPEN_W1_TRIG_{i}_{seed}']
        connected=int(len(Chem.GetMolFrags(m))==1)
        assert connected==r['v5']['connected']
        q=dict(id=i,seed=seed,assignable=mapping[i]['true_tree_assignable'],crop=mapping[i]['crop'],ref=props(truth),
             full_connected=connected,bare_connected=r['bare']['connected'],full_success=r['v5']['success'],bare_success=r['bare']['success'],
             full=compare(m,truth) if connected else {},raw={},gated={})
        for tag in ('raw','gated'):
            if r[tag].get('valid'):q[tag]={key:r[tag][key] for key in q['full'] or ('qed','sa','tanimoto','exact','exact_2d')}
        q['reasons']=[k for k in ['pocket_clashes','nonbond_clashes','bad_length','bad_direction'] if r['bare'][k]]
        q['reasons']+=[k for k in ['connected','valid','region_ok'] if not r['bare'][k]]
        results.append(q)
    d=dict(archive_sha256=sha(src),records=results)
    for name,gg in [('connected_both',[q for q in results if q['full'] and q['gated']]),
                    ('passed_both',[q for q in results if q['full_success'] and q['bare_success']])]:
        e=dict(n=len(gg))
        for k in ('ref','full','raw','gated'):
            e[k]={key:(sum if 'exact' in key else mean)(q[k][key] for q in gg) for key in gg[0][k]}
        d[name]=e
    lost=[q for q in results if q['full_success'] and not q['bare_success']]
    d.update(lost=len(lost),unassignable_lost=sum(not q['assignable'] for q in lost),crop_lost=sum(q['crop']>0 for q in lost),
             lost_reasons=Counter(k for q in lost for k in q['reasons']))
    print(d['connected_both'],d['passed_both'],d['lost_reasons'],d['unassignable_lost'])
    write(R/'PAIRED_CHEMISTRY.json',d)
    from sigmadesign5.connection_input import Layouts
    m=read(R/'TEMPLATE_MAPPING.json')
    bank=torch.load(F/'bodies_clean.pt',map_location='cpu',weights_only=True)
    layout=Layouts(bank)
    pairs=[]
    for num,parts in m['fragments'].items():
        # Cropping preserves all candidate indices, compatibility codes and patterns.
        keys=[p.get('donor',p['key']) for p in parts]
        l=layout.get(tuple(keys))
        assert len(l.pairs)==mapping[int(num)]['pairs']
        g=nx.Graph();g.add_nodes_from(range(len(keys)))
        for a,b in l.pairs.tolist():g.add_edge(l.ends[a][0],l.ends[b][0])
        pairs.append(dict(id=int(num),connected=int(nx.is_connected(g)),components=nx.number_connected_components(g),
                          edges=len(g.edges),isolated_fragments=json.dumps(list(nx.isolates(g)) if len(keys)>1 else [])))
    print([r for r in pairs if not r['connected']])
    table(R/'candidate_graphs.csv',pairs)
if __name__=='__main__':main()
