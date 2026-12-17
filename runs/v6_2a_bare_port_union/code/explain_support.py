"""Independent CPU checks of mapping limits. No model calls or sampler state edits."""
import itertools
from collections import Counter
from load_frozen import *
from sigmadesign6.bare_bank import bare_fragment,tally,validate_body
from sigmadesign5.templates import MERGE_ANGSTROM, LENGTH_TOLERANCE
import tree_dp

def port_reason(s,a,b):
    candidates={}
    for atom in (a,b):
        sites=torch.where(s.l.site_atom==atom)[0]
        if not len(sites):return 'no_anchor'
        f=int(s.f[atom]);body=s.l.bodies[f]
        loc=s.l.ends[int(sites[0])][1]
        lo,hi=body['offsets'][loc:loc+2]
        candidates[atom]=(body['codes'][lo:hi].numpy(),np.linalg.norm(
            (body['tip'][lo:hi]-body['q'][body['site'][loc]]).numpy(),axis=1))
    x,l=candidates[a];y,r=candidates[b]
    mask=(x[:,None,0]==1)&(y[None,:,0]==1)
    if not mask.any():return 'no_single_bond'
    mask&=(x[:,None,1]==y[None,:,2])&(x[:,None,2]==y[None,:,1])
    if not mask.any():return 'no_reciprocal_kind'
    if not (mask&(np.abs(l[:,None]-r[None,:])<=LENGTH_TOLERANCE)).any():return 'length_mismatch'
    return 'legal'

def diagnose(s,obs,parts,z):
    owner={a:f for f,p in enumerate(parts) for a in p['source_kept']}
    cross=[(a,b) for e in obs.molecule.GetBonds() for a,b in [(e.GetBeginAtomIdx(),e.GetEndAtomIdx())]
           if a in owner and b in owner and owner[a]!=owner[b]]
    maps=[];start=0
    for p in parts:
        ix=p['source_kept'];required=sorted({a for pair in cross for a in pair if a in ix})
        alternatives=set()
        for order in atom_orders(p['mol'],assembly.reference(p['key'])):
            mp={ix[int(v)]:j+start for j,v in enumerate(order)}
            alternatives.add(tuple((a,mp[a]) for a in required))
        maps.append(sorted(alternatives));start+=len(ix)
    lookup={tuple(sorted(x)):j for j,x in enumerate(s.atoms.tolist())}
    link_info=[]
    for a,b in cross:
        fa,fb=owner[a],owner[b]
        opts=sorted({(dict(v)[a],dict(w)[b]) for v,w in itertools.product(maps[fa],maps[fb])})
        reason=Counter(port_reason(s,u,v) for u,v in opts)
        count=sum(tuple(sorted(pair)) in lookup for pair in opts)
        assert count==reason['legal']
        link_info.append(dict(fragments=[fa,fb],keys=[s.keys[fa],s.keys[fb]],legal=count,reasons=reason))
    weights=[np.zeros(n) for n in s.count];legal=set();supported=[];failures=[]
    for item in itertools.product(*maps):
        mp=dict(x for m in item for x in m)
        endpoints=[lookup.get(tuple(sorted((mp[a],mp[b])))) for a,b in cross]
        if None not in endpoints:legal.add(tuple(sorted(endpoints)))
    for edges in sorted(legal):
        if z.assign(s,list(edges),weights) is not None:
            supported.append(list(edges));continue
        bad=[]
        for f,key in enumerate(s.keys):
            adj=[e for e in edges if f in s.f[s.atoms[e]].tolist()]
            if not adj:continue
            selected=z.assign(s,adj,weights)
            if selected is None:
                bad.append(dict(fragment=f,key=key,edges=adj,capacity_ok=z.capacity(s,adj)))
        failures.append(dict(edges=edges,unassignable_stars=bad))
    return dict(links=link_info,complete_pair_sets=len(legal),feasible=supported,failed_assignments=failures,
        edge_atoms=s.atoms.tolist(),fragment_of_atom=s.f.tolist())

def main(which):
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    ids=init(which)
    z=assembly.z
    lib,_=catalogue()
    _,test=official()
    metrics={int(q['id']):q for q in rows(R/'reachability_compare.csv')}
    original=read(OLD/'TEMPLATE_MAPPING.json')
    by_id={}
    for i in ids:
        s=z.sample(i)
        obs,parts,_=fragments(lib,test[i])
        q=diagnose(s,obs,parts,z)
        name='old' if which=='control' else 'union'
        assert int(bool(q['feasible']))==int(metrics[i][name+'_true_tree_assignable'])
        assert int(bool(q['complete_pair_sets']))==int(metrics[i][name+'_true_pairs_available'])
        by_id[i]=q
        if not q['feasible']:
            print(which,i,'missing',[a for a in q['links'] if not a['legal']][:2],
                  'conflicts',q['failed_assignments'][:1],flush=True)
    write(R/('LINK_DIAGNOSTICS_'+which+'.json'),by_id)
if __name__=='__main__':
    import sys
    main(sys.argv[1])
