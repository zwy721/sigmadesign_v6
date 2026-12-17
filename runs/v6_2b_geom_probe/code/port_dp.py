"""Exact Boolean tree messages with atom-order symmetry. Never enumerate a global product in the main algorithm."""
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace
from itertools import product
import numpy as np
from sigmadesign5.templates import legal_options,LENGTH_TOLERANCE
import tree_dp

def bind(bank):
    global bodies,sites,capacity
    bodies=bank.bodies
    sites={k:{atom:s for s,atom in enumerate(body['site'].tolist())} for k,body in bodies.items()}
    capacity={k:tuple(a.GetTotalNumHs() for a in bank.reference_mol(k).GetAtoms()) for k in bodies}

@lru_cache(16384)
def options(x,a,y,b):
    if a not in sites[x] or b not in sites[y]:return 'no_anchor',None
    aa,bb=sites[x][a],sites[y][b]
    opts=legal_options(bodies[x],aa,bodies[y],bb).numpy()[:,:2]
    if len(opts):return 'legal',opts
    def get(k,i):
        u,v=bodies[k]['offsets'][i:i+2]
        return bodies[k]['codes'][u:v].numpy()
    l,r=get(x,aa),get(y,bb)
    single=(l[:,None,0]==1)&(r[None,:,0]==1)
    if not single.any():return 'no_single',None
    if not (single&(l[:,None,1]==r[None,:,2])&(l[:,None,2]==r[None,:,1])).any():
        return 'no_reciprocal_kind',None
    return 'length_mismatch',None

@lru_cache(8192)
def local(k,atoms):
    if any(a not in sites[k] or capacity[k][a]<count for a,count in Counter(atoms).items()):
        return ()
    b=bodies[k]
    p=SimpleNamespace(site_by_direction={0:np.repeat(np.arange(len(b['site'])),np.diff(b['offsets'])).tolist()},
                      patterns={0:b['patterns']})
    return tree_dp.matching(p,0,tuple(sites[k][a] for a in atoms))

def brute(keys,adj,ends,ways):
    # Independent check against frozen max-sum DP across global symmetry maps.
    n=len(keys)
    p=SimpleNamespace(patterns={f:bodies[k]['patterns'] for f,k in enumerate(keys)},
        site_by_direction={f:np.repeat(np.arange(len(bodies[k]['site'])),np.diff(bodies[k]['offsets'])).tolist() for f,k in enumerate(keys)})
    pairs=False
    for seq in product(*ways):
        p.ends={};p.options={};cap=True
        for e,(f,g) in enumerate(ends):
            a,b=seq[f][adj[f].index(e)],seq[g][adj[g].index(e)]
            _,opt=options(keys[f],a,keys[g],b)
            if opt is None:break
            p.ends[e]=((f,sites[keys[f]][a]),(g,sites[keys[g]][b]))
            p.options[e]=opt
        else:
            pairs=True
            if len(ends)!=n-1:continue
            if any(cnt>capacity[keys[f]][a] for f,row in enumerate(seq) for a,cnt in Counter(row).items()):continue
            found,_=tree_dp.solve(p,list(p.ends),{e:np.zeros(len(v)) for e,v in p.options.items()})
            if found is not None:return True,True
    return pairs,False

def diagnose(parts,links,check):
    # Each link is (fragment f, f local retained atom, fragment g, g local retained atom, bond type).
    keys=[p['key'] for p in parts];n=len(keys)
    ends=[]; adj=[[] for _ in keys];anchors=[[] for _ in keys]
    for e,(f,a,g,b,t) in enumerate(links):
        assert f!=g
        ends.append((f,g))
        for h,c in ((f,a),(g,b)):
            adj[h].append(e);anchors[h].append(c)
    assert all(adj)
    ways=[sorted({tuple(map(int,np.argsort(order)[ix])) for order in p['orders']})
          for p,ix in zip(parts,anchors)]
    cap_ok=all(any(all(capacity[keys[f]][a]>=cnt for a,cnt in Counter(row).items())
                   for row in maps) for f,maps in enumerate(ways))
    failures=Counter()
    reachable=[]
    gaps=[]
    for e,(f,g) in enumerate(ends):
        left={w[adj[f].index(e)] for w in ways[f]}
        right={w[adj[g].index(e)] for w in ways[g]}
        legal={}
        reasons=set()
        for a,b in product(left,right):
            reason,opt=options(keys[f],a,keys[g],b)
            if opt is None:reasons.add(reason)
            else:legal[a,b]=opt
        if not legal:
            reason=next(r for r in ('length_mismatch','no_reciprocal_kind','no_single','no_anchor') if r in reasons)
            failures[reason]+=1
            gaps.append([keys[f],keys[g],reason])
        reachable.append(legal)
    def message(f,inc):
        edges=adj[f]
        children={}
        for i,e in enumerate(edges):
            if e==inc:continue
            u,v=ends[e];g=u if v==f else v
            cp,ct=message(g,e)
            # Map each matching child anchor or direction to the set admitted at this node.
            pa=set();di=set()
            for ab,opts in reachable[e].items():
                side=int(v==f)
                if ab[1-side] in cp:pa.add(ab[side])
                if ct:
                    ok=np.isin(opts[:,1-side],list(ct))
                    di.update(opts[ok,side].tolist())
            children[i]=(pa,di)
        ret_pair=set();ret_tree=set()
        for row in ways[f]:
            if any(row[i] not in pa for i,(pa,di) in children.items()):continue
            ret_pair.add(row[edges.index(inc)] if inc is not None else True)
            mat=local(keys[f],row)
            if not len(mat):continue
            for i,(_,di) in children.items():
                mat=mat[np.isin(mat[:,i],list(di))]
                if not len(mat):break
            if len(mat):
                if inc is None:return ret_pair,{True}
                ret_tree.update(mat[:,edges.index(inc)].tolist())
        return ret_pair,ret_tree
    is_tree=len(ends)==n-1
    if failures:pa=tr=False
    elif not is_tree:pa,tr=brute(keys,adj,ends,ways)
    else:
        pair,tree=message(0,None)
        pa,tr=bool(pair),bool(tree)
    if check:
        assert (pa,tr)==brute(keys,adj,ends,ways)
    assert not tr or (pa and cap_ok)
    # v6-2a asks about endpoint connectivity. Report unsupported bond orders separately.
    nonsingle=sum(t!=1 for *_,t in links)
    reason=('non_tree' if not is_tree else 'missing_pair' if failures else 'symmetry_conflict' if not pa else
            'joint_pattern_or_capacity' if not tr else 'assignable')
    return dict(true_pairs_available=pa,true_tree_assignable=tr,reason=reason,nonsingle=nonsingle,capacity_ok=cap_ok,
                edge_count=len(ends),missing_edges=gaps,checked=check)
