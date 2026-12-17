"""Tree CSP over all chiral-preserving atom orders, without any model scores.

For each node keep a relation on its incident directions. Each row ends in a
joint-pattern index and an order-group index. Tree messages prune exactly those
rows which cannot extend to a global labeling. On a tree both sweeps suffice.
"""
from shared import *
from itertools import product
import tree_dp

def setup():
    global banks,sites,atoms,capacity
    audit=read(Q/'EXPANSION.json')
    banks=[BareBank.load(B)]
    for k,f in [('support2','bodies_bare_geom_support2.pt'),('support3','bodies_bare_geom_union.pt')]:
        assert sha(H/f)==audit[k]['sha256']
        bank=BareBank(torch.load(H/f,map_location='cpu',weights_only=True),banks[0].refs)
        assert all(not b['x'][:,9].any() for b in bank.bodies.values())
        banks.append(bank)
    sites=[];atoms=[];capacity={}
    for bank in banks:
        sites.append({k:{a:s for s,a in enumerate(b['site'].tolist())} for k,b in bank.bodies.items()})
        atoms.append({k:np.repeat(b['site'].numpy(),np.diff(b['offsets'])) for k,b in bank.bodies.items()})
    for k in banks[0].bodies:
        capacity[k]=[a.GetTotalNumHs() for a in banks[0].reference_mol(k).GetAtoms()]

@lru_cache(28000)
def opts(t,k,a,h,b):
    if a not in sites[t][k] or b not in sites[t][h]:return np.empty((0,2),dtype=int)
    return tpl.legal_options(banks[t].body(k),sites[t][k][a],banks[t].body(h),sites[t][h][b]).numpy()[:,:2]

@lru_cache(24000)
def states(t,k,aa):
    if any(a not in sites[t][k] or n>capacity[k][a] for a,n in Counter(aa).items()):return ()
    dest=atoms[t][k];rows=[]
    for i,pat in enumerate(banks[t].body(k)['patterns']):
        if len(pat)<len(aa):continue
        cand=defaultdict(list)
        for j in pat:cand[int(dest[j])].append(j)
        for seq in product(*(cand[a] for a in aa)):
            if len(set(seq))==len(seq):rows.append((*seq,i))
    if not rows:return ()
    arr=np.array(rows,dtype=np.int32)
    # Per direction tuple keep one row for DP. All compatible patterns are
    # recoverable by intersecting their inverted lists in the fixed bank.
    return arr[np.sort(np.unique(arr[:,:-1],axis=0,return_index=True)[1])]

def geometry(parts,xyz):
    geom=[]
    for k,ids,order in parts:
        q=banks[0].body(k)['q'].numpy().astype(float)
        pos=xyz[ids].astype(float)
        center=pos.mean(0);u=pos[np.asarray(order)]-center
        rots=tpl.alignment(np.broadcast_to(q,u.shape),u)
        err=np.sqrt(np.square(q@rots-u).sum(2).mean(1))
        finite(err,rots,center)
        geom.append((err,rots.transpose(0,2,1),center))
    return geom

def problem(rec):
    parts=rec['parts'];links=rec['links'];n=len(parts)
    assert len(links)==n-1 and n>=2
    keys=[];adj=[[] for _ in parts];aa=[[] for _ in parts];ends=[]
    for e,(f,a,g,b,t) in enumerate(links):
        ends.append(((f,len(adj[f])),(g,len(adj[g]))))
        adj[f].append(e);adj[g].append(e);aa[f].append(a);aa[g].append(b)
    ways=[]
    for i,(k,_,orders) in enumerate(parts):
        keys.append(k);m=defaultdict(list)
        for o,ix in enumerate(np.argsort(orders,axis=1)[:,aa[i]]):
            m[tuple(ix.tolist())].append(o)
        ways.append(list(m.items()))
    assert BAD not in keys
    plan=[];visited={0}
    def visit(f):
        for j,e in enumerate(adj[f]):
            (u,a),(v,b)=ends[e]
            g,l=(v,b) if u==f else (u,a)
            if g not in visited:
                visited.add(g);plan.append((f,j,g,l));visit(g)
    visit(0);assert len(visited)==n
    return Obj(parts=parts,ways=ways,adj=adj,keys=keys,plan=plan,ends=ends)

def compile_problem(p,t):
    mats=[]
    for k,ways in zip(p.keys,p.ways):
        z=[]
        for g,(atoms0,_) in enumerate(ways):
            a=states(t,k,atoms0)
            if len(a):z.append(np.column_stack([a,np.full(len(a),g,dtype=np.int32)]))
        if not z:return None
        mats.append(z[0] if len(z)==1 else np.concatenate(z))
    plan=[]
    for f,j,g,l in p.plan:
        left={a[j] for a,_ in p.ways[f]};right={a[l] for a,_ in p.ways[g]}
        op=[opts(t,p.keys[f],a,p.keys[g],b) for a,b in product(left,right)]
        edges=op[0] if len(op)==1 else np.concatenate(op)
        if not len(edges):return None
        plan.append((f,j,g,l,edges[:,0],edges[:,1]))
    return Obj(t=t,mat=mats,plan=plan,n=[len(atoms[t][k]) for k in p.keys])

def support(n,u,left,right):
    mark=np.zeros(n,dtype=bool)
    mark[u]=True
    return right[mark[left]]

def restrict(rows,col,n,ids):
    mark=np.zeros(n,dtype=bool);mark[ids]=True
    return rows[mark[rows[:,col]]]

def sweep(z,groups=None,both=False):
    if z is None:return None
    mat=z.mat.copy()
    if groups is not None:
        for f,valid in enumerate(groups):
            if not valid.all():
                mat[f]=mat[f][valid[mat[f][:,-1]]]
                if not len(mat[f]):return None
    for f,j,g,l,x,y in reversed(z.plan):
        mat[f]=restrict(mat[f],j,z.n[f],support(z.n[g],mat[g][:,l],y,x))
        if not len(mat[f]):return None
    if both:
        for f,j,g,l,x,y in z.plan:
            mat[g]=restrict(mat[g],l,z.n[g],support(z.n[f],mat[f][:,j],x,y))
            assert len(mat[g])
    return mat

def choose(p,z,geom,mat,valid_orders):
    # Deterministic low-residual witness. Equivalent states compactly represent
    # all solutions, with cross-edge constraints from legal_options.
    orderids=[];cost=[]
    for f,ways in enumerate(p.ways):
        ix=np.array([min(group,key=lambda o:geom[f][0][o]) for _,group in ways])
        orderids.append(ix);cost.append(geom[f][0][ix])
    def best(f,rows):
        return rows[np.argmin(cost[f][rows[:,-1]])]
    sel={0:best(0,mat[0])}
    for f,j,g,l,x,y in z.plan:
        sel[g]=best(g,restrict(mat[g],l,z.n[g],y[x==sel[f][j]]))
    maps=[];rots=[];centers=[];res=[];labels=[];order_maps=[]
    for f,(k,ids,orders) in enumerate(p.parts):
        row=sel[f];idx=orderids[f][row[-1]];err,rot,center=geom[f]
        res.append(err[idx]);rots.append(rot[idx]);centers.append(center)
        maps.append(np.asarray(ids)[orders[idx]].tolist())
        order_maps.append([[np.asarray(ids)[orders[o]].tolist() for o in group if valid_orders[f][o]]
                           for a,group in p.ways[f]])
        labels.append(row.tolist())
    edges=[]
    for (f,j),(g,l) in p.ends:
        a=int(atoms[z.t][p.keys[f]][sel[f][j]]);b=int(atoms[z.t][p.keys[g]][sel[g][l]])
        edges.append([f,a,g,b,int(sel[f][j]),int(sel[g][l])])
    assert max(res)<=.5
    return dict(keys=p.keys,source_map=maps,R0=np.asarray(rots,dtype='f4'),T0=np.asarray(centers,dtype='f4'),
        fit_max_A=float(max(res)),fit_rmsd=np.asarray(res),edges=edges,chosen_states=labels,
        order_groups=order_maps,legal_states=[a.astype('i4',copy=False) for a in mat])

def topology(r):
    p=problem(r)
    compiled=[compile_problem(p,t) for t in (0,1,2)]
    flags=[sweep(c) is not None for c in compiled]
    assert not flags[0] or flags[2]
    assert not flags[2] or flags[1]
    return p,compiled,flags

def pose(top,xyz):
    p,compiled,flags=top
    geom=geometry(p.parts,xyz)
    minimum=float(max(g[0].min() for g in geom))
    if minimum>.50 or len(p.keys)>12:return minimum,[False]*3,None
    valid=[err<=.5 for err,_,_ in geom]
    vg=[np.array([bool(ok[ids].any()) for _,ids in ways]) for ok,ways in zip(valid,p.ways)]
    fits=[];answer=None
    for t,c in enumerate(compiled):
        if not flags[t]:fits.append(False);continue
        if t!=2 and all(v.all() for v in vg):fits.append(True);continue
        m=sweep(c,vg,both=t==2)
        fits.append(m is not None)
        if t==2 and m is not None:answer=choose(p,c,geom,m,valid)
    assert not fits[0] or fits[2]
    assert not fits[2] or fits[1]
    return minimum,fits,answer

def layout_assign(layout,edges):
    lookup={tuple(sorted([layout.ends[i],layout.ends[j]])):e for e,(i,j) in enumerate(layout.pairs.tolist())}
    ends={};options={};w={}
    for f,a,g,b,*_ in edges:
        aa=layout.bodies[f]['site'].tolist().index(a)
        bb=layout.bodies[g]['site'].tolist().index(b)
        pair=tuple(sorted([(f,aa),(g,bb)]))
        e=lookup[pair]
        ends[e]=pair
        options[e]=layout.options[e][:,:2].numpy()-[layout.candidate_offsets[h] for h,s in pair]
        w[e]=np.zeros(len(options[e]))
    prob=Obj(ends=ends,options=options,patterns={i:b['patterns'] for i,b in enumerate(layout.bodies)},
        site_by_direction={i:np.repeat(np.arange(len(b['site'])),np.diff(b['offsets'])).tolist() for i,b in enumerate(layout.bodies)})
    found,_=tree_dp.solve(prob,list(ends),w)
    assert found is not None and len(found)==len(edges)==len(layout.bodies)-1
