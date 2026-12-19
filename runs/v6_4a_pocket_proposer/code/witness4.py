"""Finite unknown-tree search. A witness never crosses the assembly interface."""
from base4 import *
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np,time,threading
from inputs import FastLayouts
from sigmadesign5 import templates as tpl
from vocab4 import bank4,tab,M

class Exhausted(Exception):pass

def tree_search(n,degree,pairs,slot_masks,atoms,hydrogens,limit):
    # Branch over cuts of one growing component, rooted deterministically.
    # Every covering tree has at least one crossing of any such cut.
    adj=[set() for _ in range(n)]
    for f,g in pairs:
        adj[f].add(g);adj[g].add(f)
    root=min(range(n),key=lambda f:(len(adj[f]),-degree[f],f))
    masks=[-1]*n
    used=[set() for _ in range(n)]
    avail=[dict(v) for v in hydrogens]
    rem=list(map(int,degree))
    calls=0
    picked=[]
    def spend():
        nonlocal calls
        calls+=1
        if calls>limit:raise Exhausted
    def step(group):
        spend()
        if len(group)==n:return True
        front=[]
        for f in sorted(group):
            if rem[f]<1:continue
            for g in sorted(adj[f]-group):
                # Prefer an extendable branch before exhausting pendant fragments.
                if len(group)+1<n and sum(rem[h] for h in group)+rem[g]<=2:continue
                a,b=sorted((f,g))
                front.append(((len(adj[g]),-rem[g],len(pairs[a,b]),-rem[f],g,f),a,b,g))
        for _,a,b,g in sorted(front):
            for row in pairs[a,b]:
                spend()
                i,j=int(row[0]),int(row[1])
                if i in used[a] or j in used[b]:continue
                x,y=atoms[a][i],atoms[b][j]
                if avail[a][x]<1 or avail[b][y]<1:continue
                ma,mb=masks[a],masks[b]
                u,v=ma&slot_masks[a][i],mb&slot_masks[b][j]
                if not u or not v:continue
                masks[a],masks[b]=u,v
                used[a].add(i);used[b].add(j)
                avail[a][x]-=1;avail[b][y]-=1;rem[a]-=1;rem[b]-=1
                picked.append([a,b,i,j,int(x),int(y)])
                if step(group|{g}):return True
                picked.pop()
                rem[a]+=1;rem[b]+=1;avail[a][x]+=1;avail[b][y]+=1
                used[a].remove(i);used[b].remove(j)
                masks[a],masks[b]=ma,mb
        return False
    try:
        if step({root}):
            return 'feasible',calls,dict(edges=picked,patterns=[(v&-v).bit_length()-1 for v in masks])
        return 'proven_infeasible',calls,None
    except Exhausted:return 'budget_exceeded',limit,None

def independent_check(bank,keys,w):
    # Traverse anew, remap atom indices from offsets, ask the original template implementation.
    n=len(keys);parent=list(range(n));used=[set() for _ in keys];counts=[Counter() for _ in keys]
    assert len(w['edges'])==n-1 and len(w['patterns'])==n
    def find(i):
        while parent[i]!=i:i=parent[i]
        return i
    atoms=[bank.reference_mol(k) for k in keys]
    for u,v,x,y,a,b in w['edges']:
        assert 0<=u<v<n and find(u)!=find(v)
        parent[find(v)]=find(u)
        si=[]
        for f,j,pt in ((u,x,a),(v,y,b)):
            body=bank.body(keys[f])
            assert 0<=j<len(body['tip']) and j not in used[f]
            site=body['site'].tolist().index(pt)
            assert body['offsets'][site]<=j<body['offsets'][site+1]
            counts[f][pt]+=1;used[f].add(j)
            assert counts[f][pt]<=atoms[f].GetAtomWithIdx(pt).GetTotalNumHs()
            si.append(site)
        opts=tpl.legal_options(bank.body(keys[u]),si[0],bank.body(keys[v]),si[1]).numpy()
        assert np.any((opts[:,0]==x)&(opts[:,1]==y)&(opts[:,2]==1))
    assert len({find(f) for f in range(n)})==1
    for f,k in enumerate(keys):
        pid=w['patterns'][f];ps=bank.body(k)['patterns']
        assert used[f] and 0<=pid<len(ps) and used[f].issubset(ps[pid])
    return True

class Solver:
    def __init__(self):
        self.bank=bank4();self.keys=sorted(self.bank.bodies)
        self.layouts=FastLayouts(self.bank.bodies)
        assert sha(R/'core_static.npz')==read('VOCAB_AUDIT.json')['static_sha']
        with np.load(R/'core_static.npz') as d:
            self.mat=d['compatible'];self.deg=d['degree'].tolist();self.rank=d['rank']
        self.slots=[];self.atoms=[];self.cap=[]
        for k in self.keys:
            b=self.bank.body(k);m=self.bank.reference_mol(k)
            maps=[0]*len(b['tip'])
            for p,r in enumerate(b['patterns']):
                for u in r:maps[u]|=1<<p
            self.slots.append(maps)
            self.atoms.append(np.repeat(b['site'].numpy(),np.diff(b['offsets'])).tolist())
            self.cap.append({a.GetIdx():a.GetTotalNumHs() for a in m.GetAtoms()})
    @lru_cache(10000)
    def options(self,x,y):
        blocks=self.layouts.pair_block(self.keys[x],self.keys[y])
        if not blocks:return np.empty((0,2),np.int32)
        return np.concatenate([opt.numpy()[:,:2] for _,_,opt in blocks]).astype('i4')
    def check(self,bag,limit,verify_layout=False):
        start=time.perf_counter()
        z=dict(status=None,reason=None,layout_total=None,nodes=0,witness=None)
        def finish(status,reason):
            z.update(status=status,reason=reason,seconds=time.perf_counter()-start)
            return z
        n=len(bag)
        if not 2<=n<=10:return finish('proven_infeasible','constraint_N')
        if any(not isinstance(x,(int,np.integer)) or not 0<=x<M for x in bag):
            return finish('proven_infeasible','constraint_inactive_token')
        degree=[self.deg[x] for x in bag]
        if min(degree)<1:return finish('proven_infeasible','max_deg_zero')
        if sum(degree)<2*(n-1):return finish('proven_infeasible','insufficient_degree')
        adj=self.mat[np.ix_(bag,bag)]
        reached={0}
        for _ in range(n-1):
            reached.update(np.flatnonzero(adj[list(reached)].any(axis=0)).tolist())
        if len(reached)<n:return finish('proven_infeasible','compatibility_disconnected')
        # Sum the exact FastLayouts blocks, including repeated instances and self-type pairs.
        blocks={(f,g):self.options(bag[f],bag[g]) for f in range(n) for g in range(f+1,n)}
        size=sum(map(len,blocks.values()));z['layout_total']=size
        if size>250000:return finish('budget_exceeded','layout_total')
        keys=tuple(self.keys[x] for x in bag)
        if verify_layout:assert self.layouts.get(keys).total==size
        pairs={k:v for k,v in blocks.items() if len(v)}
        st,nodes,w=tree_search(n,degree,pairs,*[[field[t] for t in bag] for field in (self.slots,self.atoms,self.cap)],limit)
        z.update(nodes=nodes,witness=w)
        if w is not None:assert independent_check(self.bank,keys,w)
        return finish(st,{'feasible':'checked','budget_exceeded':'search_cap','proven_infeasible':'exhaustive_search'}[st])
    def __call__(self,bag,limit,verify_layout=False):
        try:return self.check(bag,limit,verify_layout)
        except Exception as ex:
            write('SOLVER_ERROR.json',dict(status='solver_error',bag=list(map(int,bag)),trace=traceback.format_exc()))
            raise

def probe():
    assert not (R/'ERROR.json').exists()
    sol=Solver()
    xs=tab('train_tokens')+tab('val_select_tokens')
    xs.sort(key=lambda x:digest(20261218,'solver-calibration',x['id']))
    invalid=sol([0,M],1024)
    assert invalid['reason']=='constraint_inactive_token'
    dead=sol([sol.deg.index(0),0],1024)
    assert dead['reason']=='max_deg_zero'
    # Three instances. Hub can attach each leaf individually, but not in the same pattern.
    # Bit 0 represents pattern 0; bit 1 represents pattern 1.
    shape=(3,[2,1,1],{(0,1):[(0,0)],(0,2):[(1,0)]})
    rest=([[0,1],[0],[0]],[{0:1,1:1},{0:1},{0:1}])
    conflict=tree_search(*shape,[[1,2],[1],[1]],*rest,100)
    valid=tree_search(*shape,[[1,1],[1],[1]],*rest,100)
    limit=tree_search(*shape,[[1,1],[1],[1]],*rest,1)
    assert [conflict[0],valid[0],limit[0]]==['proven_infeasible','feasible','budget_exceeded']
    trials=[]
    for x in xs[:96]:
        bag=list(map(int,x['bag'].split()))
        trials.append(dict(id=x['id'],bag=bag,**sol(bag,25000,True)))
    assert any(t['status']=='feasible' for t in trials)
    # 4x measured 95th percentile, capped per proposal to bound repeated independent searches.
    q=int(np.ceil(np.percentile([x['nodes'] for x in trials],95)))
    budget=max(2048,min(25000,4*q))
    config=read('CONFIG.json')
    config.update(search_limit=budget,solver_order='lowest degree root, deterministic cut DFS, directions in FastLayouts order',
        solver_count='one per entered state and examined pair of slots',solver_calibration='96 development bags. clamp(4*ceil(p95 nodes),2048,25000)')
    write('CONFIG.json',config)
    summary=dict(passed=True,budget=budget,calibration_node_p95=q,counts=Counter(t['status'] for t in trials),
        p95_seconds=float(np.percentile([t['seconds'] for t in trials],95)),invalid=invalid,isolated=dead,
        joint_conflict=conflict,synthetic_feasible=valid,budget_exceeded=limit,development=trials)
    write('WITNESS_TESTS.json',summary)
    print({k:summary[k] for k in ('budget','counts','p95_seconds')})
if __name__=='__main__':execute('0-witness',probe)
