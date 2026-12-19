"""Exact quotient search over endpoint atoms and residual pattern sets."""
from common_b import A,oldread,read,state,write,execute
from collections import Counter
from functools import lru_cache
import time
import numpy as np
import witness4 as original
from witness4 import independent_check,Exhausted,M

def tree_search(n,degree,pairs,slot_masks,atoms,hydrogens,limit,patterns=None):
    adj=[set() for _ in range(n)]
    for a,b in pairs:
        adj[a].add(b)
        adj[b].add(a)
    root=min(range(n),key=lambda f:(len(adj[f]),-degree[f],f))
    masks=[-1]*n
    avail=[dict(v) for v in hydrogens]
    rem=list(map(int,degree))
    picked=[]
    conditions=[]
    calls=0
    def spend():
        nonlocal calls
        calls+=1
        if calls>limit:raise Exhausted
    # Stream the first pass (many bags finish at the first representative).
    # Cache an exhausted iterator only at this exact intersection of masks.
    complete={}
    @lru_cache(2048)
    def live(f,mask):
        if patterns is not None and mask.bit_count()*4<len(slot_masks[f]):
            result=np.zeros(len(slot_masks[f]),dtype=bool)
            while mask:
                bit=mask&-mask
                for i in patterns[f][bit.bit_length()-1]:result[i]=True
                mask^=bit
            return result
        return np.fromiter((bool(mask&m) for m in slot_masks[f]),dtype=bool,count=len(slot_masks[f]))

    def representatives(a,b,ma,mb):
        key=a,b,ma,mb
        if key in complete:
            yield from complete[key]
            return
        seen={}
        options=pairs[a,b]
        # Only a member of the growing tree can already have a finite mask.
        if len(options)>64 and (ma!=-1 or mb!=-1):
            f,m,col=(a,ma,0) if ma!=-1 else (b,mb,1)
            options=np.asarray(options)
            options=options[live(f,m)[options[:,col]]]
        for row in options:
            i,j=int(row[0]),int(row[1])
            u,v=ma&slot_masks[a][i],mb&slot_masks[b][j]
            if not u or not v:continue
            k=atoms[a][i],atoms[b][j],u,v
            if k not in seen:
                seen[k]=(*k,i,j)
                yield seen[k]
        if len(complete)<256:complete[key]=tuple(seen.values())

    # Two slots on one multi-H atom can have the same pattern intersection,
    # yet different possible partners. On a slot collision, solve injectivity
    # inside the already chosen classes, never branching twice on a class.
    @lru_cache(4096)
    def choices(f,atom,before,residual):
        # Any slot realizing this key must be in the least significant
        # surviving pattern. The bit test below then enforces all patterns.
        pool=range(len(slot_masks[f])) if patterns is None else patterns[f][(residual&-residual).bit_length()-1]
        return tuple(i for i in pool if atoms[f][i]==atom and before&slot_masks[f][i]==residual)

    @lru_cache(4096)
    def alternatives(a,b,x,y,ma,mb,u,v,first_i,first_j):
        left=choices(a,x,ma,u)
        right=choices(b,y,mb,v)
        if len(left)==len(right)==1:return ((first_i,first_j),)
        opt=np.asarray(pairs[a,b])
        valid=np.isin(opt[:,0],left)&np.isin(opt[:,1],right)
        return tuple((int(i),int(j)) for i,j in opt[valid])

    def repack():
        result=[]
        used=[set() for _ in range(n)]
        def visit(k):
            if k==len(conditions):return True
            a,b,x,y=conditions[k][:4]
            for i,j in alternatives(*conditions[k]):
                if i in used[a] or j in used[b]:continue
                spend()
                used[a].add(i);used[b].add(j)
                result.append([a,b,i,j,int(x),int(y)])
                if visit(k+1):return True
                result.pop()
                used[a].remove(i);used[b].remove(j)
            return False
        return result if visit(0) else None

    def step(group):
        spend()
        if len(group)==n:return True
        front=[]
        for f in sorted(group):
            if rem[f]<1:continue
            for g in sorted(adj[f]-group):
                if len(group)+1<n and sum(rem[h] for h in group)+rem[g]<=2:continue
                a,b=sorted((f,g))
                front.append(((len(adj[g]),-rem[g],len(pairs[a,b]),-rem[f],g,f),a,b,g))
        for _,a,b,g in sorted(front):
            ma,mb=masks[a],masks[b]
            for x,y,u,v,i,j in representatives(a,b,ma,mb):
                if avail[a][x]<1 or avail[b][y]<1:continue
                spend()
                conditions.append((a,b,x,y,ma,mb,u,v,i,j))
                prior=picked[:]
                collision=any((l==a and p==i) or (r==a and q==i) or
                              (l==b and p==j) or (r==b and q==j)
                              for l,r,p,q,_,_ in picked)
                if collision:
                    assignment=repack()
                    if assignment is None:
                        conditions.pop()
                        continue
                    picked[:]=assignment
                else:
                    picked.append([a,b,i,j,int(x),int(y)])
                masks[a],masks[b]=u,v
                avail[a][x]-=1;avail[b][y]-=1;rem[a]-=1;rem[b]-=1
                if step(group|{g}):return True
                conditions.pop()
                picked[:]=prior
                rem[a]+=1;rem[b]+=1;avail[a][x]+=1;avail[b][y]+=1
                masks[a],masks[b]=ma,mb
        return False
    try:
        if step({root}):
            return 'feasible',calls,dict(edges=picked,patterns=[(v&-v).bit_length()-1 for v in masks])
        return 'proven_infeasible',calls,None
    except Exhausted:return 'budget_exceeded',limit,None

class Solver(original.Solver):
    """The layout cap counts the entire original domain before merging."""
    def __init__(self):
        original.R=A
        original.read=oldread
        super().__init__()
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
        st,nodes,w=tree_search(n,degree,pairs,*[[field[t] for t in bag] for field in (self.slots,self.atoms,self.cap)],limit,
            [self.bank.body(k)['patterns'] for k in keys])
        z.update(nodes=nodes,witness=w)
        if w is not None:assert independent_check(self.bank,keys,w)
        return finish(st,{'feasible':'checked','budget_exceeded':'search_cap','proven_infeasible':'exhaustive_search'}[st])

def compare_cases(trials,sol):
    pairs=[]
    for item in trials:
        bag=item['bag']
        keys=tuple(sol.keys[x] for x in bag)
        old=original.Solver.check(sol,bag,25000,True)
        assert old['status']==item['status'] and old['layout_total']==item['layout_total']
        # Warm both domains before clocking the solver pair.
        before=original.Solver.check(sol,bag,25000)
        after=sol(bag,25000)
        assert before['status']==old['status'] and before['nodes']==old['nodes']
        assert before['layout_total']==after['layout_total']
        if before['status']!='budget_exceeded':
            assert after['status']==before['status'],(item['id'],before['status'],after['status'])
        for result in (before,after):
            assert result['nodes']<=25000
            if result['status']=='feasible':
                assert independent_check(sol.bank,keys,result['witness'])
        pairs.append(dict(id=item['id'],bag=bag,old=before,new=after))
    def summary(key):
        data=[r[key] for r in pairs]
        return dict(status=Counter(x['status'] for x in data),
            p95_nodes=float(np.percentile([x['nodes'] for x in data],95)),
            p95_ms=float(np.percentile([x['seconds'] for x in data],95)*1000),
            total_seconds=sum(x['seconds'] for x in data))
    failed=[r for r in pairs if r['old']['status']=='budget_exceeded']
    return dict(n=len(pairs),old=summary('old'),new=summary('new'),contradictions=0,
        independently_checked=True,old_budget=len(failed),recovered=sum(r['new']['status']=='feasible' for r in failed),pairs=pairs)

def development():
    import torch
    assert read('CACHE_AUDIT.json')['pockets']==79541 and not torch.cuda.is_initialized()
    state('1','复核 96 个开发校准袋，测试参考袋暂不访问')
    sol=Solver()
    # Same atom and same residual masks. The first choice blocks the last leaf
    # unless the older class is given its first jointly compatible representative.
    shape=(3,[2,1,1],{(0,1):[(0,0),(1,0)],(0,2):[(0,0)]})
    rest=([[0,0],[0],[0]],[{0:2},{0:1},{0:1}])
    good=tree_search(*shape,[[1,1],[1],[1]],*rest,100)
    bad=tree_search(*shape,[[1,2],[1],[1]],*rest,100)
    assert good[0]=='feasible' and bad[0]=='proven_infeasible'
    dev=compare_cases(oldread('WITNESS_TESTS.json')['development'],sol)
    assert dev['n']==96 and dev['old_budget']==13 and not torch.cuda.is_initialized()
    prior=read('development_review/first.json')['development']
    for earlier,current in zip(prior['pairs'],dev['pairs'],strict=True):
        assert earlier['id']==current['id']
        for k in ('status','witness','layout_total','nodes'):
            assert earlier['new'][k]==current['new'][k],(current['id'],k)
    write('WITNESS_UPGRADE_TESTS.json',dict(development=dev,development_passed=True,reference=None,
        reference_release='after final selection only',multi_slot_conflict=[good,bad],limit=25000,layout_limit=250000,
        key=['atom_x','atom_y','intersection_u','intersection_v'],
        order='first FastLayouts representative, original branch order and layout_total',
        timing='warm identical pair/layout caches, including independent_check, one call per bag per solver',
        nodes='entered states + eligible distinct representatives + any injectivity repair assignments'))
    state('1',f"开发袋复核完成，原 13 个超预算袋中 {dev['recovered']} 个找到复核通过的树")
if __name__=='__main__':execute('1',development)
