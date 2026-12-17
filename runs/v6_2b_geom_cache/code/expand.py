"""Freeze existing representatives. Count independent training fragment instances, not symmetry copies."""
from shared import *
from scipy.spatial import cKDTree
from sigmadesign.joint.release_templates import load
from sigmadesign6.bare_bank import validate_body
from itertools import chain
def sources():
    for r in records('geom_train.partitions'):
        if r.get('fit',1)>.35:continue
        assert r['full'] and r['tree'] and r['all_single'] and r['n']>=2
        assert not hits(r['fp'],blocked) and all(k!=BAD for k,_,_ in r['parts'])
        yield r

@lru_cache(16000)
def refdata(k,ord0):
    m=old.reference_mol(k)
    return Chem.RenumberAtoms(m,np.argsort(ord0).tolist())

def project(r):
    out=[];stats=Counter()
    xyz=r['xyz'];parts=r['parts'];conditions=r['conditions']
    bound=defaultdict(list)
    for f,a,g,b,t in r['links']:
        assert t==1
        i=parts[f][1][a];j=parts[g][1][b]
        bound[f].append((a,i,j));bound[g].append((b,j,i))
    for f,(k,ids,orders) in enumerate(parts):
        src=xyz[ids];center=src.mean(0);src=src-center
        q=qs[k];orders=np.asarray(orders)
        rots=tpl.alignment(src[orders],np.broadcast_to(q,src[orders].shape))
        err=np.sqrt(np.square(src[orders]@rots-q).sum(2).mean(1))
        finite(err,rots)
        assert err.min()<=.350000001
        core=Obj(ports=[Obj(anchor=a,dummy=xyz[j]-center) for a,i,j in bound[f]])
        mol=refdata(k,tuple(orders[0]))
        stats['instances']+=1
        accepted=False
        for order,rot,d in zip(orders,rots,err):
            stats['alignments']+=1
            if not tpl._compatible_order(core,mol,src,q,order,rot,d,d-err.min(),len(orders)>1):
                stats['m2_rejected']+=1;continue
            if d>.35:
                stats['alternate_fit_rejected']+=1;continue
            state=[];inv=np.argsort(order)
            for a,i,j in bound[f]:
                anchor=int(inv[a])
                point=q[anchor]+(xyz[j]-xyz[i])@rot
                near=neighbors[k][anchor]
                if near and np.linalg.norm(point-q[near],axis=1).min()<1.600001:break
                state.append((anchor,code[conditions[i]],code[conditions[j]],*point.tolist()))
            else:
                accepted=True
                out.append((k,f,state))
                stats['accepted']+=1
                continue
            stats['clash_rejected']+=1
        if not accepted:stats['instances_no_alignment']+=1
    return r['i'],stats,out

def cluster(k):
    b=old.body(k)
    src=observations[k]
    entries=[];known=defaultdict(list)
    for s,a in enumerate(b['site'].tolist()):
        lo,hi=b['offsets'][s:s+2]
        for j in range(lo,hi):
            bond,u,v=b['codes'][j].tolist()
            if bond==1:known[a,u,v].append(j)
            entries.append((a,b['tip'][j].tolist(),[bond,u,v],b['desc'][j].tolist(),b['origins'][j]))
    base=len(entries)
    groups=defaultdict(list)
    inst=[];deg=[]
    for idx,(i,f,state) in enumerate(src):
        inst.append(i*256+f)
        assert 0<=f<256
        deg.append(len(state))
        for a,u,v,x,y,z in state:groups[a,u,v].append((idx,x,y,z))
    positions=np.cumsum([0]+deg)
    assigned=np.full(int(positions[-1]),-1,dtype='i4');cursor=positions[:-1].copy()
    support={};instance=np.array(inst,dtype='i8')
    for (a,u,v),items in sorted(groups.items()):
        data=np.asarray(items)
        points=data[:,1:]
        idx=data[:,0].astype('i8')
        flags=np.full(len(points),-1,dtype='i4')
        tree=cKDTree(points)
        def take(point,j):
            use=np.asarray(tree.query_ball_point(point,tpl.MERGE_ANGSTROM),dtype='i8')
            use=use[flags[use]<0]
            flags[use]=j
            return use
        for j in known[a,u,v]:take(entries[j][1],j)
        for h in np.flatnonzero(flags<0):
            if flags[h]>=0:continue
            j=len(entries)
            used=take(points[h],j)
            support[j]=len(np.unique(instance[idx[used]]))
            i,f,_=src[idx[h]]
            entries.append((a,points[h].tolist(),[1,u,v],tpl.descriptor(kinds[u],kinds[v]),
                dict(kind='GEOM_train',record_id=i,conformer_id=0,slot=f,port=int(a),support=support[j])))
        assert (flags>=0).all()
        # A donor can use several directions with identical anchor and chemical type.
        pos=cursor[idx]
        if len(pos)>1:
            for shift in range(1, max(deg,default=1)):
                if shift>=len(pos):break
                dup=idx[shift:]==idx[:-shift]
                if not dup.any():break
                pos[shift:]+=dup
        assigned[pos]=flags
        np.add.at(cursor,idx,1)
    assert (assigned>=0).all() and np.array_equal(cursor,positions[1:])
    pats=Counter();last={};repeated=0
    for i,instance_id in enumerate(inst):
        state=tuple(sorted(assigned[positions[i]:positions[i+1]].tolist()))
        if len(set(state))!=len(state):repeated+=1;continue
        if last.get(state)!=instance_id:
            pats[state]+=1;last[state]=instance_id
    del groups
    result=[]
    for threshold in (2,3):
        byanchor=defaultdict(list)
        for j,row in enumerate(entries):
            if j<base or support[j]>=threshold:byanchor[row[0]].append(j)
        anchors=b['site'].tolist()+sorted(set(byanchor)-set(b['site'].tolist()))
        keep=list(chain.from_iterable(byanchor[a] for a in anchors))
        new={j:n for n,j in enumerate(keep)}
        legacy=[tuple(sorted(new[j] for j in pat)) for pat in b['patterns']]
        oldstates=set(legacy)
        extra=set()
        for state,obs in pats.items():
            if obs>=2 and all(j in new for j in state):
                extra.add(tuple(sorted(new[j] for j in state)))
        extra-=oldstates
        covered={j for pat in legacy+list(extra) for j in pat}
        singletons=[(j,) for j in range(len(keep)) if j not in covered]
        assert all(support[keep[t[0]]]>=threshold for t in singletons)
        patterns=legacy+sorted(extra)+singletons
        assert len(set(patterns))==len(patterns)
        result.append(dict(anchors=anchors,keep=keep,patterns=patterns,full_new=len(extra),projected=len(singletons),
                           mapping=[new[j] for j in range(base)]))
    return k,entries,result,dict(instances=len(set(inst)),accepted=len(src),clusters=len(support),
        collapsed=repeated,clusters_observed_once=sum(v==1 for v in support.values()))

def rebuild(k,entries,spec):
    b=old.body(k);body=dict(b)
    mol=old.reference_mol(k)
    x,e,attr=clean_graph(mol,qs[k])
    assert np.array_equal(x[:,:9],b['x'].numpy()[:,:9])
    assert np.array_equal(e,b['edge'].numpy()) and np.array_equal(attr,b['attr'].numpy())
    rows=[entries[j] for j in spec['keep']]
    sizes=Counter(r[0] for r in rows)
    remap=spec['mapping']
    body.update(x=torch.from_numpy(x),site=torch.tensor(spec['anchors'],dtype=torch.long),
         offsets=np.cumsum([0]+[sizes[a] for a in spec['anchors']]).tolist(),
         tip=torch.tensor([r[1] for r in rows],dtype=torch.float32).reshape(-1,3),
         codes=torch.tensor([r[2] for r in rows],dtype=torch.long).reshape(-1,3),
         desc=torch.tensor([r[3] for r in rows],dtype=torch.float32).reshape(-1,9),
         origins=[r[4] for r in rows],patterns=spec['patterns'])
    for field in ('tip','codes','desc'):
        assert torch.equal(body[field][remap],b[field]) and torch.isfinite(body[field]).all()
    assert [body['origins'][i] for i in remap]==b['origins']
    assert all(tuple(sorted(remap[j] for j in pat))==body['patterns'][i] for i,pat in enumerate(b['patterns']))
    assert body['site'][:len(b['site'])].tolist()==b['site'].tolist()
    assert {j for pat in body['patterns'] for j in pat}==set(range(len(rows)))
    for j in set(range(len(rows)))-set(remap):
        a=rows[j][0];near=neighbors[k][a]
        if near:assert np.linalg.norm(qs[k][near]-body['tip'][j].numpy(),axis=1).min()>=1.60
    assert torch.equal(b['q'],body['q']) and not body['x'][:,9].any()
    return body

def main():
    global old,blocked,code,kinds,observations,neighbors,qs
    start=time.perf_counter()
    old=BareBank.load(B);blocked=denysets()
    rg.publication_scripts()
    base=load(L)
    orig=sorted({s for c in base.cores for p in c.ports for s in (p.kind,*p.accepts)})
    qs={k:v['q'].double().numpy() for k,v in old.bodies.items()}
    neighbors={k:[[n.GetIdx() for n in a.GetNeighbors()] for a in old.reference_mol(k).GetAtoms()] for k in qs}
    kinds=orig+sorted({v for r in sources() for v in r['conditions']}-set(orig))
    code={v:i for i,v in enumerate(kinds)}
    for k,b in old.bodies.items():
        for (_,u,v),d in zip(b['codes'].tolist(),b['desc'].numpy()):assert np.allclose(tpl.descriptor(kinds[u],kinds[v]),d)
    stats=Counter();observations=defaultdict(list)
    stamp('project start',len(kinds))
    with mp.get_context('fork').Pool(JOBS) as pool:
        for j,(i,counts,states) in enumerate(pool.imap(project,sources(),chunksize=48),1):
            for k,f,state in states:observations[k].append((i,f,state))
            stats.update(counts)
            if j%25000==0:stamp('donors',j,stats['accepted'])
    assert stats['alignments']==sum(stats[k] for k in ['m2_rejected','alternate_fit_rejected','accepted','clash_rejected'])
    stamp('projection',j,stats)
    packed={}
    with mp.get_context('fork').Pool(min(18,JOBS)) as pool:
        for k,entries,specs,meta in pool.imap_unordered(cluster,sorted(qs,key=lambda k:-len(observations[k]))):
            packed[k]=(entries,specs,meta)
    observations.clear()
    stamp('clusters ready')
    audit=dict(training_only=True,donors=j,projected=stats,old=tally(old.bodies),old_conditions=len(orig),conditions=len(kinds),
        single_support='unique (train row, fragment slot) per direction, singleton is a projection of an observed donor',
        joint_support_min=2,fit_cutoff_A=.35,merge_A=tpl.MERGE_ANGSTROM,new_short_contacts=0,retained_old_patterns=True,
        retained_old_representatives=True,quarantined=BAD,geometric_reference_unchanged=True)
    detail=[]
    for ix,tag in enumerate(('support2','support3')):
        contents={};remap={}
        for k in qs:
            entries,specs,meta=packed[k];s=specs[ix]
            body=rebuild(k,entries,s)
            contents[k]=body;remap[k]=s['mapping']
            b=old.body(k)
            detail.append(dict(threshold=ix+2,key=k,**meta,old_sites=len(b['site']),sites=len(body['site']),
                    old_dirs=len(b['tip']),directions=len(body['tip']),old_patterns=len(b['patterns']),
                    patterns=len(body['patterns']),new_joint=s['full_new'],single_projections=s['projected']))
        assert set(contents)==set(old.bodies)
        info=tally(contents)
        info.update(most_patterns=max(contents,key=lambda k:len(contents[k]['patterns'])),
                    most_directions=max(contents,key=lambda k:len(contents[k]['tip'])),
                    singleton_projections=sum(z['single_projections'] for z in detail if z['threshold']==ix+2),
                    new_observed_patterns=sum(z['new_joint'] for z in detail if z['threshold']==ix+2))
        name='bodies_bare_geom_union.pt' if ix else 'bodies_bare_geom_support2.pt'
        cache=H/name
        torch.save(contents,cache)
        info.update(sha256=sha(cache),bytes=cache.stat().st_size)
        audit[tag]=info
        stamp(tag,info)
        put(tag+'_directions.pkl',remap)
    put('condition_ids.pkl',code)
    table('bank_growth.csv',detail)
    audit['elapsed_s']=time.perf_counter()-start
    save('EXPANSION.json',audit)
if __name__=='__main__':main()
