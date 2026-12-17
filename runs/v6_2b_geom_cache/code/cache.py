"""Piecewise CPU preparation. No model import or training, all databases are new."""
from shared import *
import reach,zlib,gzip
from itertools import chain

def deco_graph(p):
    mol=Chem.Mol(p['bare'])
    sites0=sites(mol,set(p['occ']))
    x,e,attr=clean_graph(mol,np.zeros((mol.GetNumAtoms(),3)))
    rings=[set(row) for row in mol.GetRingInfo().AtomRings()]
    atom=[];side=[];active=[];occ=[];types=[];neighbors=[]
    for a,o,n,nb in sites0:
        host=mol.GetAtomWithIdx(a)
        for j in range(max(n,1)):
            atom.append(a);side.append(1-2*j if n==2 else 0)
            active.append(bool(n));occ.append(bool(o));neighbors.append(nb)
            types.append((host.GetAtomicNum(),int(host.GetHybridization()),int(host.GetIsAromatic())))
    assert len(atom)>0
    ss=np.array([[(any(a in ring and b in ring for ring in rings),mol.GetBondBetweenAtoms(a,b) is not None if a!=b else False)
                  for b in atom] for a in atom],dtype=np.uint8)
    return dict(x=x,edge=e,attr=attr,frag=np.asarray(p['owner'],dtype='i2'),atom=np.asarray(atom,dtype='i4'),
        port_occupied=np.asarray(occ),active=np.asarray(active),is_ring_site=np.array([a.IsInRing() for a in mol.GetAtoms()]),
        side=np.asarray(side,dtype='i1'),types=np.asarray(types,dtype='i2'),neighbors=neighbors,ss=ss,
        bare_to_parent=np.asarray(p['keep'],dtype='i4')),sites0

def deco_pose(p,graph,xyz):
    data,sites0=graph
    coords=xyz[p['keep']].astype(float)
    target=np.where(data['active'],0,-100).astype('i1')
    tips=np.zeros((len(target),3),dtype='f4')
    labels={i:ls for i,_,ls in p['edits']}
    j=0
    for i,occ,n,nb in sites0:
        if n:
            d=directions_v2(coords,i,nb,n)
            tips[j:j+n]=d
            mods=labels.get(i,())
            if mods:
                if n==1:target[j]=mods[0][1]
                else:
                    delta=np.asarray([np.dot(xyz[a]-coords[i],d[0]-d[1]) for a,t in mods])
                    if len(delta)==2 and delta[0]*delta[1]>=0:raise ValueError('sp3_double_same_side')
                    for h,m in enumerate(np.argsort(-delta)):
                        target[j+(h if len(delta)==2 else int(delta[m]<0))]=mods[m][1]
        j+=max(1,n)
    assert (target>0).sum()==sum(len(x) for x in labels.values())
    assert (target[data['port_occupied']]==-100).all() and np.array_equal(target>=0,data['active'])
    finite(coords,tips)
    return dict(data,xyz=coords.astype('f4'),tips=tips,target_dec=target)

def linker_graph(keys):
    xs=[];es=[];attrs=[];ix=[];start=0
    for f,key in enumerate(keys):
        b=reach.banks[2].body(key)
        x=b['x'].numpy()
        assert not x[:,9].any() and key!=BAD
        xs.append(x);es.append(b['edge'].numpy()+start);attrs.append(b['attr'].numpy())
        ix.extend([f]*len(x));start+=len(x)
    return dict(x=np.concatenate(xs),edge=np.concatenate(es,axis=1),attr=np.concatenate(attrs),frag=np.asarray(ix,dtype='i2'))

def prepare(p):
    dg=deco_graph(p) if p['active'] else None
    top=None;lg=None
    if p['n']>=2 and p['full'] and p['all_single'] and p['tree']:
        top=reach.topology(p)
        if top[2][2]:lg=linker_graph(top[0].keys)
    return dg,top,lg

def zipped(obj):return zlib.compress(encode(obj),1)
def make_record(p,prepared,xyz,split,i,parent,psha=None,expected=None):
    fp=p['fp']
    meta=dict(split=split,id=i,parent=parent,murcko=fp[2],inchi14=fp[1],full_hit=p['full'],n=p['n'],pocket_sha256=psha,quarantined='isolated_920' in p['missing'])
    dg,top,lg=prepared
    row=dict(split=split,id=i,parent=parent,n=p['n'],full=int(p['full']),single=int(p.get('all_single',False)),
       tree=int(p.get('tree',False)),deco=0,linker=0,min_fit='',reason='',missing='|'.join(p['missing']))
    dc=link=None
    if dg:
        try:obs=deco_pose(p,dg,xyz)
        except ValueError as e:
            if str(e) not in ['sp3_double_same_side','coincident neighbor','Degenerate attachment direction'] or expected is not None:raise
            row['reason']=str(e)
        else:
            if expected is not None:assert np.array_equal(obs['target_dec'],expected),(i,parent)
            row['deco']=1
            row['labels']=np.bincount(obs['target_dec'][obs['active']],minlength=6).tolist()
            dc=zipped(dict(meta,**obs))
    if top:
        minimum,fitflags,ans=reach.pose(top,xyz)
        row['min_fit']=minimum
        if 'fit' in p:assert abs(p['fit']-minimum)<1e-8
        if ans is not None:
            assert lg is not None
            row['linker']=1
            ids=np.asarray(list(chain.from_iterable(ans['source_map'])))
            observed=xyz[ids].astype('f4')
            finite(observed,ans['R0'],ans['T0'])
            # Only disconnected fragment graphs appear as linker features.
            link=zipped(dict(meta,**lg,**ans,xyz=observed))
        static=top[2]
    else:static=fitflags=[False]*3
    for j,k in enumerate(('old','s2','s3')):
        row[k+'_tree']=int(static[j])
        row[k+'_usable']=int(fitflags[j])
    assert row['linker']==row['s3_usable']
    return row,fp,dc,link

def geom_worker(job):
    split,p=job
    try:
        return [make_record(p,prepare(p),p['xyz'],split,p['i'],p['i'])]
    except Exception:
        stamp('failed GEOM',split,p['i']);raise

def cd_worker(g):
    try:
        from slot_codec import decode
        d=graphs.graph(g);m=decode(d)
        assert smi(m)==parents[g]['canonical']
        p,reason=partition(Obj(molecule=m,rep=rg._representation(d,m)),cd_validation=split_cd[g]=='val')
        assert p is not None and p['active'],(g,reason)
        p['fp']=prior.fingerprints(m)
        assert p['keep']==parents[g]['keep'] and list(p['owner'])==parents[g]['frag'].tolist()
        prep=prepare(p)
        for k in ('edge','attr'):assert np.array_equal(prep[0][0][k],parents[g][k])
        assert np.array_equal(prep[0][0]['x'][:,:9],parents[g]['x'][:,:9])
        out=[]
        for i in bygraph[g]:
            s=samples[i]
            out.append(make_record(p,prep,s['xyz'].astype(float),split_cd[g],i,g,s['psha'],s['target_dec']))
        return out
    except Exception:
        stamp('failed CD',g);raise

def load_cd():
    global parents,samples,bygraph,split_cd,graphs,seen_cd
    prior.setup()
    graphs=rg.indexed_graphs(prior.lib)
    assert sha(T/'cache.pkl')==read(T/'SPLIT_AUDIT.json')['cache_sha256']
    with (T/'cache.pkl').open('rb') as f:parents,samples,splits=pickle.load(f)
    bygraph=defaultdict(list)
    for i in sorted(samples):bygraph[samples[i]['g']].append(i)
    split_cd={int(v['graph']):'train' if v['split']=='train' else 'val' for v in rows(T/'parents.csv')}
    assert set(bygraph)==set(split_cd)==set(parents)
    for group,ids in splits.items():
        assert all(split_cd[samples[i]['g']]==('train' if group=='train' else 'val') for i in ids)
    assert Counter(split_cd.values())=={'train':7600,'val':512}
    seen_cd={prior.fingerprints(Chem.MolFromSmiles(parents[g]['canonical']))[2] for g,s in split_cd.items() if s=='train'}
    masks={g:int(prior.fingerprints(Chem.MolFromSmiles(parents[g]['canonical']))[2] in seen_cd) for g,s in split_cd.items() if s=='val'}
    assert len(masks)==512 and sum(masks.values())==266
    table('cd_val_masks.csv',[dict(parent=g,seen_murcko=v,strict_unseen=1-v,pairs=len(bygraph[g])) for g,v in sorted(masks.items())])
    stamp('CD sealed split and masks',len(samples),len(masks),sum(masks.values()))

def init_db(name):
    f=H/(name+'.partial')
    assert not (H/(name+'.sqlite')).exists()
    if f.exists():
        scratch=H/'aborted'
        scratch.mkdir(exist_ok=True)
        f.rename(scratch/(name+'.incomplete_'+str(time.time_ns())))
    db=sqlite3.connect(f)
    db.executescript('''PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-65536;
      CREATE TABLE examples(uid INTEGER PRIMARY KEY, split TEXT, id INTEGER, parent INTEGER, scaffold TEXT,
      n INTEGER, seen_murcko INTEGER, payload BLOB);
      CREATE TABLE weights(scaffold TEXT PRIMARY KEY, frequency INTEGER NOT NULL, weight REAL NOT NULL);
      CREATE VIEW samples AS SELECT e.*,CASE WHEN split='train' THEN w.weight ELSE 1.0 END AS weight
        FROM examples AS e LEFT JOIN weights AS w ON e.scaffold=w.scaffold;''')
    return db

def finish_db(db,name,k):
    db.execute('CREATE UNIQUE INDEX by_split ON examples(split,id)')
    db.execute('CREATE INDEX by_parent ON examples(split,parent)')
    db.execute("INSERT INTO weights SELECT scaffold,count(*),min(1.0,?*1.0/count(*)) FROM examples WHERE split='train' GROUP BY scaffold",(k,))
    db.commit()
    assert db.execute('pragma quick_check').fetchone()[0]=='ok'
    db.close()
    (H/(name+'.partial')).replace(H/(name+'.sqlite'))

def jobsets(source):
    for split in ('train','val'):
        for p in records('geom_'+split+'.partitions'):
            assert not hits(p['fp'],blocked)
            yield split,p

def cache(source):
    global blocked
    names=('geom_deco','geom_linker') if source=='geom' else ('cd_deco_clean','cd_linker_bare')
    if all((H/(n+'.sqlite')).exists() for n in names):
        stamp('existing files for',source,'will revalidate');return
    if source=='cd':load_cd()
    else:blocked=denysets()
    seq=jobsets(source) if source=='geom' else sorted(bygraph)
    worker=geom_worker if source=='geom' else cd_worker
    start=time.perf_counter()
    ledger=H/(source+'_coverage.csv')
    train_sc=set();overlap=defaultdict(lambda:[0,0]);count=Counter();keys={}
    seen_keys=set();val_keys=set()
    with mp.get_context('fork').Pool(min(JOBS,32)) as pool,ledger.open('w',newline='') as f:
        dbs=[init_db(name) for name in names]
        w=None
        for j,pack in enumerate(pool.imap(worker,seq,chunksize=8 if source=='geom' else 1),1):
            for row,fp,dc,link in pack:
                split=row['split'];sc=fp[2]
                if source=='geom':
                    if split=='train':
                        train_sc.add(sc);seen_keys.add(fp[1]);overlap[sc][0]+=1
                    else:val_keys.add(fp[1]);overlap[sc][1]+=1
                seen=None if split=='train' else int(sc in (seen_cd if source=='cd' else train_sc))
                label=row.pop('labels',[0]*6)
                row.update({'label'+str(i):x for i,x in enumerate(label)})
                row['murcko']=sc
                row['seen']=seen
                if w is None:
                    w=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n');w.writeheader()
                w.writerow(row)
                for name,db,record in zip(names,dbs,[dc,link]):
                    if record is None:continue
                    db.execute('INSERT INTO examples(split,id,parent,scaffold,n,seen_murcko,payload) VALUES(?,?,?,?,?,?,?)',
                        (split,row['id'],row['parent'],sc,row['n'],seen,record))
                    count[name+'_'+split]+=1
            if j%(10000 if source=='geom' else 500)==0:
                for db in dbs:db.commit()
                f.flush()
                stamp(source,j,dict(count),round(time.perf_counter()-start,1))
        if source=='geom':
            assert len(val_keys)==4000 and not val_keys&seen_keys
            with (H/'geom_split_overlap.csv').open('w') as o:
                wr=csv.writer(o,lineterminator='\n');wr.writerow(['murcko','train_n','val_n'])
                wr.writerows((k,*v) for k,v in sorted(overlap.items()) if min(v)>0)
        else:assert count['cd_deco_clean_train']==84662 and count['cd_deco_clean_val']==5600
        for db,name,k in zip(dbs,names,[15,5]):finish_db(db,name,k)
    stamp(source,'complete',count,round(time.perf_counter()-start,2))
    save(source.upper()+'_BUILD.json',dict(counts=count,elapsed_s=time.perf_counter()-start,workers=min(JOBS,32)))

if __name__=='__main__':
    assert read(Q/'GEOM_PORT_EXPANSION_AUDIT.json')['new_short_contacts']==0
    reach.setup()
    for source in ['geom','cd']:cache(source)
    assert not torch.cuda.is_initialized()
