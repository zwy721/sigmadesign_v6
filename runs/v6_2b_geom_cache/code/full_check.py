"""Read every persisted example and compare both bank variants to v6-2a."""
from shared import *
from reader import connect
import reach,zlib

def compare(t):
    base=reach.banks[0];new=reach.banks[t]
    maps=get('support%d_directions.pkl'%(t+1))
    assert new.bodies.keys()==base.bodies.keys()==maps.keys()
    short=Counter();additional=0
    for k,b in new.bodies.items():
        a=base.body(k);remap=maps[k]
        assert len(set(remap))==len(a['tip'])
        for field in ['q','edge','attr']:
            assert torch.equal(a[field],b[field])
        for field in ['tip','codes','desc']:
            assert torch.equal(a[field],b[field][remap])
        for field in ('q','x','edge','attr','tip','codes','desc'):
            finite(b[field].numpy())
        assert torch.equal(a['x'][:,:9],b['x'][:,:9]) and not b['x'][:,9].any()
        assert [b['origins'][i] for i in remap]==a['origins']
        assert np.array_equal(reach.atoms[t][k][remap],reach.atoms[0][k])
        assert [tuple(sorted(remap[i] for i in pat)) for pat in a['patterns']]==b['patterns'][:len(a['patterns'])]
        assert len(b['patterns'])==len(set(map(tuple,b['patterns'])))
        assert {d for p in b['patterns'] for d in p}==set(range(len(b['tip'])))
        extra=set(range(len(b['tip'])))-set(remap)
        additional+=len(extra)
        q=b['q'].double().numpy();tips=b['tip'].double().numpy()
        ref=base.reference_mol(k)
        Chem.SanitizeMol(ref)
        for i in extra:
            record=b['origins'][i]
            assert k!=BAD and record['kind']=='GEOM_train' and record['support']>=t+1
            assert record['conformer_id']==0 and b['codes'][i,0]==1
        for i,j in enumerate(reach.atoms[t][k]):
            near=[nb.GetIdx() for nb in ref.GetAtomWithIdx(int(j)).GetNeighbors()]
            if near and np.linalg.norm(q[near]-tips[i],axis=1).min()<1.60:
                assert i not in extra and k==BAD
                short[k]+=1
    return dict(keys=len(maps),added_directions=additional,added_short=0,legacy_short=dict(short),
                original_geometries_and_ports=True,unchanged_old_patterns=True,active_short=0,nonfinite=0,chiral_nonzeros=0)

def payload(job):
    name,lo,hi=job
    db=connect(H,name)
    link='linker' in name
    count=Counter();worst=0.;labels={s:np.zeros(6,dtype=np.int64) for s in ['train','val']}
    qmap=reach.banks[2].bodies
    for split,i,p,n,sc,blob in db.execute('SELECT split,id,parent,n,scaffold,payload FROM examples WHERE uid BETWEEN ? AND ?',(lo,hi)):
        r=pickle.loads(zlib.decompress(blob))
        assert (r['id'],r['split'],r['parent'],r['n'],r['murcko'])==(i,split,p,n,sc)
        if name.startswith('cd'):
            assert r['pocket_sha256']==pocket_map[i]
        else:assert r['pocket_sha256'] is None
        for a in r.values():
            if isinstance(a,np.ndarray):finite(a)
        assert r['x'].shape==(len(r['xyz']),10) and not r['x'][:,9].any()
        if r['quarantined']:
            assert name=='cd_deco_clean' and split=='val' and p==1124 and not r['full_hit']
            count['quarantined_val']+=1
        if link:
            assert r['full_hit'] and 2<=n<=12 and BAD not in r['keys'] and len(r['edges'])==n-1
            assert len(r['keys'])==n and np.isfinite(r['fit_max_A']) and r['fit_max_A']<=.50
            assert len(r['legal_states'])==n and all(len(a)>0 for a in r['legal_states'])
            ix=0
            for f,k in enumerate(r['keys']):
                q=qmap[k]['q'].numpy();m=len(q)
                d=np.sqrt(np.square(q.astype(float)@r['R0'][f].T+r['T0'][f]-r['xyz'][ix:ix+m]).sum(1).mean())
                assert abs(d-r['fit_rmsd'][f])<5e-5 and d<=.50
                ix+=m
                worst=max(worst,float(d))
            assert ix==len(r['xyz']) and abs(max(r['fit_rmsd'])-r['fit_max_A'])<1e-8
        else:
            a=r['active'];y=r['target_dec']
            assert a.any() and np.array_equal(a,y!=-100) and np.all(y[r['port_occupied']]==-100)
            assert np.max(abs((r['tips'][a]**2).sum(1)-1))<1e-5
            labels[split]+=np.bincount(y[a],minlength=6)
        count[split]+=1
    db.close()
    assert count['train']+count['val']==hi-lo+1
    return name,count,worst,labels

def main():
    global pocket_map
    reach.setup()
    pocket_map={int(row['id']):row['pocket_sha256'] for row in rows(T/'pairs.csv')}
    missing=set(pocket_map.values())
    unique=len(missing)
    for path in (V/'runs/crossdocked2020/data/train/official.sqlite',T/'additional_pockets.sqlite'):
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        missing.difference_update(s for s, in db.execute('SELECT sha FROM pockets'))
        db.close()
    assert not missing
    banks={'support%d'%(t+1):compare(t) for t in (1,2)}
    stamp(banks)
    summary=read(Q/'CACHE_INDEX_SUMMARY.json')['caches']
    jobs=[];counts=defaultdict(Counter);worst=defaultdict(float)
    labels=defaultdict(lambda:np.zeros(6,dtype=np.int64))
    for name in summary:
        n=sum(part['records'] for part in summary[name].values())
        jobs.extend((name,i,min(n,i+2500-1)) for i in range(1,n+1,2500))
    with mp.get_context('fork').Pool(min(JOBS,12)) as pool:
        for name,tot,mx,lab in pool.imap_unordered(payload,jobs):
            counts[name].update(tot);worst[name]=max(worst[name],mx)
            for s,v in lab.items():labels[name,s]+=v
    for name in summary:
        for s,v in summary[name].items():
            assert counts[name][s]==v['records']
            if 'deco' in name:assert labels[name,s].tolist()==[v['labels'][k] for k in LABELS]
    total=sum(v['train']+v['val'] for v in counts.values())
    stamp(total,counts,worst)
    doc=read(Q/'DATA_UNIT_TESTS.json')
    assert doc['passed']
    doc['full_readback']=dict(banks=banks,rows=total,counts=counts,unique_cd_pockets=unique,missing_cd_pockets=0,max_linker_replayed_rmsd_A={k:v for k,v in worst.items() if 'linker' in k},
          chiral_nonzeros=0,nonfinite=0,occupied_target_violations=0,linker_920=0,deco_labels_match=True)
    save('DATA_UNIT_TESTS.json',doc)
if __name__=='__main__':main()
