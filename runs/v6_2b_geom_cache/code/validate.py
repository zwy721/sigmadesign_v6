"""Read-only validation, from the published bank and the actual on-disk databases."""
from shared import *
from reader import get_example,connect,load_bank,Alternatives
import reach,ast,tree_dp,importlib
from itertools import chain

def frozen_assign():
    # Load only the signed, pure functions, avoiding the v5 model/experiment
    # bootstrap and its module-level config. No changes to the function bodies.
    base=V/'experiments/2026-12/13/edge_score_calibration/scripts'
    assert sha(base/'logit_d.py')=='f204c638d84d0e566c29603e5d478452187c5bc2ec92519d5609e5ae7845b035'
    sys.path.append(str(base))
    import logit_d
    ns=dict(np=np,Counter=Counter,defaultdict=defaultdict,Problem=logit_d.Problem,
            occupancy=logit_d.occupancy,solve=tree_dp.solve,groups=tree_dp.groups,blocked=None)
    refs=read(B/'INPUT_PROVENANCE.json')['v5_review_hashes']
    assert sha(F/'code/tree_dp.py')==refs['code/tree_dp.py']
    for path,selected,digest in [(V/'2026-12/14/native_condition_joint_retest/scripts/native.py',{'options'},
        'fe818ea63d96d7ecc8d0437c4512b9e832b2ce5fa564003f5d72be77a7e031f2'),
        (F/'code/tree_decode.py',{'domain','capacity','check','assign'},refs['code/tree_decode.py'])]:
        assert sha(path)==digest
        defs=[x for x in ast.parse(path.read_text()).body if isinstance(x,ast.FunctionDef) and x.name in selected]
        assert {f.name for f in defs}==selected
        exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),'exec'),ns)
    return ns['assign']

def verify_layout(r,bank,layouts,assign):
    keys=r['keys'];l=layouts.get(tuple(keys))
    assert not l.x[:,9].any() and np.array_equal(l.x.numpy(),r['x'])
    cap=np.array([a.GetTotalNumHs() for k in keys for a in bank.reference_mol(k).GetAtoms()])
    atoms=l.site_atom[l.pairs]
    sample=Obj(l=l,n=len(keys),keys=keys,cap=cap,atoms=atoms,f=l.atom_fragment)
    offset=np.cumsum([0]+[len(b['q']) for b in l.bodies])
    edges={tuple(a):i for i,a in enumerate(atoms.tolist())}
    ids=[];chosen={}
    for f,a,g,b,x,y in r['edges']:
        e=edges[tuple(sorted((offset[f]+a,offset[g]+b)))]
        ids.append(e)
        ij=[l.candidate_offsets[f]+x,l.candidate_offsets[g]+y]
        if f>g:ij.reverse()
        ok=np.flatnonzero((l.options[e].numpy()[:,:2]==ij).all(1))
        assert len(ok)==1
        chosen[e]=int(ok[0])
    selection=assign(sample,ids,[np.zeros(len(o)) for o in l.options])
    assert selection is not None and len(selection)==len(ids)==sample.n-1
    assign.__globals__['check'](sample,chosen)
    reach.layout_assign(l,r['edges'])

def verify_link(r,bank,alt):
    assert BAD not in r['keys'] and r['full_hit'] and not r['quarantined']
    assert 2<=r['n']<=12 and r['fit_max_A']<=.5 and len(r['edges'])==r['n']-1
    finite(r['R0'],r['T0'],r['fit_rmsd'])
    assert np.max(abs(np.linalg.det(r['R0'])-1))<2e-5
    assert len(set(chain.from_iterable(r['source_map'])))==len(r['xyz'])
    residual=[];ix=0
    for f,k in enumerate(r['keys']):
        body=bank.body(k)
        q=body['q'].double().numpy()
        assert not body['x'][:,9].any()
        m=len(q)
        d=np.sqrt(np.square(q@r['R0'][f].T+r['T0'][f]-r['xyz'][ix:ix+m]).sum(1).mean())
        residual.append(d)
        assert abs(d-r['fit_rmsd'][f])<5e-5
        ix+=m
        state=r['chosen_states'][f]
        assert (r['legal_states'][f]==np.asarray(state)).all(1).any()
        assert r['source_map'][f] in r['order_groups'][f][state[-1]]
        assert alt.patterns(r,f,state)
        expected=[(a,x) if u==f else (b,y) for u,a,v,b,x,y in r['edges'] if f in (u,v)]
        assert expected==list(zip(alt.local_atoms(r,f,state),state[:-2]))
        mat=r['legal_states'][f]
        assert len(mat)>0 and np.all((mat[:,:-2]>=0)&(mat[:,:-2]<len(body['tip'])))
        for group in set(mat[:,-1]):assert r['order_groups'][f][group]
    assert ix==len(r['xyz']) and abs(max(residual)-r['fit_max_A'])<5e-5
    return max(residual)

def verify_deco(r):
    assert np.all(r['target_dec'][r['port_occupied']]==-100)
    assert np.array_equal(r['target_dec']!=-100,r['active'])
    assert r['active'].any() and set(r['target_dec']).issubset({-100,0,1,2,3,4,5})
    assert np.allclose(np.linalg.norm(r['tips'][r['active']],axis=1),1,atol=1e-5)
    finite(r['tips'],r['ss'])
    assert len(r['x'])==len(r['is_ring_site'])
    # Recompute using the stored FP32 coordinates where roundoff does not
    # alter the sign of an exactly planar bridge normal.
    max_err=0.;amb=0
    for j in np.flatnonzero(r['active']):
        a=r['atom'][j];nb=r['neighbors'][j]
        side=r['side'][j];c=2 if side else 1
        x=r['xyz'].astype(float)
        vec=directions_v2(x,a,nb,c)[int(side<0)]
        err=float(np.linalg.norm(vec-r['tips'][j]))
        if err>2e-4 and len(nb)==3:
            v=x[nb]-x[a];v/=np.linalg.norm(v,axis=1)[:,None]
            assert abs(vec@v.sum(0))<1e-4
            err=float(np.linalg.norm(vec+r['tips'][j]));amb+=1
        max_err=max(max_err,err)
    assert max_err<2e-4
    return max_err,amb

def check_identity():
    banned=denysets();sets={};report={}
    for split in ('train','val'):
        unique=[set(),set(),set()];n=0
        for t in records('geom_'+split+'.partitions'):
            assert len(t['fp'])==3
            for dest,v in zip(unique,t['fp']):dest.add(v)
            n+=1
        sets[split]=unique
        report[split]=dict(rows=n,distinct=dict(zip(prior.KEYS,map(len,unique))))
        for name,old in banned.items():
            q={k:len(a&b) for k,a,b in zip(prior.KEYS,unique,old)}
            assert not any(q.values())
            report[split][name]=q
    both={k:len(a&b) for k,a,b in zip(prior.KEYS,sets['train'],sets['val'])}
    assert both['inchi14']==0 and len(sets['val'][1])==4000
    assert both['murcko']==len(rows(H/'geom_split_overlap.csv'))
    report['train_val']=both
    return report

def main():
    seed=620231; rng=random.Random(seed)
    bank=load_bank(H,B)
    assert len(bank.bodies)==2183
    layouts=bank.layouts()
    assign=frozen_assign();alt=Alternatives(bank)
    result=dict(seed=seed,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],training_steps=0,
                leakage=check_identity(),samples={})
    info=read(Q/'CACHE_INDEX_SUMMARY.json')['caches']
    original={int(row['id']):(int(row['graph']),'train' if row['split']=='train' else 'val') for row in rows(T/'pairs.csv')}
    masks={int(x['parent']):int(x['seen_murcko']) for x in rows(Q/'cd_val_masks.csv')}
    assert len(masks)==512 and sum(masks.values())==266
    draw=[]
    for name in ['geom_deco','geom_linker','cd_deco_clean','cd_linker_bare']:
        db=connect(H,name);cd=name.startswith('cd');link='linker' in name
        assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
        K=5 if link else 15
        err=db.execute('''SELECT count(*) FROM (SELECT scaffold, count(*) n FROM examples WHERE split='train' GROUP BY scaffold)
               t LEFT JOIN weights w ON w.scaffold=t.scaffold WHERE frequency IS NULL OR frequency!=n
               OR abs(weight-min(1.0,?*1.0/n))>1e-12''',(K,)).fetchone()[0]
        assert not err
        fetch=db.execute('SELECT split,id,parent,seen_murcko FROM examples ORDER BY uid').fetchall()
        if cd:
            assert all(original[i]==(p,s) and (s=='train' or masks[p]==seen) for s,i,p,seen in fetch)
            if not link:assert len(fetch)==len(original)
        picked=[]
        for split in ('train','val'):
            group=[(s,i) for s,i,p,seen in fetch if s==split]
            assert len(group)==info[name][split]['records']
            picked.extend(rng.sample(group,100 if cd else 250))
        chosen=set(rng.sample(picked,50)) if link else set()
        worst=0.;near=0
        for s,i in picked:
            r=get_example(db,s,i)
            assert r['split']==s and r['id']==i and 0<r['weight']<=1
            finite(r['x'],r['attr'],r['xyz'],r['edge'])
            assert r['x'].shape==(len(r['xyz']),10) and not r['x'][:,9].any()
            if link:
                worst=max(worst,verify_link(r,bank,alt))
                if (s,i) in chosen:verify_layout(r,bank,layouts,assign)
            else:
                d,amb=verify_deco(r);worst=max(worst,d);near+=amb
            draw.append(dict(cache=name,split=s,id=i,layout_assign=int((s,i) in chosen)))
        doc=dict(sampled=len(picked),layout_assign_passed=len(chosen),sqlite_integrity=True,cap=K,weights_ok=True,
            chiral_nonzeros=0,nonfinite=0)
        if link:doc.update(max_replayed_rmsd_A=worst,quarantined_920=0)
        else:doc.update(occupied_target_violations=0,max_tip_error=worst,near_planar_reversed=near)
        result['samples'][name]=doc;stamp(name,doc)
        db.close()
    result['cd_val_masks']=dict(seen=266,strict=246)
    result['frozen_assign']='tree_decode.assign + explicit saved directions + tree_dp.solve'
    result['passed']=True
    assert not torch.cuda.is_initialized()
    table('unit_draw.csv',draw)
    save('DATA_UNIT_TESTS.json',result)
if __name__=='__main__':main()
