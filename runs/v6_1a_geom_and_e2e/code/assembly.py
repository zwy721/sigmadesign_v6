"""Frozen v5 sampling, with a private input archive and an in-memory template overlay."""
from panels import *
from sigmadock.chem.processing import mol_to_chemical_graph
from sigmadesign6.physical import conformer
from itertools import product
import sys,shutil
OUT=path('OUT')
BASELINE='M2_OPEN_BASE'
SUFFIX='M2_OPEN_W1_SPARSE'
def setup_archive():
    base=F/'official'
    for name,h in read(base/'FROZEN.json').items():
        path0=base/name
        assert sha(path0)==h
        dest=OUT/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path0,dest)
    shutil.copyfile(base/'FROZEN.json',OUT/'FROZEN.json')
    for name,h in read(base/'SAMPLER_LOCK.json').items():assert sha(F/name)==h
    (OUT/'inputs').mkdir(exist_ok=True)
    os.chdir(V)

def reference(key):return Chem.Mol(bytes.fromhex(z.c.refs[key]))
def crop(key,donor,row,bank):
    src=donor['body']
    body=bank[src]
    full=reference(src)
    assert src==row['body']==body_key(int(donor['core_id']),full)
    mods=json.loads(row['modifications'])
    backbone=set(json.loads(row['bare']))
    assert backbone.isdisjoint({x['atom'] for x in mods})
    assert backbone|{x['atom'] for x in mods}==set(range(len(body['q'])))
    bare,edits,kept,_=strip(full,[(v['anchor'],v['atom']) for v in mods])
    assert backbone<=set(kept) and smi(restore(bare,edits))==smi(full)
    bare=normalize_capped(bare)
    assert body_key(int(donor['core_id']),bare)==key
    remap={a:j for j,a in enumerate(kept)}
    assert set(body['site'].tolist())<=set(kept) and set(json.loads(row['port_anchors']))<=set(kept)
    q=body['q'][kept].clone()
    center=q.mean(0)
    q=q-center
    g=mol_to_chemical_graph(conformer(bare,q.numpy()))
    _,sing,axes=np.linalg.svd(q.double().numpy(),full_matrices=False)
    mapped=dict(body,key=key,q=q,site=torch.tensor([remap[a] for a in body['site'].tolist()],dtype=torch.long),
        tip=body['tip']-center,x=g['atom_features'],edge=g['edge_index'].long().reshape(2,-1),
        attr=g['bond_features'].float().reshape(-1,4),rank=int((sing>max(.035,sing[0]*.01)).sum()),
        axis=torch.tensor(axes[0],dtype=torch.float32),permutations=torch.from_numpy(atom_orders(bare,bare)))
    def vectors(b):
        anchors=b['site'].repeat_interleave(torch.tensor(b['offsets']).diff())
        return b['tip']-b['q'][anchors]
    assert torch.allclose(vectors(mapped),vectors(body),rtol=0.,atol=1.e-6)
    z.c.refs[key]=bare.ToBinary().hex()
    return mapped,dict(donor=src,row=int(row['row']),bare_atom_indices=sorted(backbone),kept=kept,
                  port_remap=[[a,remap[a]] for a in body['site'].tolist()],port_vectors_preserved=True)

def reachable(s,obs,parts):
    # Post-hoc representability check. Do not pass reference links or atom maps to the sampler.
    owner={a:f for f,p in enumerate(parts) for a in p['source_kept']}
    cross=[(a,b) for e in obs.molecule.GetBonds() for a,b in [(e.GetBeginAtomIdx(),e.GetEndAtomIdx())]
          if a in owner and b in owner and owner[a]!=owner[b]]
    assert len(cross)==s.n-1
    if s.n==1:return 1,1
    maps=[];start=0
    for p in parts:
        ix=p['source_kept']
        required=sorted({a for pair in cross for a in pair if a in ix})
        alternatives=set()
        for order in atom_orders(p['mol'],reference(p['key'])):
            mp={ix[int(v)]:j+start for j,v in enumerate(order)}
            alternatives.add(tuple((a,mp[a]) for a in required))
        maps.append(sorted(alternatives));start+=len(ix)
    pairs={tuple(sorted(x)):j for j,x in enumerate(s.atoms.tolist())}
    scores=[np.zeros(n) for n in s.count];legal=0
    for item in product(*maps):
        mp=dict(x for m in item for x in m)
        edges=[pairs.get(tuple(sorted((mp[a],mp[b])))) for a,b in cross]
        if None in edges:continue
        legal=1
        if z.assign(s,edges,scores) is not None:return 1,1
    return legal,0

def build_inputs():
    global z
    setup_archive()
    import probe as z
    configure()
    z.activate(BASELINE)
    z.setup('cpu',False)
    assert z.proto['seeds']==SEEDS and z.proto['training']==False
    assert sha(F/'bodies_clean.pt')==z.proto['bank']['new']==z.proto['bank']['pinned']
    bank=z.saved(F/'bodies_clean.pt')
    assert len(bank)==3578
    z.c.archive=OUT
    lib,lookup=catalogue()
    alternatives=defaultdict(list)
    for r in rows(A/'bodies.csv'):
        if r['bare'] and not r['excluded']:alternatives[r['core_id']+'/'+r['bare']].append(r)
    overlay={}
    _,test=official()
    cases={int(r['id']):r for r in rows(R/'panel_selection.csv') if r['panel']!='excluded'}
    records=[];details={};refs={}
    z.c.sample.cache_clear()
    for i,r in cases.items():
        item=test[i];obs,parts,_=fragments(lib,item)
        pk,frame=read_pocket(DATA/item['pocket'],sha(DATA/item['pocket']))
        if i not in UNLOCK:
            orig=z.saved(OFF/'inputs'/f'{i}.pt')
            assert torch.equal(pk.graph['pos'],orig['graph']['pos'])
        keys=[];items=[]
        for part in parts:
            key=part['key'];keys.append(key)
            if key not in bank:
                donor=min(alternatives[key],key=lambda a:int(a['source_row']))
                bank[key],overlay[key]=crop(key,donor,lookup[int(donor['source_row'])],bank)
            body=bank[key]
            ref=reference(key)
            assert body_key(part['core'],ref)==key and len(body['q'])==ref.GetNumAtoms()
            assert len(atom_orders(part['mol'],ref))
            assert torch.isfinite(body['q']).all() and torch.isfinite(body['tip']).all()
            assert torch.equal(mol_to_chemical_graph(conformer(ref,body['q'].numpy()))['atom_features'],body['x'])
            items.append(dict(key=key,original=part['original'],removed=part['removed'],core=int(part['core']),
                method='crop' if key in overlay else 'direct',ports=len(body['site']),candidates=len(body['tip']),
                graph_verified=True,**overlay.get(key,{})))
        fp=OUT/'inputs'/f'{i}.pt'
        torch.save(dict(keys=keys,graph=pk.graph,element=pk.element),fp)
        z.rows[i]=dict(item,mono=int(any(len(bank[k]['q'])==1 for k in keys)),panel=r['panel'],input_sha=sha(fp))
        details[i]=items;refs[i]=(obs,parts)
    z.c.m2=z.c.Layouts(bank)
    z.select_bank(BASELINE)
    for i,r in cases.items():
        s=z.sample(i)
        legal,assignable=reachable(s,*refs[i])
        record=dict(id=i,N=s.n,panel=r['panel'],strict=int(r['strict']),removed=int(r['removed']),
                direct=sum(x['method']=='direct' for x in details[i]),crop=sum(x['method']=='crop' for x in details[i]),failed=0,
                true_pairs_available=legal,true_tree_assignable=assignable,options=len(s.opt),pairs=len(s.atoms))
        assert record['direct']+record['crop']==s.n
        records.append(record)
        print('mapped',i,s.n,record['crop'],legal,assignable,flush=True)
    write(R/'TEMPLATE_MAPPING.json',dict(m2_sha256=sha(F/'bodies_clean.pt'),protocol_sha256=z.version,
        source_table_sha256=sha(A/'release_rows.csv'),fragments=details,summary=records))
    table(R/'template_mapping.csv',records)
    return list(cases)

def sample_poses(ids):
    z.c.dev=torch.device('cuda:0')
    enc,dec=z.c.models()
    z.c.enc=enc.to(z.c.dev).eval().requires_grad_(False)
    z.c.dec=dec.to(z.c.dev).eval().requires_grad_(False)
    z.c.d=enc.native
    z.c.d.diffuser._so3_diffuser.set_device(z.c.dev)
    configure()
    assert all(not v.training and all(p.dtype==torch.float32 and not p.requires_grad for p in v.parameters()) for v in (enc,dec,z.c.d))
    assert not torch.is_autocast_enabled() and torch.get_float32_matmul_precision()=='highest'
    priors={}
    for i in ids:
        for seed in SEEDS:
            if i not in UNLOCK:
                fp=F/'official/prior'/f'{i}_{seed}.pt'
                assert sha(fp)==z.proto['priors'][fp.name]
                data=z.saved(fp)
                assert (data['i'],data['seed'])==(i,seed) and len(data['T'])==z.sample(i).n
                t,u=data['T'],data['R']
            else:t,u=z.start(i,seed)
            z.validate(z.sample(i),t,u)
            priors[i,seed]=(t,u)
    def prior(i,seed,write):
        assert not write
        return tuple(x.clone() for x in priors[i,seed])
    z.prior=prior
    jobs=[(i,seed) for i in ids for seed in SEEDS]
    triggers=[];summary=[]
    for arm in (BASELINE,SUFFIX):
        todo=jobs if arm==BASELINE else triggers
        for j in range(0,len(todo),4):
            batch=todo[j:j+4]
            for job,result in zip(batch,z.simulate(batch,arm,False),strict=True):
                row=result['row']
                i,seed=job
                assert job==(row['id'],row['seed'])
                z.dump(z.loc(arm,i,seed),result)
                if arm==BASELINE and row.get('eligible') and not row['success']:triggers.append(job)
                print(now(),arm,i,seed,row['status'],row.get('connected'),row['success'],flush=True)
    import rescore
    for i,seed in jobs:
        get=lambda arm:z.readj(z.loc(arm,i,seed))['row']
        raw=get(BASELINE)
        trigger=(i,seed) in triggers
        tail=get(SUFFIX) if trigger else None
        use=rescore.choose(raw,tail)
        rec=dict(id=i,seed=seed,trigger=int(trigger),adopt=int(use),selected=SUFFIX if use else BASELINE,
                 raw=raw,suffix=tail,gated=tail if use else raw)
        summary.append(rec)
    write(R/'ASSEMBLY.json',summary)
    assert len(jobs)==147 and len(set(jobs))==147
    print(now(),'done',len(jobs),len(triggers))
if __name__=='__main__':
    if 'cpu' not in sys.argv:preflight('assembly')
    ids=build_inputs()
    if 'cpu' not in sys.argv:sample_poses(ids)
