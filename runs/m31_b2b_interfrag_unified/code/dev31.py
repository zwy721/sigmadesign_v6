from card import *
from panel31 import *
from unittest.mock import patch

def slot(sm,e,r,name):
    import torch
    z=e.z
    d=folder(name,r)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/'summary.json'
    if dest.exists():
        check(read(dest)['lock']==sha(R/'DECISION_LOCK.json'),'resume')
        return
    h,sd,bag=r['pocket'],r['seed'],r['bag']
    pk=e.src.pocket(h)
    torch.manual_seed(sd)
    s=e.sample(h,bag,pk,d)
    prior=z.start(s.i,sd)
    check(z.hash_t(*prior)==r['prior_sha'],'prior')
    refresh=list(range(0,17,2))
    raw,v=e.simulate(s,sd,sm.MAIN,d,prior)
    z.activate(sm.MAIN)
    def audit(arm,steps):
        doc=read(d/(arm+'.json'))
        check(doc['row']['status']!='severe_motion_guard','motion guard')
        for x in doc['steps']:
            k=x['k']
            check(x['refresh']==(k in steps) and x['dT_bound_A']<=.2 and x['dR_bound_rad']<=.12,'schedule')
            check(x['reverse']==z.rng(s.i,sd,k,'reverse') and x['native_frame']==z.rng(s.i,sd,k,'native_frame'),'RNG')
        if doc['row']['complete']:check(sorted(map(int,doc['decisions']))==steps+[17],'refresh')
        return doc
    main=audit(sm.MAIN,refresh)
    trace={k:sorted(map(int,vv['graph'])) for k,vv in main['decisions'].items()}
    E=sm.contact(s,v).get('E90')
    ref=u=None
    if raw.get('eligible') and sm.force6.trigger(raw,E):
        ref,u=e.simulate(s,sd,sm.W,d,prior,(raw,v),a3=True)
        audit(sm.W,list(range(8,17,2)))
    use,why=sm.force6.choose_prot(raw,ref,E,sm.contact(s,u).get('E90'))
    q,pose=(ref,u) if use else (raw,v)
    check(not raw['success'] or q['success'],'protected success')
    row=e.decorate(s,q,pose,pk,d/'picked')['D2']
    row.update(bag=bag,initial=raw.get('init'),terminal=q.get('terminal'),selection=why,selected=q['arm'])
    check(row['initial']==r['prior_sha'],'prior journal')
    sm.record(dest,dict(lock=sha(R/'DECISION_LOCK.json'),row=row,main=raw,suffix=ref,trace=trace))
    print(name,r['slot'],row['output']['failure'],flush=True)

def grow(r,i,pairs,crystal):
    rng=np.random.default_rng(642011+i+1000*crystal)
    out=TMP/'growing'/('crystal' if crystal else 'CD')/str(i)
    out.mkdir(parents=True,exist_ok=True)
    dst=out/'summary.json'
    if dst.exists():return
    if crystal:
        ex=src.example(r,rng)
        _,_,pdb=pickle.loads(zlib.decompress((M29/'.work/full'/r['cache']).read_bytes()))
        write(out/'protein.pdb',pdb)
        h=r['pocket']
        fixed(out/'protein.pdb',h)
        provenance='PDBBind_crystal'
    else:
        h=r['pocket']
        row=pairs[r['id']]
        p=Path(os.environ['CD_RAW'])/row['ligand']
        check(p.parent.parent==Path(os.environ['CD_RAW']) and p.resolve()==p and p.suffix=='.sdf','train ledger')
        CD_ALLOW.add(str(p))
        try:
            fixed(p,row['sdf_sha256'])
            mol=Chem.RemoveAllHs(Chem.SDMolSupplier(str(p))[0])
        finally:CD_ALLOW.remove(str(p))
        check(Chem.MolToInchiKey(mol)[:14]==r['inchi14'],'test_dev identity')
        pk=src.pocket(h)
        f=pk['frame']
        c=mol.GetConformer()
        c.SetPositions((c.GetPositions()-f['origin'].numpy())@f['axes'].numpy())
        seed_everything(842011+i)
        with patch.object(fragmentation,'_frag_torsion_cache',{}):
            ex=pose_graph(mol,pk['graph'],r['id'],False)
        provenance=('same_pdb_' if r['pdb']==r['lig_pdb'] else 'cross_')+r['method']
    rec=dict(lock=sha(R/'DECISION_LOCK.json'),i=i,pocket=h,k=ex.nfrag,pdb=r['pdb'],lig_pdb=r.get('lig_pdb',r['pdb']),provenance=provenance,eligible=ex.nfrag>=4)
    if not rec['eligible']:return write(dst,rec)
    annotate(ex,rng,2)
    seed_everything(54191+i)
    y=reverse(net,[ex])[0]
    metrics=score(ex,y)
    xy=y[ex.P:ex.P+ex.N]
    seams=ex.cuts[:,:2]-ex.P
    coords=ex.frame.world(xy.double())
    if not crystal:coords=coords@f['axes'].double().T+f['origin'].double()
    obj=conformer(ex.mol,coords.numpy())
    protein=ex.graph.ref_pos[:ex.P][(ex.graph.node_entity[:ex.P]==4)&ex.graph.mask[:ex.P]&(ex.graph.x[:ex.P,0]>1)]
    info=geom(ex.mol,xy.numpy(),protein.numpy(),ex.N,seams.tolist())
    file=out/'grown.bin'
    tmp=file.with_suffix('.part')
    tmp.write_bytes(obj.ToBinary())
    tmp.replace(file)
    ref=dict(path=str(file.relative_to(TMP)),sha256=sha(file))
    full_rmsd=float((xy-ex.graph.ref_pos[ex.P:ex.P+ex.N]).square().sum(1).mean().sqrt())
    rec.update(metrics,anchors=ex.anchor.nonzero().flatten().tolist(),geometry=info,full_rmsd=full_rmsd,ref=ref)
    write(dst,rec)

def workers():
    d=locked()
    owner()
    n=3
    children=[subprocess.Popen([sys.executable,'-Bu',__file__,str(i),str(n)]) for i in range(n)]
    try:
        while True:
            rc=[p.poll() for p in children]
            check(not any(rc),'development worker '+str(rc))
            if all(v==0 for v in rc):return
            time.sleep(1)
    finally:
        for p in children:
            if p.poll() is None:p.terminate()
        for p in children:p.wait()

if __name__=='__main__' and len(sys.argv)==1:
    workers()
elif __name__=='__main__':
    rank,n=map(int,sys.argv[1:])
    d=locked()
    os.environ['OUT']=str(TMP/f'dev_engine_{rank}')
    dev=device('dev31')
    from validation31 import *
    from b1 import Chem,pickle,zlib,pose_graph,fragmentation
    import sampler as sm
    from geometry import geom
    from sigmadesign6.physical import conformer
    from dock31 import run_pb
    sys.path.append(str(M25/'code'))
    import empty_sites
    sm.Sampler.decorate=empty_sites.decorate
    original=empty_sites.store_mol
    def atomic(m,pk,path):
        t=path.with_suffix('.part')
        result=original(m,pk,t)
        t.replace(path)
        return dict(result,path=str(path.relative_to(TMP)))
    empty_sites.store_mol=atomic
    torch.set_grad_enabled(False)
    seed_everything(642011)
    precision(False)
    net=load(dev)
    enable(net)
    net.load_state_dict(torch.load(TMP/d['file'],map_location='cpu',weights_only=False)['model'],strict=True)
    net.eval().requires_grad_(False)
    check(fingerprint(net.state_dict())==read('FROZEN_SHA256.json')|read('GATE0.json')['new_constant_buffers'],'frozen')
    data=panels()
    src=Pool(dev=True)
    expected=read(B/'ASSETS.json')['pocket_payload_sha256']
    for h in src.allow:
        for con in src.pdb:
            item=con.execute('select payload from pockets where sha=?',(h,)).fetchone()
            if item:break
        check(item and hashlib.sha256(item[0]).hexdigest()==expected[h],'pocket')
    e=sm.Sampler(src,net,.79)
    precision(False)
    check(abs(e.z.floor+4.59511985)<1e-7,'threshold')
    for name in FIRST:
        for r in data[name[:2]][rank::n]:
            owner()
            slot(sm,e,r,name)
    pairs=read(M29/'.work/sources.json')
    for crystal,rows in enumerate([src.rows['test_dev'],src.growth]):
        check(len(rows)==30,'growth panel')
        for i in range(rank,30,n):
            grow(rows[i],i,pairs,crystal)
    owner()
    run_pb(net,rank,n)
    owner()
