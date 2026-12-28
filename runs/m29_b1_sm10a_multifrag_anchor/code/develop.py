"""After selection only. Paired m28 controls, a generated-core intervention and growing."""
from post import *
locked()
rank=setup()
from validation import *
import sampler as sm, empty_sites,probes
from geometry import geom
from sigmadesign6.physical import conformer
sm.Sampler.decorate=empty_sites.decorate
seed_everything(642011)
net=load(torch.device('cuda'),locked=True)
src=B1Source(test=True)
pp=read(R/'task1b/ASSETS.json')['pocket_payload_sha256']
src.allow=set(pp)
for h in pp:
    for db0 in src.pdb:
        item=db0.execute('select payload from pockets where sha=?',(h,)).fetchone()
        if item:break
    check(item and hashlib.sha256(item[0]).hexdigest()==pp[h],'pocket SHA')
engine=sm.Sampler(src,net,.79)

def soft(r):
    h,sd,bag=r['pocket'],r['seed'],r['bag']
    out=probes.folder(r)/'soft'
    dst=out/'summary.json'
    if dst.exists():return
    out.mkdir(exist_ok=True)
    z=engine.z
    torch.manual_seed(sd)
    core=None
    # Use only the prescribed bag, with deterministic size and index tie-breaking.
    for n in [4,3]:
        for ids in itertools.combinations(range(len(bag)),n):
            sub=[bag[i] for i in ids]
            if src.sol.check(sub,25000,verify_layout=True)['status']=='feasible':
                core=sub
                break
        if core:break
    def failed(reason):
        write(dst,dict(row=dict(output=dict(success=0,failure=[reason]),files={}),anchors=core,status=reason))
    if not core:return failed('no_feasible_core')
    _,_,pose=engine.generate(h,sd,core,out/'core',True)
    if not pose:return failed('no_core_pose')
    T,R0=pose['T'],pose['R']
    s=engine.sample(h,bag,src.pocket(h),out/'whole')
    prior=z.start(s.i,sd)
    check(z.hash_t(*prior)==read(probes.result(r,0))['row']['initial'],'baseline prior')
    ix=torch.tensor(ids)
    paired_start=z.hash_t(*prior)
    prior[0][ix]=T
    prior[1][ix]=R0
    oldspec=z.basepath.spec
    instrument=z.instrument
    native=engine.forces
    state={}
    def spec(arm):
        item=oldspec(arm)
        if arm!=sm.MAIN:return item
        times=torch.tensor(item['time'])
        times[6]=.25
        return dict(item,time=times.tolist(),dt=(times[:-1]-times[1:]).tolist())
    def force(b,t):
        if state.get('hold'):
            mask=torch.isin(b.frag_idx_map,ix.to(b.x.device))
            check(mask.any() and not mask[b.node_entity>=4].any(),'condition mask')
            b.is_anchor=mask.long()
        return native(b,t)
    def fixed_step(pack,k,debug):
        state['hold']=k<6 and pack[0].arm==sm.MAIN
        if state['hold']:
            check(torch.equal(pack[0].T[ix],T) and torch.equal(pack[0].R[ix],R0),'core drift')
        result=instrument(pack,k,debug)
        if state['hold']:
            check(len(result)==1,'paired batch')
            result[0][0][ix]=T
            result[0][1][ix]=R0
        return result
    try:
        with patch.object(z.basepath,'spec',spec),patch.object(engine,'forces',force),patch.object(z,'instrument',fixed_step):
            raw,v=engine.simulate(s,sd,sm.MAIN,out/'whole',prior)
    finally:z.activate(sm.MAIN)
    E=sm.contact(s,v).get('E90')
    ref=u=None
    if raw.get('eligible') and sm.force6.trigger(raw,E):
        ref,u=engine.simulate(s,sd,sm.W,out/'whole',prior,(raw,v),a3=True)
    use,why=sm.force6.choose_prot(raw,ref,E,sm.contact(s,u).get('E90'))
    q,pose=(ref,u) if use else (raw,v)
    row=engine.decorate(s,q,pose,src.pocket(h),out/'picked')['D2']
    row.update(bag=bag,initial=raw.get('init'),terminal=q.get('terminal'),selection=why,selected=q['arm'])
    sm.record(dst,dict(row=row,main=raw,anchors=list(ids),paired_start=paired_start,release=.25,suffix=ref))

def grow(r,i,pairs,crystal):
    rng=np.random.default_rng(642011+i+1000*crystal)
    out=TMP/'growing'/('crystal' if crystal else 'CD')/str(i)
    out.mkdir(parents=True,exist_ok=True)
    dst=out/'summary.json'
    if dst.exists():return
    if crystal:
        ex=src.example(r,rng)
        _,_,pdb=pickle.loads(zlib.decompress((TMP/'full'/r['cache']).read_bytes()))
        (out/'protein.pdb').write_text(pdb)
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
    rec=dict(i=i,pocket=h,k=ex.nfrag,pdb=r['pdb'],lig_pdb=r.get('lig_pdb',r['pdb']),provenance=provenance,eligible=ex.nfrag>=4)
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
    file.write_bytes(obj.ToBinary())
    ref=dict(path=str(file.relative_to(TMP)),sha256=sha(file))
    full_rmsd=float((xy-ex.graph.ref_pos[ex.P:ex.P+ex.N]).square().sum(1).mean().sqrt())
    rec.update(metrics,anchors=ex.anchor.nonzero().flatten().tolist(),geometry=info,full_rmsd=full_rmsd,ref=ref)
    write(dst,rec)

d1,d2=probes.load_panels()
for a,b in list(zip(d1,d2,strict=True))[rank::3]:
    for r in (a,b):probes.run_arm(sm,engine,r,0)
    soft(b)
pairs=read(TMP/'sources.json')
for crystal,rows in enumerate([src.rows['test_dev'],src.growth]):
    check(len(rows)==30,'growth panel')
    for i in range(rank,30,3):grow(rows[i],i,pairs,crystal)
locked()
