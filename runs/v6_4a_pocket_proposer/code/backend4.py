"""Minimal reference-free binding of the sealed M2/W1 trajectory and hybrid heads."""
from lock4 import *
from gpu4 import gpu,encoder,finger
from protein4 import Pockets,canonical,OnlyGraph
from witness4 import Solver
import torch,numpy as np,linker,model_v15,time,ast,inspect
from types import SimpleNamespace
from unittest.mock import patch
from rdkit import Chem
from sigmadesign6.physical import conformer
from sigmadesign6.chemistry import sites

def fragment(filename,name,env,fp32=False):
    # Import a pinned function without executing historical module entry points.
    text=Path(filename).read_text()
    fn,=[p for p in ast.parse(text).body if isinstance(p,ast.FunctionDef) and p.name==name]
    body=ast.get_source_segment(text,fn)
    if fp32:
        body=body.replace('.astype(float)','.astype(np.float32)').replace('dtype=np.float64','dtype=np.float32')
        body=body.replace('np.sqrt(3)','np.sqrt(np.float32(3))').replace('np.sqrt(2/3)','np.sqrt(np.float32(2/3))')
    exec(compile(body,str(filename)+'::'+name,'exec'),env)
    return env[name]

def protocol(directory):
    cfg=read('CONFIG.json');doc=read('BACKEND_LOCK.json')
    assert cfg['backend_sha']==sha(R/'BACKEND_LOCK.json')
    assert doc['hashes']==source_lock() and cfg['witness_sha']==sha(R/'code/witness4.py')
    assert assets()==doc['assets']
    os.environ['OUT']=str(directory)
    os.environ['OFF']=str(R/'tmp/no_reference_access')
    assert prepare(directory)==doc['scoped_protocol_sha']
    import probe as z, rescore, tree_decode
    assert Path(z.__file__)==F/'code/probe.py' and Path(z.c.__file__)==VM/'core.py'
    assert z.O==directory and not z.rows
    assert z.proto==scoped_protocol() and z.cfg['final']['threshold']==.5
    assert z.proto['sources'][SUFFIX]==MAIN and SUFFIX in z.fixed and MAIN not in z.fixed
    assert z.c.ck==C0.relative_to(V)
    z.activate(MAIN)
    return z,rescore

def prepare_deco():
    # Use the previously checked observation, port masking and gating bodies.
    # FP32 for direction arithmetic and placement. No historical dataset is instantiated.
    import runtime_v6a as rt,placement,decorate
    local=dict(vars(placement))
    for fn in ('directions','bridge_normal','directions_v2'):
        fragment(D/'sigmadesign6/chemistry.py',fn,local,True)
    fragment(OLD/'runtime_v6a.py','tips_v2',local)
    local['cdist']=lambda a,b:np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    fragment(OLD/'placement.py','distances',local)
    local['trial']=fragment(OLD/'placement.py','trial',local,True)
    place=fragment(OLD/'placement.py','place_decor',local,True)
    obs=fragment(OLD/'decorate.py','observe',{**vars(decorate),'tips_v2':local['tips_v2']})
    clean=fragment(PK/'code/decorate_pk.py','inputs',dict(np=np,torch=torch,Chem=Chem,legacy=SimpleNamespace(observe=obs)))
    return clean,place

def geom(m,x,pocket,old,edges=()):
    # All heavy ligand atoms; no hop>=2 distance is excluded. Count pairs, not rows.
    n=len(x)
    assert x.dtype==pocket.dtype==np.float32 and n==m.GetNumAtoms() and min(n,len(pocket))>0
    assert np.isfinite(x).all() and np.isfinite(pocket).all()
    pairs=np.linalg.norm(x[:,None]-x[None,:],axis=2)
    prot=np.linalg.norm(x[:,None]-pocket[None,:],axis=2)
    assert np.isfinite(pairs).all() and np.isfinite(prot).all()
    use=np.triu(np.ones((n,n),bool),1)
    for b in m.GetBonds():
        i,j=sorted([b.GetBeginAtomIdx(),b.GetEndAtomIdx()]);use[i,j]=False
    intra=(pairs<1.60)&use;protein=(prot<1.50)
    e={tuple(sorted(t)) for t in edges}
    angles=[];new=[];assembled=[]
    from itertools import combinations
    for atom in m.GetAtoms():
        j=atom.GetIdx()
        for a,b in combinations([i.GetIdx() for i in atom.GetNeighbors()],2):
            u=x[a]-x[j];v=x[b]-x[j]
            if min(pairs[a,j],pairs[b,j])<1.e-7:deg=0.
            else:deg=float(np.degrees(np.arccos(np.clip((u@v)/(pairs[a,j]*pairs[b,j]),-1.,1.))))
            assert np.isfinite(deg)
            angles.append(deg)
            if max(a,j,b)>=old:new.append(deg)
            elif (min(j,a),max(j,a)) in e or (min(j,b),max(j,b)) in e:assembled.append(deg)
    return dict(protein=int(protein.sum()),intra=int(intra.sum()),new_protein=int(protein[old:].sum()),
        new_intra=int(intra[:,old:].sum()),min_protein=float(prot.min()),min_nonbond=float(pairs[use].min()) if use.any() else None,
        min_angle=min(angles,default=None),hop2_angles=len(angles),angles_lt85=sum(q<85 for q in angles),
        cross_angles_lt85=sum(q<85 for q in assembled),added_angles_lt85=sum(q<85 for q in new))
def stereo(m,x):
    obj=conformer(m,x)
    Chem.RemoveStereochemistry(obj)
    Chem.AssignStereochemistryFrom3D(obj,replaceExistingTags=True)
    Chem.AssignStereochemistry(obj,force=True,cleanIt=True)
    info=Chem.FindPotentialStereo(obj)
    flags=[(str(t.type),int(t.centeredOn),str(t.specified)) for t in info]
    return obj,dict(potential=flags,undefined=sum(v[2]!='Specified' for v in flags))
def to_world(m,frame):
    x=torch.from_numpy(m.GetConformer().GetPositions())
    world=x@frame['axes'].double().T+frame['origin'].double()
    assert torch.isfinite(world).all()
    assert ((world-frame['origin'].double())@frame['axes'].double()-x).abs().max()<1e-5
    return conformer(m,world.numpy())

class Engine:
    def __init__(self,sol,z,rescore,dev):
        self.sol,self.z,self.rescore,self.dev=sol,z,rescore,dev
        self.enc=encoder(dev)
        assert finger(self.enc)==read('UNIT_TESTS.json')['protein']['frozen_before']
        self.edge=linker.C1(self.enc.width)
        source=torch.load(LINK/'best_linker_c1b.pt',map_location='cpu',weights_only=False)
        assert source['stage']==2 and source['step']==16000
        self.edge.load_state_dict(source['decoder'],strict=True)
        self.direction=linker.baseline(self.enc.width,dev)
        self.deco=model_v15.DecorationDecoder(self.enc.width)
        a=torch.load(ARM/'best_armA_cd_scratch.pt',map_location='cpu',weights_only=False)
        assert a['arm']=='A' and a['step']==20000 and a['encoder']==PINS[CKPT]
        self.deco.load_state_dict(a['decoder'],strict=True)
        self.net=dict(SigmaDock=self.enc,C1b=self.edge,C0=self.direction,Deco_ArmA=self.deco)
        for m in self.net.values():m.to(dev).eval().requires_grad_(False)
        self.identity=self.fingers()
        z.c.dev=dev;z.c.enc=self.enc;z.c.dec=self.edge;z.c.d=self.enc.native
        z.c.d.diffuser._so3_diffuser.set_device(dev)
        z.c.layouts=z.c.m2=sol.layouts;z.c.refs=sol.bank.refs
        assert z.c.d.model.rel_distance
        def prior(i,sd,write):
            assert not write
            t,u=z.start(i,sd)
            z.validate(z.sample(i),t,u)
            return t,u
        z.prior=prior
        self.hybrid=fragment(PK/'code/eval_pk.py','split_head',dict(np=np,torch=torch,linker=linker))(z,self.edge,self.direction)
        self.clean,self.place=prepare_deco()
    def fingers(self):return {k:finger(v) for k,v in self.net.items()}
    def verify(self):
        assert self.identity==self.fingers()
        assert source_lock()==read('BACKEND_LOCK.json')['hashes'] and assets()==read('INPUT_LOCK.json')
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    @torch.no_grad()
    def decorate(self,s,sel,m,x,stream):
        occ={int(t) for e in sel for t in s.atoms[e]}
        f=s.f.numpy();n=len(x)
        assert occ=={a for bond in m.GetBonds() for i,j in [(bond.GetBeginAtomIdx(),bond.GetEndAtomIdx())] if f[i]!=f[j] for a in [i,j]}
        cleared=Chem.Mol(m)
        for atom in cleared.GetAtoms():atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if not sites(cleared,occ):
            return dict(valid=1,attached=0,fallbacks=0,actions=[],reason='no_ring_sites',chiral_nonzero=0,occupied_edits=0),cleared,x
        p,sample,ob=self.clean(cleared,x,f,occ,s.pk)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(stream)
            h=model_v15.encode(self.enc,[ob])
            assert not h[0]['chem'][:,9].count_nonzero()
            y=model_v15.finite(self.deco(h),'Deco_ArmA')
            assert y.dtype==torch.float32
            prob=model_v15.finite(y.softmax(-1),'Deco probabilities').cpu().numpy()
        data,acts,md,xd=self.place(p,sample,s.pk.xyz.numpy(),prob,True)
        assert not occ.intersection(a['anchor'] for a in acts)
        for b in md.GetBonds():
            a,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
            if max(a,j)>=n:assert min(a,j) not in occ
        assert xd.dtype==np.float32 and np.isfinite(xd).all()
        data.update(chiral_nonzero=0,occupied_edits=0,occupied=sorted(occ),ring_occupied=int(p['port_occupied'].sum()),
            actions=[[a[k] for k in ('anchor','slot','top','chosen')] for a in acts])
        return data,md,xd
    @torch.no_grad()
    def run(self,keys,protein,sd,h,folder):
        """Folder and h identify a task and its RNG stream. The only molecular inputs are keys and protein."""
        z=self.z;folder=Path(folder)
        folder.mkdir(exist_ok=False,parents=True)
        assert set(protein)=={'graph','element'}
        i=seed('backend_id',h)
        # Stable ID across method arms for one pocket. The same base stream is independent of proposal retries.
        stream=seed('decoration',h,sd)
        bundle=dict(keys=tuple(keys),graph=protein['graph'],element=protein['element'])
        fp=folder/'inputs'/f'{i}.pt'
        fp.parent.mkdir()
        torch.save(bundle,fp)
        z.c.archive=folder;z.c.sample.cache_clear()
        z.rows.clear();z.rows[i]=dict(id=i,complex=i,parent=-1,mono=0,panel='dev',stratum=z.strata(len(keys)),input_sha=sha(fp))
        assert z.rows is z.c.rows and z.sample is z.c.sample
        s=z.sample(i)
        assert s.keys==tuple(keys) and s.l.total<=250000
        pri= z.hash_t(*z.prior(i,sd,False))
        out=dict(backend=1,stable_id=i,input_sha=sha(fp),prior_sha=pri,layout_total=s.l.total,
             seeds=dict(seed=sd,prior=z.rng(i,sd,0,'prior'),deco=stream,deco_edge_frame=20261217,
             reverse=[z.rng(i,sd,k,'reverse') for k in range(17)],
             native_frame=[z.rng(i,sd,k,'native_frame') for k in range(17)],
             connector=[z.rng(i,sd,k,'connection_frame') for k in range(18)]),
             trigger=0,adopt=0,connected=0,physical=0,bare_success=0,valid_bare=0,valid_final=0,success=0,strict=0,
             added=0,raw_s=0.,w1_s=0.,failure=[],status='fail_assembly')
        def phase(name):
            torch.cuda.synchronize();start=time.perf_counter()
            try:
                result,=z.simulate([(i,sd)],name,False)
            except FloatingPointError as exc:
                if not (len(exc.args)==1 and type(exc.args[0])==tuple and exc.args[0][0]=='guard'):raise
                # A finite, named geometry guard is a physical sample failure, never a numeric exception.
                out['guard']=list(exc.args[0]);out['failure'].append('severe_motion_guard')
                return None
            finally:
                torch.cuda.synchronize();out['raw_s' if name==MAIN else 'w1_s']=time.perf_counter()-start
            row=result['row']
            if row['complete']:
                assert row['steps']==z.spec(name)['terminal']-z.spec(name)['start']
            z.dump(z.loc(name,i,sd),result)
            return row
        with patch.object(z.basepath.move,'heads',self.hybrid):
            raw=phase(MAIN);suffix=None
            if raw is None:return out,None,None
            assert raw['init']==pri
            if raw.get('eligible') and not raw['success']:
                out['trigger']=1
                suffix=phase(SUFFIX)
                if suffix is not None:assert suffix['init']==raw['terminal']
        use=self.rescore.choose(raw,suffix)
        selected=SUFFIX if use else MAIN
        q=suffix if use else raw
        out.update(raw=raw,suffix=suffix,adopt=int(use),selected=selected,connected=int(q.get('connected',0)),
                   physical=int(q.get('physical',0)),bare_success=int(q.get('success',0)))
        for phase_name in ((MAIN,SUFFIX) if suffix else (MAIN,)):
            for ext in ('.pt','.json'):
                file=z.loc(phase_name,i,sd).with_suffix(ext)
                if file.exists():file.replace(folder/(phase_name+ext))
        for tag in ('short','long','bad_direction','n_targets_bad','hard_overlaps','nonbond_clashes','pocket_clashes','escaped','excess'):
            if q.get(tag):out['failure'].append(tag)
        if not q['complete']:
            out['failure'].append(q['status']);return out,None,None
        if not q['connected']:out['failure'].append('disconnected')
        if not q['valid']:out['failure'].append('invalid_bare')
        pose=z.saved(folder/(selected+'.pt'))
        x=pose['core_A'];sel=pose['output']
        assert torch.equal(z.validate(s,pose['T'],pose['R'])[0],x)
        assert sel==z.assess.signature(json.loads(q['output']))
        z.check(s,sel)
        mol=z.assess.compose(s,sel,x).GetMol()
        xy=x.numpy()
        prot=s.pk.xyz.numpy()
        links=[s.atoms[e].tolist() for e in sel]
        out.update(links=links,frag=s.f.tolist(),bare_contacts=geom(mol,xy,prot,len(xy),links))
        if not q['connected'] or not q['valid']:return out,None,None
        if Chem.SanitizeMol(mol,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE:
            out['failure'].append('bare_sanitize');return out,None,None
        bare,out['bare_stereo']=stereo(mol,xy)
        out['valid_bare']=1
        try:
            deco,md,xd=self.decorate(s,sel,mol,xy,stream)
        except ValueError as ex:
            if str(ex) not in ('Degenerate attachment direction','coincident neighbor'):raise
            out.update(status='fail_decoration')
            out['failure'].append(str(ex));return out,bare,None
        contacts=geom(md,xd,prot,len(xy),links)
        assert contacts['new_protein']==contacts['new_intra']==contacts['added_angles_lt85']==0
        out.update(deco=deco,final_contacts=contacts,added=deco['attached'])
        if not deco['valid']:
            out.update(status='fail_decoration')
            out['failure'].append('invalid_decoration');return out,bare,None
        decorated,out['final_stereo']=stereo(md,xd)
        out['valid_final']=int(Chem.MolFromSmiles(Chem.MolToSmiles(decorated)) is not None and len(Chem.GetMolFrags(decorated))==1)
        if not out['valid_final']:out['failure'].append('invalid_final')
        if contacts['protein']:out['failure'].append('absolute_protein_clash')
        if contacts['intra']:out['failure'].append('absolute_intra_clash')
        ok=int(out['valid_final'] and q['success'] and not (contacts['protein'] or contacts['intra']))
        out.update(success=ok,strict=int(ok and out['added']>0),all_angles_sensitivity=int(ok and not contacts['angles_lt85']),
            status='success' if ok else ('fail_assembly' if not q['success'] else 'fail_final'))
        return out,bare,decorated if out['valid_final'] else None
