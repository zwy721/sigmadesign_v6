"""Shared GPUs, one visible UUID per process. No optimizer or score imports."""
from safety import *
from protocol import proteins,SEEDS
from types import SimpleNamespace as NS
import copy,random
BEGIN=time.monotonic()
def ownership():
    card=os.environ['CARD']
    check(all(read(LOCKS/('gpu_'+v+'.lock'))['pid']==int(os.environ['M32_PARENT']) for v in (card,EXPECTED[card])),'GPU locks')
    check(card in ('0','1','2') and read('DEVICES.json')[card]['uuid']==os.environ['CUDA_VISIBLE_DEVICES'],'device identity')
def setup():
    import torch
    check(not torch.cuda.is_initialized() and torch.cuda.device_count()==1,'single card')
    dev=torch.device('cuda:0')
    prop=torch.cuda.get_device_properties(0)
    check('GPU-'+str(prop.uuid).removeprefix('GPU-')==os.environ['CUDA_VISIBLE_DEVICES'],'UUID')
    budget=int(os.environ['CAP_MIB'])*2**20
    while torch.cuda.mem_get_info()[0]<11*2**30:time.sleep(10)
    torch.cuda.set_per_process_memory_fraction(min(budget,torch.cuda.mem_get_info()[0]-9*2**30)/prop.total_memory,dev)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    check(not torch.is_autocast_enabled() and torch.arange(5.,device=dev).square().sum().item()==30,'fp32 selftest')
    ownership()
    status('GPU_CHECK_ONLY',physical=os.environ['CARD'],uuid=str(prop.uuid))
    return dev

def official_class(Sampler):
    """Mirror the pre-existing no_ring_sites rule in backend4 and v7-final.
    Empty token sets never enter the decoration network. All nonempty sets
    take the original U1 path. Selection and rollback remain in Sampler.
    """
    from sampler import contact,store_mol,record
    from geometry import sites,stereo,geom
    from rdkit import Chem
    class Official(Sampler):
        def decorate(self,s,q,pose,pk,folder):
            normal=super().decorate
            if pose is None or not q['connected'] or not q['valid']:
                return normal(s,q,pose,pk,folder)
            xy=pose['core_A'].numpy()
            sel=pose['output']
            mol=self.z.assess.compose(s,sel,pose['core_A']).GetMol()
            if Chem.SanitizeMol(mol,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE:
                return normal(s,q,pose,pk,folder)
            links=[s.atoms[e].tolist() for e in sel]
            occ={a for pair in links for a in pair}
            if sites(mol,occ):
                return normal(s,q,pose,pk,folder)
            check(not mol.GetRingInfo().NumRings() and sel==self.z.assess.signature(json.loads(q['output'])),
                  'empty-site identity')
            bare,_=stereo(mol,xy)
            path=folder/'bare.rdmol'
            prior=sha(path) if path.exists() else None
            if prior is None:
                f=store_mol(bare,pk,path)
            else:
                from geometry import to_world
                binary=to_world(bare,pk['frame']).ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble))
                check(path.read_bytes()==binary,'empty-site checkpoint drift')
                f=dict(path=str(path.relative_to(TMP)),sha256=prior,writeback_A=0.)
            ct=geom(mol,xy,s.pk.xyz.numpy(),len(xy),links)
            valid=int(Chem.MolFromSmiles(Chem.MolToSmiles(bare)) is not None and len(Chem.GetMolFrags(bare))==1)
            passed=int(valid and q['success'] and not (ct['protein'] or ct['intra']))
            fail=[k for k in ('short','long','bad_direction','n_targets_bad','hard_overlaps','nonbond_clashes',
                              'pocket_clashes','escaped','excess') if q.get(k)]
            if not valid:fail.append('invalid_final')
            if ct['protein']:fail.append('absolute_protein_clash')
            if ct['intra']:fail.append('absolute_intra_clash')
            out=dict(success=passed,strict=0,valid_bare=1,bare_success=int(q['success']),valid_final=valid,
                connected=q['connected'],physical=q['physical'],failure=fail,added=0,links=links,
                status='success' if passed else ('fail_assembly' if not q['success'] else 'fail_final'),
                bare_contacts=ct,final_contacts=ct,deco=dict(valid=valid,attached=0,fallbacks=0,actions=[],
                reason='no_ring_sites',chiral_nonzero=0,occupied_edits=0))
            g=contact(s,pose)
            rows={}
            for d in ('D0','D2'):
                record(folder/(d+'_actions.json'),[])
                files=dict(bare=f)
                geos=dict(bare=g)
                if valid:
                    files['full']=f
                    geos['full']=g
                rows[d]=dict(output=copy.deepcopy(out),geometry=geos,files=files)
            return rows
    return Official

def build(device):
    import torch,numpy as np
    events=[]
    load=torch.load
    def observe_load(path,*args,**kwargs):
        if isinstance(path,(str,Path)):
            p=Path(path).resolve()
            if p==MODEL:
                fixed(p,MODEL_SHA)
                events.append(p.name)
                check(len(events)==1,'multiple network loads')
            elif not p.is_relative_to(TMP):
                check(p in STATIC,'external model')
        return load(path,*args,**kwargs)
    torch.load=observe_load
    import dataset as ds
    from sampler import Sampler
    from network import b1net
    import sampler as sm
    from rdkit import Chem
    def atomic_mol(m,pk,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        world=sm.to_world(m,pk['frame'])
        temp=path.with_suffix('.part')
        temp.write_bytes(world.ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble)))
        saved=Chem.Mol(temp.read_bytes()).GetConformer().GetPositions()
        x=m.GetConformer().GetPositions()
        y=x@pk['frame']['axes'].double().numpy().T+pk['frame']['origin'].double().numpy()
        err=float(np.abs(saved-y).max())
        check(err<1e-12,'world output')
        temp.replace(path)
        return dict(path=str(path.relative_to(TMP)),sha256=sha(path),writeback_A=err)
    sm.store_mol=atomic_mol
    class ProteinSource(ds.Source):
        def __init__(self):
            self.test=True
            self.sol=ds.witness_b.Solver()
            self.keys=self.sol.keys
            self.ids={k:i for i,k in enumerate(self.keys)}
            self.arr=dict(np.load(A/'core_static.npz'))
            self.deg=self.arr['degree']
            self.body=[self.sol.bank.body(k) for k in self.keys]
            self.q=[b['q'].numpy() for b in self.body]
            self.atoms=[np.array(a,dtype=int) for a in self.sol.atoms]
            self.vec=[b['tip'].numpy()-q[a] for b,q,a in zip(self.body,self.q,self.atoms)]
            self.r=[ds.rad(b['x'][:,0].tolist()) for b in self.body]
            self.neg={'rg':np.array([np.sqrt(((q-q.mean(0))**2).sum(1).mean()) for q in self.q])}
            self.pks=proteins()
            check(len(self.keys)==2183 and self.arr['feat'].shape==(2183,270),'vocabulary')
        def pocket(self,h):return self.pks[h]
    random.seed(642011)
    np.random.seed(642011)
    torch.manual_seed(642011)
    src=ProteinSource()
    net=b1net(device)
    check(len(list(net.backbone.parameters()))==949 and not net.backbone.ligand_ligand_interactions,'frozen backbone')
    check(events==[MODEL.name] and not net.training and not any(p.requires_grad for p in net.parameters()),'network freeze')
    check(all(torch.isfinite(p).all() for p in net.parameters()),'nonfinite parameters')
    def finite(module,inputs,outputs):
        check(all(torch.isfinite(x).all() for x in outputs),'nonfinite M25 output')
    net.register_forward_hook(finite)
    threshold=read('CONFIG.json')['threshold']
    check(threshold==.79,'M25 editor')
    engine=official_class(Sampler)(src,net,threshold)
    check(engine.alpha==read('CONFIG.json')['A3']['alpha'],'A3 frozen coefficient')
    return engine,events

def gate(engine,events,hooks,jobs):
    import torch,numpy as np
    from scipy.spatial.transform import Rotation
    from sampler import seed,MAIN,SCALE,store_mol
    from dataset import protein,rad
    from geometry import observe
    from frames import map_obs
    from rdkit import Chem
    z,net,src=engine.z,engine.net,engine.src
    cfg=read('CONFIG.json')
    check(len(jobs)==1000 and digest(jobs)==cfg['B_pair_digest'],'paired slots')
    for job in jobs:
        i=seed('backend_id',job['pocket'])
        check(i==job['stable_id'],'backend id')
        torch.manual_seed(z.rng(i,job['seed'],0,'prior'))
        T,rot=net.denoiser.diffuser.sample_ref(len(job['bag']),engine.dev)
        check(z.hash_t(T.float().cpu(),rot.float().cpu())==job['prior'],'prior hash mismatch '+str(job['slot']))
    rng=np.random.default_rng(642011)
    tests=[]
    for i in cfg['representatives']:
        j=jobs[i*10]
        h,bag=j['pocket'],j['bag']
        pk=src.pocket(h)
        folder=TMP/'gate'/str(i)
        s=engine.sample(h,bag,pk,folder)
        T,rot=z.start(s.i,j['seed'])
        check(z.hash_t(T,rot)==j['prior'],'actual prior mismatch')
        link=z.pose(s,T,rot,0)
        idx=max(range(len(bag)),key=lambda k:len(src.q[bag[k]]))
        c=bag[idx]
        mol=src.sol.bank.reference_mol(src.keys[c])
        xyz=(src.q[c]@rot[idx].numpy().T+T[idx].numpy()*SCALE).astype('f4')
        _,_,deco=observe(mol,xyz,[0]*len(xyz),set(),pk)
        from sigmadesign6.physical import conformer
        f=store_mol(conformer(mol,xyz),pk,folder/'writeback.rdmol')
        fr=pk['frame']
        world=Chem.Mol((TMP/f['path']).read_bytes()).GetConformer().GetPositions()
        err=float(np.abs((world-fr['origin'].double().numpy())@fr['axes'].double().numpy()-xyz).max())
        check(err<1e-4 and f['writeback_A']<1e-12,'writeback drift')
        def run(q,t):
            def move(x):return x.double()@q+t
            g=dict(pk['graph'],pos=move(pk['graph']['pos']))
            e=NS(id=s.i,h=h,g=g,rp=rad(pk['element'].tolist()),bag=bag,edges=[],
                 T=(T*SCALE).double().numpy()@q.numpy()+t.numpy(),rot=q.numpy().T@rot.double().numpy(),
                 t=torch.tensor(z.spec(MAIN)['time'][17]))
            edit,e=src.editor_features(e)
            out={}
            force={}
            for name,obs in zip(['link','edit','deco','pocket'],[map_obs(link,move),edit,map_obs(deco,move),protein(g)]):
                local,(force[name],),feat=net.production([obs])
                out[name+'_h']=feat[0]
                if name=='link':
                    (out['edge'],ports),=net.linker_head(local,feat)
                    out['port']=torch.cat(ports)
                elif name=='edit':
                    out['critic'],out['editor']=net.editor_head(feat,[e])
                    out['health']=e.geo
                elif name=='deco':
                    out['probe18']=local[0].probe
                    out['deco']=net.deco_head(feat,local)
                else:out['bag']=net.bag_head(feat,[[]])
            return out,force
        ref,base=run(torch.eye(3,dtype=torch.double),torch.zeros(3,dtype=torch.double))
        for r in range(3):
            q=torch.from_numpy(Rotation.random(random_state=rng).as_matrix())
            got,forces=run(q,torch.from_numpy(rng.normal(size=3)*3))
            dif={k:float((got[k]-x).abs().max()) for k,x in ref.items()}
            check(max(dif.values())<1e-5,'head invariance '+str(dif))
            dif.update({k+'_force':float((forces[k]-x@q.to(x)).abs().max()) for k,x in base.items()})
            check(np.isfinite(list(dif.values())).all() and max(dif.values())<1e-4,'production SE(3) '+str(dif))
            tests.append(dict(id=i,transform=r,max_abs=dif,roundtrip_A=err,initial=j['prior']))
    tests_doc=dict(passed=True,hooks=hooks,model_loads=events,sha256=MODEL_SHA,reference_ligand_reads=0,
        historical_weight_reads=0,config_sha=sha(R/'CONFIG.json'),raw_graph='protein data projected by CPU before GPU',
        alignment={'pocket':1000,'R1':1000,'prior_regenerated':1000,'boxes':100,'receptors':99,'known_NA':[24]},
        frame='production protein frame, synchronous edge RNG, FP64 transformations, FP32 inference',rigid=tests,
        max_se3=max(max(t['max_abs'].values()) for t in tests),world_max_A=max(t['roundtrip_A'] for t in tests),
        elapsed_s=time.monotonic()-BEGIN)
    tests_doc.update(max_head=max(v for t in tests for k,v in t['max_abs'].items() if not k.endswith('_force')),
        max_force=max(v for t in tests for k,v in t['max_abs'].items() if k.endswith('_force')),
        hooks_by_arm=read(TMP/'hook_tests.json'),protocol_audit=sha(R/'AUDIT.json'),
        devices=read('DEVICES.json'),code=read(TMP/'generation_code.json'))
    write('VERIFY.json',tests_doc)
    status('GATE_PASS',seconds=tests_doc['elapsed_s'],max_se3=tests_doc['max_se3'],world=tests_doc['world_max_A'])

def validate(doc,s,h,sd):
    check((doc['slot'],doc['pocket'],doc['seed'])==(s,h,sd),'resume slot drift')
    for d,x in doc['results'].items():
        check(not x['before_pass'] or x['output']['success'],'pass regression')
        for f in x['files'].values():
            fixed(TMP/f['path'],f['sha256'])
        if x['output']['success']:check('full' in x['files'],'missing world file')
def branches(engine,jobs):
    from sampler import MAIN,record
    cfg=read('CONFIG.json')
    audit=read('VERIFY.json')
    check(audit['passed'] and audit['config_sha']==sha(R/'CONFIG.json'),'gate missing')
    fixed(R/'AUDIT.json',audit['protocol_audit'])
    for k,v in audit['code'].items():fixed(R/'code'/k,v)
    journal={}
    status('GENERATION',panel=PANEL,slots=1000)
    from pool import claim,commit
    for n,s in enumerate(claim(),1):
        if (R/'STOP.json').exists():raise SystemExit(1)
        sd=SEEDS[s%10]
        h=cfg['pockets'][s//10]['pocket']
        folder=TMP/PANEL/f'{s:04}'
        folder.mkdir(parents=True,exist_ok=True)
        if PANEL=='B':
            bag=jobs[s]['bag']
        else:
            pp=folder/'proposal.json'
            if not pp.exists():record(pp,engine.propose(h,sd))
            choice=read(pp)
            bag=choice['bag']
            at=choice['attempts']
            check(1<=len(at)<=8 and ((bag is None and len(at)==8 and all(v['status']!='feasible' for v in at))
                  or (bag==at[-1]['bag'] and at[-1]['status']=='feasible')),'proposal status')
            journal[str(pp.relative_to(TMP))]=sha(pp)
        for mode in ('NN','A3'):
            out=folder/(mode+'.json')
            if not out.exists():
                if bag is None:
                    stub=dict(output=dict(status='no_feasible_proposal',success=0,strict=0,added=0,failure=['proposal']),
                              geometry={},files={},tried=False,edited=False,before_pass=0)
                    doc=dict(results=dict(D0=stub,D2=stub),audit={})
                else:doc=engine.branch(h,sd,bag,folder,mode=='A3')
                record(out,dict(doc,slot=s,pocket=h,seed=sd,mode=mode,panel=PANEL,initial_bag=bag))
            doc=read(out)
            validate(doc,s,h,sd)
            check(doc['mode']==mode and doc['panel']==PANEL and doc['initial_bag']==bag,'resume pairing')
            journal[str(out.relative_to(TMP))]=sha(out)
        if bag is not None:
            trajectory=read(folder/'common'/(MAIN+'.json'))['row']
            if trajectory.get('complete'):
                check(trajectory['steps']==17 and (PANEL=='C' or trajectory['init']==jobs[s]['prior']),'paired main grid')
        if WORKER:
            commit(s,journal)
            journal={}
        if n%10==0 or n==1:
            ownership()
            status('GENERATION',panel=PANEL,worker=WORKER,done=n,last=s,seconds=round(time.monotonic()-BEGIN,2))
    import torch
    status('WORKER_DONE',worker=WORKER,peak_MiB=torch.cuda.max_memory_reserved()/2**20)
    if PANEL=='C':
        write(TMP/(WORKER+'.ready'),{'pid':os.getpid()})
        while not (R/'GENERATION_LOCK_CD100.json').exists():
            if (R/'STOP.json').exists():raise SystemExit(1)
            time.sleep(.25)
def main():
    check(PANEL in ('B','C') and not (R/'GENERATION_LOCK_CD100.json').exists(),'generation state')
    if os.environ.get('TEST_ARM'):
        write(TMP/(os.environ['TEST_ARM']+'.hooks'),hook_test())
        return
    check(bool(WORKER),'worker identity')
    verify_code()
    hooks=hook_test()
    for key,h in IGSO.items():fixed(TMP/'igso'/IG/key,h)
    dev=setup()
    import torch
    with torch.no_grad():
        engine,events=build(dev)
        jobs=read(TMP/'bags.json') if PANEL=='B' else None
        if PANEL=='B':
            check(digest(jobs)==read('CONFIG.json')['B_pair_digest'],'bag digest')
            if os.environ.get('GATE_ONLY')=='1':
                gate(engine,events,hooks,jobs)
                return
        write(TMP/('audit_'+(WORKER or PANEL)+'.json'),dict(loads=events,hooks=hooks,uuid=os.environ['CUDA_VISIBLE_DEVICES']))
        branches(engine,jobs)
if __name__=='__main__':
    def start():
        try:main()
        except RuntimeError as ex:
            if 'out of memory' in str(ex).lower():
                import torch
                torch.cuda.empty_cache()
            raise
    guard(start,WORKER or PANEL)
