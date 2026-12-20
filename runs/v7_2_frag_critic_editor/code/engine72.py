"""Scoped train/dev runtime. No catalogues, reference molecules or score tables."""
from gates72 import *
from unittest.mock import patch
from types import ModuleType
import force6,contextlib
from rdkit import Chem
# The older Dataset module imports a dataset writer just to name unused SQL helpers.
# Avoid loading the writer or any of its data dependencies.
os.environ['CROSSDOCKED_ROOT']=os.environ['CROSSDOCKED_SPLIT']=str(BIG/'no_reference')
def blocked(*args,**kw):raise Red('historical dataset loader disabled')
prep=ModuleType('sigmadesign6.prepare')
prep.ro=blocked;prep.ORIGINAL=BIG/'no_reference'
sys.modules[prep.__name__]=prep
import backend4,model_v15,draw4,model4,cache4,protein4
from backend4 import Engine,fragment,to_world,OLD
from data4 import Store
MAIN='M2_OPEN_BASE'
W='M2_OPEN_W1_UNCOND'
A3='A3_Ref_B90_M'
WORK=S/'tmp/work'
DEV=Path(os.environ['DEV_ARCHIVE'])
def locked(d,n):
    require(sha(d/n)==manifest(d)[n],'checksum '+n)
    return read(d/n)
def runtime():
    p=Path(os.environ['OUT'])
    (p/'checks').mkdir(parents=True,exist_ok=True)
    doc=locked(A,'BACKEND_LOCK.json')
    for name in ['CONFIG_FROZEN.yaml','PROTOCOL.json','GEOMETRY_GUARDS.json','checks/calibration.json']:
        expect=doc['scoped_protocol_sha'] if name=='PROTOCOL.json' else next(h for k,h in doc['hashes'].items() if k.endswith('/official/'+name))
        src=WORK/'engine'/name
        require(sha(src)==expect,'engine configuration')
        if not (p/name).exists():shutil.copyfile(src,p/name)
        require(sha(p/name)==expect,'cached engine configuration')
    write(p/'INPUT_MANIFEST.csv','id\n')
    import probe as z,dual
    require(z.O==p and not z.rows and z.version==doc['scoped_protocol_sha'],'runtime isolation')
    z.activate(MAIN)
    return z,dual

def prep_deco():
    import placement,decorate
    local=dict(vars(placement))
    for name in ('directions','bridge_normal','directions_v2'):
        fragment(D/'sigmadesign6/chemistry.py',name,local,True)
    fragment(OLD/'runtime_v6a.py','tips_v2',local)
    local['cdist']=lambda a,b:np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    fragment(OLD/'placement.py','distances',local)
    fragment(OLD/'placement.py','trial',local,True)
    place=fragment(OLD/'placement.py','place_decor',local,True)
    observe=fragment(OLD/'decorate.py','observe',{**vars(decorate),'tips_v2':local['tips_v2']})
    def clean(m,x,f,occupied,pk):
        p,sample,ob=observe(m,x,f,occupied,pk)
        p['x'][:,9]=0
        ob.graph.x[len(ob.pocket_pos):,9]=0
        return p,sample,ob
    return clean,place
def to_edges(s,sel):
    out=[]
    atom_off=np.cumsum([0]+[len(b['q']) for b in s.l.bodies])
    for e,d in sel.items():
        aa,bb=s.atoms[e].tolist();i,j=int(s.f[aa]),int(s.f[bb])
        u,v=s.opt[int(s.off[e])+d,:2].tolist()
        out.append(tuple(map(int,[i,aa-atom_off[i],j,bb-atom_off[j],u-s.l.candidate_offsets[i],v-s.l.candidate_offsets[j]])))
    return out
def contact(s,pose):
    return force6.soft(pose['core_A'],s.pk.xyz,s.rl,s.rp)
def fingerprint(engine):
    f=engine.fingers()
    require(f==read(S/'FROZEN_AFTER.json')['before']==engine.identity,'frozen engine weights changed')
    require(not (torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32 or torch.backends.cudnn.benchmark) and torch.are_deterministic_algorithms_enabled(),'FP32/determinism')
    return f
class Sampler(Engine):
    def __init__(self,src,dev):
        self.src=src;self.sol=src.sol;self.dev=dev
        z,dual=runtime();self.z=z
        self.enc=encoder(dev)
        self.edge=linker.C1(128)
        self.edge.load_state_dict(load(LINK/'best_linker_c1b.pt')['decoder'])
        self.direction=linker.baseline(128,dev)
        self.deco=model_v15.DecorationDecoder(128)
        self.deco.load_state_dict(load(ARM/'best_armA_cd_scratch.pt')['decoder'])
        self.net=dict(SigmaDock=self.enc,C1b=self.edge,C0=self.direction,Deco_ArmA=self.deco)
        for m in self.net.values():m.to(dev).eval().requires_grad_(False)
        self.identity=self.fingers();fingerprint(self)
        z.c.dev=dev;z.c.enc=self.enc;z.c.dec=self.edge;z.c.d=self.enc.native
        z.c.d.diffuser._so3_diffuser.set_device(dev)
        z.c.layouts=z.c.m2=self.sol.layouts;z.c.refs=self.sol.bank.refs
        self.clean,self.place=prep_deco()
        self.finish=fragment(S/'code/gpu6.py','finish',dict(Chem=Chem,torch=torch,np=np,json=json))
        dual.combine=self.control=force6.mount(dual)
        self.cfg=read(S/'CONFIG.json')
        require(self.cfg['arms'][A3]==[.90,0,self.cfg['alpha']['M']] and z.spec(MAIN)['time'][6]==.2713574469089508,'schedule')
    def hybrid(self,s,o,h):
        # C1b binary score at native zero threshold and C0 directions, as in closure_c1b.
        c,=self.edge([o],[h])
        logits=self.edge.predict_bonds(c)[:,:2]
        k,=self.direction([o],[h])
        seq=linker.templates(self.direction,k,list(range(len(s.l.pairs))))
        raw=linker.finite(torch.cat((logits[:,1]-logits[:,0],*seq)),'hybrid').cpu().numpy()
        return raw[:len(logits)],np.split(raw[len(logits):],s.off[1:-1])
    def sample(self,h,bag,pk,folder,existing=None):
        z=self.z;i=seed('backend_id',h)
        keys=tuple(self.sol.keys[c] for c in bag)
        path=folder/'inputs'/f'{i}.pt'
        if existing is None:
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():cached(path,dict(keys=keys,graph=pk['graph'],element=pk['element']))
        else:require(sha(path)==existing,'dev input')
        z.c.archive=folder;z.c.sample.cache_clear();z.rows.clear()
        z.rows[i]=dict(id=i,complex=i,parent=-1,mono=0,panel='dev',stratum=z.strata(len(bag)),input_sha=sha(path))
        s=z.sample(i)
        require(s.keys==keys and s.l.total<=250000,'bag mismatch')
        force6.align(s,pk)
        return s
    def terminal(self,s,bag,h,v):
        pk=self.src.pocket(h)
        g=pk['graph']
        require(torch.equal(self.z.validate(s,v['T'],v['R'])[0],v['core_A']),'terminal coordinates')
        self.z.check(s,v['output'])
        x=NS(id=s.i,h=h,bag=list(bag),target=[-1]*s.n,edges=to_edges(s,v['output']),T=(v['T']*SCALE).numpy(),rot=v['R'].numpy(),
             t=torch.tensor(self.z.spec(MAIN)['time'][17]),g=g,rp=rad(pk['element'].tolist()),center=g['pos'][g['node_entity']==4].mean(0).numpy(),
             y=[-1]*s.n,u=-1,real=True)
        for i,a,j,b,u,w in x.edges:
            require(self.src.atoms[bag[i]][u]==a and self.src.atoms[bag[j]][w]==b,'endpoint index')
        return x
    def simulate(self,s,sd,name,folder,prior,main=None,rewind=False):
        z=self.z
        path=folder/(name+'.json');model=folder/(name+'.pt')
        if path.is_file():
            row=read(path)['row']
            pose=load(model) if row['complete'] else None
            if pose:require(z.hash_t(pose['T'],pose['R'])==row['terminal'],'resume terminal')
            return row,pose
        start=8 if name==W else 6 if rewind else 0
        oldspec=z.basepath.spec;oldinit=z.init_task
        def spec(a):
            sch=oldspec(a)
            if a==MAIN and start==6:return dict(sch,start=6,refresh=[k for k in sch['refresh'] if k>=6])
            return sch
        def init(*a):
            # M2 remains open. The supplied pose occupies step 6, with no new prior draw.
            t=oldinit(*a)
            if start==6:t.start=6
            return t
        def linked(a,i,seed0):
            require(a==MAIN and seed0==sd and i==s.i and main is not None,'suffix origin')
            return dict(row=main[0]),main[1]
        self.control.policy=lambda k:(self.cfg['alpha']['M'] if name==W else 0.,.9)
        try:
            with patch.object(z,'prior',lambda *args:tuple(t.clone() for t in prior)),patch.object(z,'init_task',init),patch.object(z,'linked',linked),patch.object(z.basepath,'spec',spec),patch.object(z.basepath.move,'heads',self.hybrid):
                result,=z.simulate([(s.i,sd)],name,False)
        except FloatingPointError as ex:
            if not ex.args or not isinstance(ex.args[0],tuple) or ex.args[0][0]!='guard':raise
            # Named, finite motion guard failures stay in the denominator.
            stop=z.O/'STOP.json'
            if stop.is_file():stop.replace(folder/(name+'.motion_guard.json'))
            result=dict(row=dict(arm=name,complete=0,eligible=0,success=0,status='severe_motion_guard',guard=list(ex.args[0])),steps=[])
        row=result['row'];v=None
        if row['complete']:
            require([a['k'] for a in result['steps']]==list(range(start,17)) and row['steps']==17-start,'step grid')
            require(row['init']==z.hash_t(*prior) if name==MAIN else row['init']==main[0]['terminal'],'unexpected pose reset')
            if name==W:require(all(a['prot_alpha']==self.cfg['alpha']['M'] and a['prot_c']==.90 and a['prot_dummy_force']==0 for a in result['steps']),'A3 force')
            z.loc(name,s.i,sd).with_suffix('.pt').replace(model)
            v=z.saved(model)
            require(row['terminal']==z.hash_t(v['T'],v['R']) and v['protocol']==z.version,'trajectory hash')
        z.dump(path,result)
        return row,v
    @torch.no_grad()
    def generate(self,h,sd,bag,folder,rewound=None):
        z=self.z;pk=self.src.pocket(h);s=self.sample(h,bag,pk,folder)
        prior=z.start(s.i,sd) if rewound is None else rewound
        raw,v=self.simulate(s,sd,MAIN,folder,prior,rewind=rewound is not None)
        need=bool(raw.get('eligible') and (rewound is not None or force6.trigger(raw,contact(s,v)['E90'])))
        ref=u=None
        if need:ref,u=self.simulate(s,sd,W,folder,prior,(raw,v))
        use,why=force6.choose_prot(raw,ref,contact(s,v)['E90'] if v else None,contact(s,u)['E90'] if u else None)
        q,pose=(ref,u) if use else (raw,v)
        require(not raw['success'] or q['success'],'A3 regression')
        out=dict(success=0,valid_bare=0,valid_final=0,bare_success=int(q['success']),added=0,strict=0,connected=q.get('connected',0),physical=q.get('physical',0),
                 failure=[k for k in ('short','long','bad_direction','n_targets_bad','hard_overlaps','nonbond_clashes','pocket_clashes','escaped','excess') if q.get(k)],status='fail_assembly')
        row=dict(pocket=h,seed=sd,bag=bag,output=out,selected=q['arm'],selection=why,geometry={},files={},main_steps=raw.get('steps',0),suffix_steps=(ref or {}).get('steps',0))
        if pose is None:
            out['failure'].append(q['status'])
            return row,None
        if not q['connected']:out['failure'].append('disconnected')
        if not q['valid']:out['failure'].append('invalid_bare')
        out,bare,full=self.finish(self,z,s,pose,q,seed('decoration',h,sd),out)
        for kind,m in [('bare',bare),('full',full)]:
            if m is None:continue
            xyz=torch.tensor(m.GetConformer().GetPositions(),dtype=torch.float32)
            row['geometry'][kind]=force6.soft(xyz,s.pk.xyz,force6.radii(force6.elements(m)),s.rp)
            p=folder/(kind+'.rdmol')
            p.write_bytes(to_world(m,pk['frame']).ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble)))
            row['files'][kind]=dict(path=str(p.relative_to(BIG)),sha256=sha(p))
        x=self.terminal(s,bag,h,pose)
        if rewound is not None and (not need or not ref['complete']):
            out['success']=0;out['failure'].append('missing_complete_9_step_suffix')
        return row,x
