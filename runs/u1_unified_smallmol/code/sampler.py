"""U1 inference. Only the audited development protocol and pure geometric
mechanics are reused. No previous encoder, decoder or proposal weights.
"""
from safety import R,A,Z,V5,TMP,check,read,write,sha,fixed
from pathlib import Path
import hashlib, os, sys, json, shutil, importlib
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import torch
from rdkit import Chem
import force6
from dataset import protein, rad
import witness_b
from unified_model import M, SCALE
from sigmadock.diff.denoiser import get_lig_idxs
from frames import frame
from geometry import geom, stereo, to_world, observe, place_decor, rollback
S=Path(os.environ['S'])
MAIN='M2_OPEN_BASE'
W='M2_OPEN_W1_UNCOND'

def seed(*parts):
    data=json.dumps(parts,separators=(',',':'),ensure_ascii=False,sort_keys=True,allow_nan=False)
    return int(hashlib.sha256(data.encode()).hexdigest()[:15],16)

def runtime():
    p=Path(os.environ['OUT'])
    check(p.parent==TMP,'sandbox output')
    (p/'checks').mkdir(parents=True,exist_ok=True)
    fixed(A/'BACKEND_LOCK.json','9499459b16c8e17b4067e3cf43fc71bebb7ba95fdf921d0acace549bbf7523ed')
    doc=read(A/'BACKEND_LOCK.json')
    for name in ['CONFIG_FROZEN.yaml','PROTOCOL.json','GEOMETRY_GUARDS.json','checks/calibration.json']:
        expect=doc['scoped_protocol_sha'] if name=='PROTOCOL.json' else next(h for k,h in doc['hashes'].items() if k.endswith('/official/'+name))
        src=S/'tmp/work/engine'/name
        fixed(src,expect)
        if not (p/name).exists():shutil.copyfile(src,p/name)
        fixed(p/name,expect)
    write(p/'INPUT_MANIFEST.csv','id\n')
    # Select the mechanics dependency, avoiding the unrelated GEOM cache module named shared.
    base=V5/'experiments/2026-12/14/independent_system_audit'
    sys.path.insert(0,str(base))
    try:
        import shared
        check(Path(shared.__file__)==base/'shared.py','ambiguous mechanics import')
    finally:
        sys.path.pop(0)
    import probe as z,dual
    check(z.O==p and z.version==doc['scoped_protocol_sha'],'development scope')
    z.basepath.move.equiv=importlib.import_module('sigmadock.net.model')
    z.activate(MAIN)
    return z,dual

def to_edges(s,sel):
    out=[]
    atom_off=np.cumsum([0]+[len(b['q']) for b in s.l.bodies])
    for e,d in sel.items():
        aa,bb=s.atoms[e].tolist()
        i,j=int(s.f[aa]),int(s.f[bb])
        u,v=s.opt[int(s.off[e])+d,:2].tolist()
        out.append(tuple(map(int,[i,aa-atom_off[i],j,bb-atom_off[j],u-s.l.candidate_offsets[i],v-s.l.candidate_offsets[j]])))
    return out

def record(path,doc):
    write(path,json.dumps(doc,default=lambda n:n.item(),allow_nan=False,ensure_ascii=False)+'\n')

def store_mol(m,pk,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    world=to_world(m,pk['frame'])
    path.write_bytes(world.ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble)))
    check(np.array_equal(Chem.Mol(path.read_bytes()).GetConformer().GetPositions(),
                         world.GetConformer().GetPositions()),'world coordinates')
    return dict(path=str(path.relative_to(TMP)),sha256=sha(path))

def contact(s,v):
    return force6.soft(v['core_A'],s.pk.xyz,s.rl,s.rp) if v else {}

class Sampler:
    def __init__(self,src,net,threshold):
        self.src=src
        self.net=net
        self.threshold=threshold
        self.sol=src.sol
        self.dev=next(net.parameters()).device
        z,dual=runtime()
        self.z=z
        z.c.dev=self.dev
        z.c.d=net.denoiser
        z.c.d.diffuser._so3_diffuser.set_device(self.dev)
        z.c.layouts=z.c.m2=self.sol.layouts
        z.c.refs=self.sol.bank.refs
        if not hasattr(dual,'u1_base'):
            dual.u1_base=dual.combine
        dual.combine=dual.u1_base
        dual.combine=self.control=force6.mount(dual)
        self.alpha=read(S/'CONFIG.json')['alpha']['M']
        check(z.spec(MAIN)['time'][6]==.2713574469089508,'time grid')

    def sample(self,h,bag,pk,folder):
        z=self.z
        i=seed('backend_id',h)
        keys=tuple(self.sol.keys[c] for c in bag)
        path=folder/'inputs'/f'{i}.pt'
        z.basepath.atomic(path,dict(keys=keys,graph=pk['graph'],element=pk['element']))
        z.c.archive=folder
        z.c.sample.cache_clear()
        z.rows.clear()
        z.rows[i]=dict(id=i,complex=i,parent=-1,mono=0,panel='dev',stratum=z.strata(len(bag)),input_sha=sha(path))
        s=z.sample(i)
        check(s.keys==keys and s.l.total<=250000,'bag mismatch')
        force6.align(s,pk)
        self.basis=frame(NS(ref_pos=s.pk.xyz,node_entity=pk['graph']['node_entity'],mask=pk['graph']['mask']))
        return s

    def predict(self,tasks,k):
        # One pass per real-only graph, same state for edges and directions.
        z=self.z
        obs=[z.pose(z.sample(t.i),t.T,t.R,k) for t in tasks]
        local,forces,h=self.net.production(obs)
        out=[]
        for logits,ports in self.net.linker_head(local,h):
            check(bool(torch.isfinite(torch.cat([logits.flatten(),*ports])).all()),'nonfinite connection')
            out.append(((logits[:,1]-logits[:,0]).cpu().numpy(),[q.cpu().numpy() for q in ports]))
        return out

    def forces(self,b,t):
        # The conditioned graph contains extra boundary, dummy and virtual nodes.
        # Preserve native boundary distances, mechanics and synchronized edge axes.
        basis=self.basis
        graph=b.clone()
        for k in ('pos_0','pos_t'):
            x=getattr(b,k).double()
            local=(x-basis.origin.to(x)/SCALE)@basis.axes.to(x)
            setattr(graph,k,local.float())
        f,h=self.net(graph,t,return_both=True)
        idx=get_lig_idxs(b.node_entity,mask=b.mask)
        return -basis.world_vector(f.index_select(0,idx)),idx

    def terminal(self,s,h,bag,v):
        pk=self.src.pocket(h)
        g=pk['graph']
        check(torch.equal(self.z.validate(s,v['T'],v['R'])[0],v['core_A']),'terminal coordinates')
        self.z.check(s,v['output'])
        x=NS(id=s.i,h=h,bag=list(bag),edges=to_edges(s,v['output']),T=(v['T']*SCALE).numpy(),rot=v['R'].numpy(),
             t=torch.tensor(self.z.spec(MAIN)['time'][17]),g=g,rp=rad(pk['element'].tolist()))
        for i,a,j,b,u,w in x.edges:
            check(self.src.atoms[bag[i]][u]==a and self.src.atoms[bag[j]][w]==b,'endpoint index')
        return x

    def simulate(self,s,sd,name,folder,prior,main=None,rewind=False,a3=False):
        z=self.z
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(name+'.json')
        model=folder/(name+'.pt')
        if path.is_file():
            row=read(path)['row']
            pose=z.saved(model) if row['complete'] else None
            if pose:check(z.hash_t(pose['T'],pose['R'])==row['terminal'],'resume terminal')
            return row,pose
        start=8 if name==W else 6 if rewind else 0
        oldspec=z.basepath.spec
        oldinit=z.init_task
        def spec(a):
            sch=oldspec(a)
            if a==MAIN and start==6:return dict(sch,start=6,refresh=[k for k in sch['refresh'] if k>=6])
            return sch
        def init(*a):
            t=oldinit(*a)
            t.model='U1'
            if start==6:t.start=6
            if not a3:t.gain=0.
            return t
        def linked(a,i,seed0):
            check(a==MAIN and seed0==sd and i==s.i and main is not None,'suffix origin')
            return dict(row=main[0]),main[1]
        self.control.policy=lambda k:(self.alpha if a3 and name==W else 0.,.9)
        try:
            with (patch.object(z,'prior',lambda *args:tuple(t.clone() for t in prior)),
                  patch.object(z,'init_task',init),patch.object(z,'linked',linked),
                  patch.object(z.basepath,'spec',spec),patch.object(z,'predict',self.predict),
                  patch.object(self.net.denoiser,'_compute_forces',self.forces)):
                result,=z.simulate([(s.i,sd)],name,False)
        except FloatingPointError as ex:
            if not ex.args or not isinstance(ex.args[0],tuple) or ex.args[0][0]!='guard':raise
            stop=z.O/'STOP.json'
            if stop.is_file():stop.replace(folder/(name+'.motion_guard.json'))
            result=dict(row=dict(arm=name,complete=0,eligible=0,success=0,status='severe_motion_guard',guard=list(ex.args[0])),steps=[])
        row=result['row']
        v=None
        if row['complete']:
            check([a['k'] for a in result['steps']]==list(range(start,17)) and row['steps']==17-start,'step grid')
            check(row['init']==(z.hash_t(*prior) if name==MAIN else main[0]['terminal']),'pose reset')
            if name==W and a3:
                check(all(a['prot_alpha']==self.alpha and a['prot_c']==.90 and a['prot_dummy_force']==0
                          for a in result['steps']),'A3 force')
            else:
                check(all(a.get('prot_alpha',0)==0 and a.get('pairs_active',0)==0 for a in result['steps']),'manual force')
            z.loc(name,s.i,sd).with_suffix('.pt').replace(model)
            v=z.saved(model)
            check(row['terminal']==z.hash_t(v['T'],v['R']) and v['protocol']==z.version,'trajectory hash')
        z.dump(path,result)
        return row,v


    def propose(self,h,sd):
        # Pure protein coordinates and chemistry, no arm-B bags or native cores.
        g=self.src.pocket(h)['graph']
        _,_,hidden=self.net.production([protein(g)])
        rank=self.src.arr['rank']
        attempts=[]
        for attempt in range(8):
            stream=seed(h,sd,'proposal',attempt)
            draws=np.random.default_rng(stream).random(11,dtype=np.float32)
            ids=[]
            for pos in range(11):
                raw=self.net.bag_head(hidden,[ids])[0,-1]
                check(bool(torch.isfinite(raw).all()),'nonfinite proposal')
                support=np.ones(M+1,dtype=bool)
                support[M]=pos>=2
                if ids:support[:M]=rank>=rank[ids[-1]]
                if pos==10:support[:M]=False
                prob=(raw/.85).masked_fill(~torch.as_tensor(support,device=raw.device),-torch.inf).softmax(-1).cpu().numpy()
                order=np.argsort(-prob,kind='stable')
                cdf=np.cumsum(prob[order],dtype=np.float32)
                mass=cdf[int((cdf<.9).sum())]
                u=min(draws[pos]*mass,np.nextafter(mass,np.float32(0)))
                choice=int(order[int((cdf<=u).sum())])
                if choice==M:break
                ids.append(choice)
            check(2<=len(ids)<=10 and np.all(np.diff(rank[ids])>=0),'invalid proposal')
            proof=self.sol.check(ids,25000)
            attempts.append(dict(attempt=attempt,stream=stream,bag=ids,**proof))
            if proof['status']=='feasible':
                return dict(bag=ids,attempts=attempts)
        return dict(bag=None,attempts=attempts)

    def decorate(self,s,q,pose,pk,folder):
        # Geometry and logits are shared by D0 and D2. Placement is deterministic.
        out=dict(success=0,valid_bare=0,valid_final=0,bare_success=int(q['success']),added=0,strict=0,
                 connected=q.get('connected',0),physical=q.get('physical',0),status='fail_assembly',
                 failure=[k for k in ('short','long','bad_direction','n_targets_bad','hard_overlaps',
                                      'nonbond_clashes','pocket_clashes','escaped','excess') if q.get(k)])
        def failed(reason):
            return {d:dict(output=dict(out,failure=out['failure']+[reason]),geometry={},files={}) for d in ['D0','D2']}
        if pose is None:return failed(q['status'])
        if not q['connected']:return failed('disconnected')
        if not q['valid']:return failed('invalid_bare')
        xy=pose['core_A'].numpy()
        sel=pose['output']
        check(sel==self.z.assess.signature(json.loads(q['output'])),'selected graph')
        mol=self.z.assess.compose(s,sel,pose['core_A']).GetMol()
        if Chem.SanitizeMol(mol,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE:
            return failed('bare_sanitize')
        bare,_=stereo(mol,xy)
        bare_file=store_mol(bare,pk,folder/'bare.rdmol')
        links=[s.atoms[e].tolist() for e in sel]
        occ={a for pair in links for a in pair}
        prot=s.pk.xyz.numpy()
        out.update(valid_bare=1,bare_contacts=geom(mol,xy,prot,len(xy),links),links=links)
        for atom in mol.GetAtoms():atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        try:
            p,sample,obs=observe(mol,xy,s.f.tolist(),occ,pk)
        except ValueError as ex:
            if str(ex) not in ('Degenerate attachment direction','coincident neighbor'):raise
            out['status']='fail_decoration'
            return failed(str(ex))
        lo,_,features=self.net.production([obs])
        probs=self.net.deco_head(features,lo).softmax(-1).cpu().numpy()
        check(np.isfinite(probs).all(),'nonfinite decoration')
        rows={}
        for d in ('D0','D2'):
            deco,actions,md,xd=place_decor(p,sample,prot,probs,True,None if d=='D0' else s.rp.numpy())
            ct=geom(md,xd,prot,len(xy),links)
            check(ct['new_protein']==ct['new_intra']==ct['added_angles_lt85']==0,'placement')
            outd=dict(out,deco=deco,added=deco['attached'],final_contacts=ct,failure=out['failure'].copy())
            row=rows[d]=dict(output=outd,geometry=dict(bare=contact(s,pose)),files=dict(bare=bare_file))
            if not deco['valid']:
                outd.update(status='fail_decoration')
                outd['failure'].append('invalid_decoration')
                continue
            full,_=stereo(md,xd)
            valid=int(Chem.MolFromSmiles(Chem.MolToSmiles(full)) is not None and len(Chem.GetMolFrags(full))==1)
            if not valid:outd['failure'].append('invalid_final')
            if ct['protein']:outd['failure'].append('absolute_protein_clash')
            if ct['intra']:outd['failure'].append('absolute_intra_clash')
            ok=int(valid and q['success'] and not (ct['protein'] or ct['intra']))
            outd.update(valid_final=valid,success=ok,strict=int(ok and outd['added']>0),
                        status='success' if ok else ('fail_assembly' if not q['success'] else 'fail_final'))
            if valid:
                row['geometry']['full']=force6.soft(torch.from_numpy(xd),s.pk.xyz,force6.radii(force6.elements(full)),s.rp)
                row['files']['full']=store_mol(full,pk,folder/(d+'.rdmol'))
            record(folder/(d+'_actions.json'),actions)
        return rows

    def generate(self,h,sd,bag,folder,a3,rewound=None):
        pk=self.src.pocket(h)
        # One common zero-force main trajectory is shared between NN and A3.
        s=self.sample(h,bag,pk,folder)
        prior=self.z.start(s.i,sd) if rewound is None else rewound
        raw,v=self.simulate(s,sd,MAIN,folder,prior,rewind=rewound is not None)
        need=bool(raw.get('eligible') and (rewound is not None or (a3 and force6.trigger(raw,contact(s,v)['E90']))))
        ref=u=None
        if need:
            ref,u=self.simulate(s,sd,W,folder,prior,(raw,v),a3=a3)
        if a3:
            use,why=force6.choose_prot(raw,ref,contact(s,v).get('E90'),contact(s,u).get('E90'))
        elif rewound is not None and ref and ref['complete']:
            # No hand forces. Apply the same pass protection for the 9 extra native steps.
            use,why=force6.choose_prot(raw,ref,contact(s,v)['E90'],contact(s,u)['E90'])
        else:use,why=False,'unforced'
        q,pose=(ref,u) if use else (raw,v)
        check(not raw['success'] or q['success'],'raw pass regression')
        rows=self.decorate(s,q,pose,pk,folder/('suffix' if use else 'main'))
        for row in rows.values():
            row.update(bag=bag,selected=q['arm'],selection=why,main_steps=raw.get('steps',0),
                       suffix_steps=(ref or {}).get('steps',0),terminal=q.get('terminal'),initial=raw.get('init'))
            if rewound is not None and (not need or not ref['complete']):
                row['output'].update(success=0,strict=0)
                row['output']['failure'].append('missing_complete_9_step_suffix')
        return rows,(self.terminal(s,h,bag,pose) if pose else None),pose

    def risk(self,x):
        ob,v=self.src.editor_features(x)
        _,_,features=self.net.production([ob])
        critic,logits=self.net.editor_head(features,[v])
        check(bool(torch.isfinite(critic).all() and torch.isfinite(logits).all()),'nonfinite editor')
        prob=logits.masked_fill(self.net.editor_head.degree[None,:]<1,-torch.inf).softmax(-1)
        return (1-critic.softmax(-1)[:,0]).cpu().numpy(),prob.cpu().numpy()

    def branch(self,h,sd,bag,folder,a3):
        old,x,v=self.generate(h,sd,bag,folder/'common',a3)
        res=dict(threshold=self.threshold,base=old,decision='no_terminal',candidate=None,edit=None)
        def finish():
            picked={}
            for d in old:
                accept,reason=(rollback(old[d],res['edit'][d],res['before'],res['after'])
                               if res['edit'] is not None else (False,res['decision']))
                selected=res['edit'][d] if accept else old[d]
                check(not old[d]['output']['success'] or selected['output']['success'],'edit regression')
                if accept:
                    check(selected['main_steps']==11 and selected['suffix_steps']==9 and
                          selected['output']['success'] and 'full' in selected['files'],'rewind grid')
                picked[d]=dict(selected,edited=accept,reason=reason,before_pass=old[d]['output']['success'],
                               tried=res['edit'] is not None)
            return dict(audit=res,results=picked)
        if x is None:return finish()
        risk,p=self.risk(x)
        i=int(risk.argmax())
        before=float(risk[i])
        cur=bag[i]
        res.update(index=i,before=before,current=cur,decision='risk_below_threshold')
        if before<self.threshold:return finish()
        for j in np.argsort(-p[i],kind='stable'):
            if p[i,j]<=p[i,cur]:break
            ids=list(bag)
            ids[i]=int(j)
            proof=self.sol.check(ids,25000)
            if proof['status']!='feasible':continue
            y=self.src.substitute(x,i,int(j))
            T=v['T'].clone()
            rot=v['R'].clone()
            T[i]=torch.from_numpy(y.T[i])/SCALE
            rot[i]=torch.from_numpy(y.rot[i])
            same=torch.arange(len(bag))!=i
            check(torch.equal(T[same],v['T'][same]) and torch.equal(rot[same],v['R'][same]),'other poses changed')
            check(abs(torch.linalg.det(rot[i])-1)<1.e-3 and torch.isfinite(T).all(),'edit alignment')
            tag='A3' if a3 else 'NN'
            post,x2,_=self.generate(h,sd,y.bag,folder/('edit_'+tag),a3,(T,rot))
            after=float(self.risk(x2)[0].max()) if x2 is not None else None
            res.update(candidate=int(j),margin=float(p[i,j]-p[i,cur]),cos=y.cos,
                       decision='attempted',edit=post,after=after,witness=proof['witness'])
            return finish()
        res['decision']='no_better_feasible_core'
        return finish()

