"""Native branch including EditorHead. Upgrade only the W, decoration and rollback policies."""
from networks import *
from geometry import rollback as native_rollback

def rollback_safe(old,edit,before,after):
    ok,reason=native_rollback(old,edit,before,after)
    if ok and old['output']['success'] and edit['output']['success']:
        if edit['risk']['clash_pairs']>old['risk']['clash_pairs']:
            return False,'extra_clash_pairs'
    return ok,reason

def route(raw,metrics,rewind,prod,protein_E90):
    if not raw['eligible']:return 'ineligible'
    if not prod:
        return 'native' if rewind or sm.force6.trigger(raw,protein_E90) else 'none'
    if not raw['success']:return 'native'
    if rewind or metrics['E_total']>0:return 'split'
    return 'none'

def verify_trace(e,r,s,d,name,prior,start,split):
    doc=read(d/(name+'.json'))
    q=doc['row']
    sd=r['seed']
    z=e.z
    check(q['complete'] and q['arm']==name and q['seed']==sd and q['id']==s.i and q['init']==prior,'origin')
    check(doc['protocol']==z.version and [x['k'] for x in doc['steps']]==list(range(start,17)),'trajectory')
    trace=doc['decisions']
    check(sorted(map(int,trace))==list(range(start,17,2))+[17],'refresh')
    prev=prior
    for x in doc['steps']:
        k=x['k']
        check(x['pre']==prev and x['refresh']==(k%2==0),'step chain')
        check(x['reverse']==z.rng(s.i,sd,k,'reverse') and x['native_frame']==z.rng(s.i,sd,k,'native_frame'),'step RNG')
        check(x['dT_bound_A']<=.2 and x['dR_bound_rad']<=.12 and bool(x.get('extra_weight'))==split,'bounds')
        if name==sm.W:check(x['prot_alpha']==e.alpha and x['prot_c']==.90 and x['prot_dummy_force']==0,'A3')
        else:check(not x.get('prot_alpha') and not x['pairs_active'],'MAIN forces')
        prev=x['post']
    check(prev==q['terminal'],'terminal')
    return dict(hash=sha(d/(name+'.json')),steps=q['steps'],terminal=prev,initial=prior,
                **{key:max(x.get(key,0) for x in doc['steps']) for key in
                   ('peak_over_cap','dT_bound_A','dR_bound_rad','residual')})

class Engine(sm.Sampler):
    def select(self,net,arm,r,shared=None):
        self.net=net
        self.z.c.d=net.denoiser
        self.prod=arm>=2
        self.arm=arm
        self.r=r
        self.shared=shared
        self.paths=[]
        self.z.activate(sm.MAIN)
        fp32()

    def generate(self,h,sd,bag,folder,a3,rewound=None):
        import dual
        fp32()
        check(a3 and self.threshold==.79 and (h,sd)==(self.r['pocket'],self.r['seed']),'A3 slot')
        rewind=rewound is not None
        pk=self.src.pocket(h)
        s=self.sample(h,bag,pk,folder)
        mech.radii(s)
        z=self.z
        z.activate(sm.MAIN)
        prior=rewound if rewind else z.start(s.i,sd)
        initial=z.hash_t(*prior)
        reuse=self.shared is not None and not rewind
        root=self.shared if reuse else folder
        if reuse:
            check((root/(sm.MAIN+'.json')).is_file(),'shared MAIN required')
        else:check(not (root/(sm.MAIN+'.json')).exists(),'fresh main')
        raw,v=self.simulate(s,sd,sm.MAIN,root,prior,rewind=rewind)
        journal=verify_trace(self,self.r,s,root,sm.MAIN,initial,6 if rewind else 0,False)
        check(v and torch.equal(z.validate(s,v['T'],v['R'])[0],v['core_A']) and
              z.hash_t(v['T'],v['R'])==raw['terminal'],'MAIN integrity')
        risk=mech.risk(self,s,v)
        E=sm.contact(s,v)['E90']
        kind=route(raw,risk,rewind,self.prod,E)
        ref=u=risk2=suffix=None
        if kind in ('native','split'):
            control=mech.mount(self) if kind=='split' else self.control
            check(not (folder/(sm.W+'.json')).exists(),'single W')
            with patch.object(self,'control',control),patch.object(dual,'combine',control):
                ref,u=self.simulate(s,sd,sm.W,folder,prior,(raw,v),a3=True)
            suffix=verify_trace(self,self.r,s,folder,sm.W,raw['terminal'],8,kind=='split')
            risk2=mech.risk(self,s,u)
        if self.prod:use,why=mech.choose_prot_intra(raw,ref,risk,risk2)
        else:use,why=sm.force6.choose_prot(raw,ref,E,sm.contact(s,u).get('E90'))
        q,pose,chosen=(ref,u,risk2) if use else (raw,v,risk)
        check(not raw['success'] or q['success'],'raw success protection')
        if rewind and raw['eligible']:check(suffix and suffix['steps']==9,'rewind W')
        d=folder/('suffix' if use else 'main')
        if self.prod:
            (row,),_=mech.decorate(self,s,q,pose,pk,d,False)
        else:row=empty_sites.decorate(self,s,q,pose,pk,d)['D2']
        row.update(bag=bag,selected=q['arm'],selection=why,main_steps=raw['steps'],
                   suffix_steps=9 if suffix else 0,terminal=q['terminal'],initial=raw['init'],risk=chosen)
        if rewind and not suffix:
            # A disconnected pose cannot seed the edge-locked native W. Never accept it.
            row['output'].update(success=0,strict=0)
            row['output']['failure'].append('missing_complete_9_step_suffix')
        self.paths.append(dict(rewind=rewind,reused_main=reuse,main=journal,w=suffix,kind=kind,raw_success=raw['success'],
            eligible=raw['eligible'],raw_risk=risk,w_risk=risk2,w_success=ref['success'] if ref else None,
            selected=q['arm'],why=why,bare_success=q['success'],selected_risk=chosen,success=row['output']['success']))
        return {'D2':row},self.terminal(s,h,bag,pose),pose

    def branch_c(self,bag,d):
        with patch.object(sm,'rollback',rollback_safe if self.prod else native_rollback):
            res=self.branch(self.r['pocket'],self.r['seed'],bag,d,True)
        chosen=res['results']['D2']
        check(len(self.paths)==1+int(chosen['tried']),'branch count')
        check(not chosen['before_pass'] or chosen['output']['success'],'rollback')
        if self.prod and chosen['edited'] and chosen['before_pass']:
            check(chosen['risk']['clash_pairs']<=self.paths[0]['selected_risk']['clash_pairs'],'rollback safety')
        return chosen,res['audit']
