"""Use frozen v7-1b features, neural heads and placement on unique terminal structures."""
from replay71 import *
from sigmadesign6.network import Dataset
from sigmadesign6.chemistry import sites
from force6 import soft
from backend4 import fragment
def check_same(m,n):
    def adj(obj):
        return sorted((min(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),max(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),str(b.GetBondType())) for b in obj.GetBonds())
    return elements(m)==elements(n) and adj(m)==adj(n) and matches(m,n)
def init_one(key,j,row,src2,pk,clean):
    edit=key[0]=='e'
    root=EDIT if edit else ARCH
    y=row['output'];frag=y['frag'];n=len(frag)
    bare=sealed(row['files']['bare'],root)
    ref=sealed(row['files']['full'],root)
    g=pk['graph'];prot=g['pos'].numpy();rz=pk['element'];fr=pk['frame']
    local=(bare.GetConformer().GetPositions()-fr['origin'].double().numpy())@np.linalg.inv(fr['axes'].double().numpy().T)
    skip=y['deco'].get('reason')=='no_ring_sites'
    memo=None
    m=Chem.Mol(bare)
    Chem.RemoveStereochemistry(m)
    if edit:
        xyz=load(root/'edit'/str(j)/(row['selected']+'.pt'))['core_A'].numpy()
    elif not skip:
        memo=load(root/BASE/str(j)/'placement.pt')
        xyz=memo['sample']['xyz'][memo['p']['keep']]
        m=Chem.Mol(memo['p']['mol'])
        require(np.array_equal(prot,memo['pocket']) and torch.equal(rz,memo['prot_z']),'protein placement')
    else:
        xyz=local.astype(np.float32)
    err=float(np.linalg.norm(local-xyz,axis=1).max())
    require(err<1.e-5 and xyz.dtype==np.float32 and n==len(xyz) and np.isfinite(xyz).all(),'local pose '+key)
    require(check_same(to_world(stereo(m,xyz)[0],fr),bare),'world parity '+key)
    require(soft(torch.from_numpy(xyz),g['pos'],radii(elements(m)),radii(rz))==row['geometry']['bare'],'bare geometry '+key)
    occ={i for edge in y['links'] for i in edge}
    require(occ=={i for b in m.GetBonds() for l,r in [(b.GetBeginAtomIdx(),b.GetEndAtomIdx())] if frag[l]!=frag[r] for i in (l,r)},'ports')
    for a in m.GetAtoms():a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    require(skip==(not bool(sites(m,occ))),'ring eligibility')
    ob=p=s=r=None
    if not skip:
        require(occ==set(y['deco']['occupied']),'archive mask')
        p,s,ob=clean(m,xyz,frag,occ,SimpleNamespace(graph=g,xyz=g['pos']))
        require(not p['x'][:,9].any() and not ob.graph.x[len(prot):,9].any() and not (p['active']&p['port_occupied']).any(),'ChiralTag / occupied')
        require(np.array_equal(p['port_occupied'],np.isin(p['atom'],list(occ))),'mask agreement')
        if memo is not None:
            require(all(np.array_equal(p[k],memo['p'][k]) for k in ['atom','active','port_occupied']) and np.array_equal(s['tips'],memo['sample']['tips']),'placement parity')
        hosts=[m.GetAtomWithIdx(int(i)) for i in p['atom']]
        r=dict(atom=p['atom'],active=p['active'],types=[(a.GetAtomicNum(),int(a.GetHybridization())) for a in hosts],neighbors=[sorted(b.GetIdx() for b in a.GetNeighbors()) for a in hosts])
    else:
        from sigmadock.chem.processing import mol_to_chemical_graph
        x=mol_to_chemical_graph(m)['atom_features'].clone()
        x[:,9]=0
        require(not x[:,9].any() and not y['deco']['actions'] and check_same(bare,ref),'no sites')
    return SimpleNamespace(key=key,j=j,row=row,n=n,y=y,bare=bare,ref=ref,ref2=src2,pk=pk,prot=prot,rz=rz,xyz=xyz,
            occ=occ,p=p,s=s,ob=ob,r=r,err=err,m=m,skip=skip,memo=memo)
def forward(x,models,move=None):
    enc,base,net=models
    ob=x.ob
    if move is not None:
        ds=SimpleNamespace(samples={0:x.s},parents={0:x.p},pocket=lambda i:dict(graph=x.pk['graph']))
        ob=Dataset.obs(ds,0,move=move)
        ob.graph.x[len(x.prot):,9]=0
    ca=x.pk['graph']['node_entity']==5
    require(len(ob.pocket_pos)==len(x.prot) and torch.equal(ob.graph.node_entity[:len(ca)]==5,ca) and
            torch.equal(ob.graph.x[:len(ca),0],x.rz.float()) and (x.rz[ca]==6).all(),'all C-alpha in probe')
    probe,mind=probes(ob,x.r)
    require(probe.shape==(len(x.r['atom']),18) and torch.isfinite(probe).all() and np.isfinite(mind).all(),'probe')
    feat=arm.encode(enc,[ob])
    require(not feat[0]['chem'][:,9].any(),'encoded chiral')
    a=base(feat)
    feat[0]['probe']=probe
    b=net(feat)
    require(all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in [a,b]),'logits')
    return probe,b.cpu(),a.softmax(-1).cpu().numpy(),b.softmax(-1).cpu().numpy()
def fingerprint(models):
    enc,base,net=models
    return dict(**audit(enc,base),DecoV2=gpu4.finger(net))
def apply_one(x,pred,head,gate,use):
    if x.skip:
        md=x.m;xyz=x.xyz;acts=[];status=x.y['deco']
    else:
        status,acts,md,xyz=use(dict(p=x.p,sample=x.s,probs=pred,prot_z=x.rz,pocket=x.prot),gate)
    actions=[[a[k] for k in ('anchor','slot','top','chosen')] for a in acts]
    require(np.array_equal(xyz[:x.n],x.xyz) and not x.occ.intersection(a[0] for a in actions),'core unchanged')
    c=geom(md,xyz,x.prot,x.n,x.y['links'])
    after=contacts(xyz[x.n:],x.prot,elements(md)[x.n:],x.rz)
    require(not (after['hard'] or c['new_protein'] or c['new_intra'] or c['added_angles_lt85']),'added geometry')
    g=soft(torch.from_numpy(xyz),x.pk['graph']['pos'],radii(elements(md)),radii(x.rz))
    require(gate!='D2' or (after['pairs']==0 and g['pairs75']==x.row['geometry']['bare']['pairs75']),'D2 gate')
    valid=False;full=None
    if status['valid']:
        world=to_world(stereo(md,xyz)[0],x.pk['frame'])
        valid=Chem.MolFromSmiles(Chem.MolToSmiles(world)) is not None and len(Chem.GetMolFrags(world))==1
        if valid:full=dump(world,BIG/'out'/x.key/(head+'_'+gate+'.rdmol'))
    ok=int(valid and x.y['bare_success'] and not (c['protein'] or c['intra']))
    parity=None
    if head=='ArmA' and (gate=='D0' or x.ref2):
        ref=x.ref if gate=='D0' else sealed(x.ref2['files']['full'],ARCH)
        old=x.row if gate=='D0' else x.ref2
        require(ok==old['output']['success'] and actions==old['output']['deco']['actions'] and check_same(world,ref) and g==old['geometry']['full'],'ArmA replay '+x.key+gate)
        parity=old['files']['full']['sha256']
    return dict(success=ok,strict=int(ok and status['attached']>0),added=int(status['attached']),fallbacks=int(status['fallbacks']),
                post=after,geometry=g,actions=actions,full=full,parity=parity)


def outputs(x,models,tests,use,active):
    folder=BIG/'out'/x.key
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'prediction.pt'
    if x.skip:a=b=None
    else:
        if not path.exists():
            p,logit,a,b=forward(x,models)
            save(path,(p,logit,a,b))
        else:p,logit,a,b=load(path)
        if x.key in tests['rigid_keys']:
            report=folder/'rigid.json'
            if not report.exists():
                rng=np.random.default_rng(7101+x.j)
                diffs=[]
                for _ in range(3):
                    u,v,*_=forward(x,models,(Rotation.random(random_state=rng).as_matrix(),rng.normal(size=3)*10))
                    diff=[float((p-u).abs().max()),float((logit-v).abs().max())]
                    require(np.isfinite(diff).all() and max(diff)<1.e-4,'SE(3) '+str(diff))
                    diffs.append(diff)
                write(report,diffs)
            tests['rigid'][x.key]=read(report)
        if x.memo is not None:
            require(np.array_equal(a.argmax(1),x.memo['probs'].argmax(1)),'ArmA argmax '+x.key)
            a=x.memo['probs']
    shared=x.key==ident('Active',x.j,active)
    records={}
    for armname in (ARMS if shared else DESIGN['A3']):
        head,gate=armname.split('_')
        path=folder/(armname+'.json')
        if not path.exists():
            write(path,apply_one(x,a if head=='ArmA' else b,head,gate,use))
        r=read(path)
        if r['full']:require(sha(BIG/r['full']['path'])==r['full']['sha256'],'resume output')
        records[armname]=r
    return records
@torch.no_grad()
def panel(cfg,pins,old,active,cores):
    require(Path(sys.modules['replay71'].__file__)==D2/'code/replay71.py' and not torch.cuda.is_initialized(),'entry point')
    bank=torch.load(EXT/'proteins.pt',map_location='cpu',weights_only=True)
    clean,_=prep_deco()
    use=place_factory()
    require(len(bank)==100 and set(bank)=={x['pocket'] for x in active},'pocket digests')
    ca=sum(int((pk['graph']['node_entity']==5).sum()) for pk in bank.values())
    tests=dict(assets=pins,passed=False,pockets=100,sources={'SQLite':76,'PDB':24},C_alpha=ca,
        A3_pass=835,A3_failed=165,Active_pass=871,Active_failed=129,shared=704,adopted=167,
        rigid_keys=[],rigid={},coordinate_tolerance_A=1.e-5,rigid_tolerance=1.e-4,rigid_fields=['probe18','logits'])
    prepared={}
    for key,(row,b,j) in cores.items():
        prepared[key]=init_one(key,j,row,b,bank[row['pocket']],clean)
    for prefix in 'ae':
        ids=set()
        for k,x in prepared.items():
            if k[0]==prefix and not x.skip and x.j//10 not in ids and x.p['active'].any():
                tests['rigid_keys'].append(k);ids.add(x.j//10)
                if len(ids)==3:break
    require(len(tests['rigid_keys'])==6 and ca>0,'test selection')
    tests.update(coordinate_checked=len(prepared),world_bit_exact=True,
        no_ring_sites=[k for k,x in prepared.items() if x.skip],
        local_max_error_A=max(x.err for x in prepared.values()),occupied_mask_overlap=0,chiral_column_10_nonzero=0)
    write('UNIT_TESTS.json',tests)
    state('0','1002 个裸核坐标、连接端口与手性列核验通过，开始 CUDA 初始化')
    dev=gpu()
    enc,base=frozen(dev)
    ck=load(NET);net=DecoV2()
    require(ck['step']==read(D2/'FROZEN_AFTER.json')['best']==6000 and ck['split']==sha(D2/'SPLIT_AUDIT.json'),'checkpoint origin')
    net.load_state_dict(ck['decoder']);net.to(dev).eval().requires_grad_(False)
    models=enc,base,net
    before=fingerprint(models)
    timer=time.monotonic()
    rows={}
    keys=tests['rigid_keys']+[k for k in prepared if k not in tests['rigid_keys']]
    for n,k in enumerate(keys,1):
        x=prepared[k]
        rows[k]=outputs(x,models,tests,use,active)
        if n==6:
            require(len(tests['rigid'])==6,'rigid coverage')
            write('UNIT_TESTS.json',tests)
            state('1','6 个裸核各 3 次 SE(3) 检查通过，单次双头推理，逐个写入结构决策')
        if n%200==0:print(now(),n,'/ 1002',round(time.monotonic()-timer,2),flush=True)
    elapsed=time.monotonic()-timer
    aft=fingerprint(models)
    require(before==aft and pins==assets(),'parameter or asset drift')
    write('FROZEN_AFTER.json',dict(before=before,after=aft,assets=pins,training_steps=0,gradients=False,device=read('DEVICE.json')))
    index={p:[ident(p,j,active) if ident(p,j,active) in rows else None for j in range(1000)] for p in DESIGN}
    parity={p:sum(bool(rows[k]['ArmA_D0']['parity']) for k in idx if k) for p,idx in index.items()}
    require(parity=={'A3':835,'Active':871} and sum(bool(v['ArmA_D0']['parity']) for v in rows.values())==1002,'atom parity')
    tests.update(passed=True,parity=parity,ArmA_D0_fraction=1.,A3_ArmA_D2_verified=835,all_finite=True,all_C_alpha_included=True,
        unique_network_inputs=sum(not x.skip for x in prepared.values()),rigid_extra=18,elapsed_forward_and_placement_s=elapsed)
    write('UNIT_TESTS.json',tests)
    names=['UNIT_TESTS.json','CONFIG.json','FROZEN_AFTER.json','DEVICE.json']+['code/'+n for n in ['env.sh','guard71.py','gpu.sh','infer.py','replay_seal.py']]
    lock=dict(time=now(),primary=PRIMARY,n=1002,design=DESIGN,training=0,diffusion=0,proposals=0,pins={name:sha(R/name) for name in names},index=index,records=rows)
    write('DECISION_LOCK.json',json.dumps(lock,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')

