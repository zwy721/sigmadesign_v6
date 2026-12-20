"""Replay fixed terminal structures only. No score tables loaded."""
from learn71 import *
from types import SimpleNamespace
from rdkit import Chem
from backend4 import fragment,OLD,geom,stereo,to_world
from sigmadesign6.chemistry import SPEC
from force6 import soft,radii,elements
import ast
WORK=S/'tmp/work'
A3='A3_Ref_B90_M'
OLD_EDIT=CACHE/Z.name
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
def place_factory():
    # Compile the frozen placement function with just one extra rejection test.
    _,orig=prep_deco()
    text=(OLD/'placement.py').read_text()
    fn,=[t for t in ast.parse(text).body if isinstance(t,ast.FunctionDef) and t.name=='place_decor']
    src=ast.get_source_segment(text,fn).replace('.astype(float)','.astype(np.float32)')
    needle="            log['trials'].append("
    assert src.count(needle)==1
    add="""            if extra_reject(t,dest,pocket,z):fail.append('new_protein_gate')
"""
    env={**orig.__globals__}
    exec(compile(src.replace(needle,add+needle),'v6-6a/placement','exec'),env)
    def use(x,arm):
        zprot=x['prot_z']
        rp=radii(zprot).numpy()
        def reject(t,dest,pocket,z):
            if arm=='D0':return False
            if arm=='D1':return z['protein_min']<2.20
            assert arm=='D2'
            cut=np.float32(.75)*(rp+np.float32(BONDI[SPEC[t][0]]))
            return bool((np.linalg.norm(pocket-dest,axis=1)<cut).any())
        env['extra_reject']=reject
        return env['place_decor'](x['p'],x['sample'],x['pocket'],x['probs'],True)
    return use
def sealed(ref,root):
    path=root/ref['path']
    require(sha(path)==ref['sha256'],'sealed terminal digest')
    return Chem.Mol(path.read_bytes())
def matches(m,n):
    return Chem.MolToSmiles(m)==Chem.MolToSmiles(n) and np.array_equal(m.GetConformer().GetPositions(),n.GetConformer().GetPositions())
def dump(m,path):
    path.write_bytes(m.ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble)))
    require(matches(m,Chem.Mol(path.read_bytes())),'binary roundtrip')
    return dict(path=str(path.relative_to(BIG)),sha256=sha(path))
def contacts(x,prot,z,rz):
    if not len(x):return dict(pairs=0,atoms=0,hard=0,energy=0.)
    d=np.linalg.norm(x[:,None]-prot[None],axis=2)
    gap=.75*(radii(z).numpy()[:,None]+radii(rz).numpy())-d
    require(np.isfinite(gap).all(),'nonfinite contacts')
    return dict(pairs=int((gap>0).sum()),atoms=int((gap>0).any(1).sum()),hard=int((d<1.50).sum()),energy=float(np.square(gap.clip(min=0)).sum()))
@torch.no_grad()
def replay(row,edit,pk,model,folder,clean,use,ref2):
    target=folder/'rows.json'
    if target.exists():return read(target)
    folder.mkdir(exist_ok=True,parents=True)
    enc,base,net=model
    y=row['output'];slot=row['slot'];root=OLD_EDIT if edit else WORK
    bare=sealed(row['files']['bare'],root)
    ref=sealed(row['files']['full'],root)
    frag=y['frag'];n=len(frag)
    if edit:
        xyz=load(root/'edit'/str(slot)/(row['selected']+'.pt'))['core_A'].numpy()
        m=Chem.Mol(bare)
        Chem.RemoveStereochemistry(m)
    else:
        memo=load(WORK/A3/str(slot)/'placement.pt')
        xyz=memo['sample']['xyz'][memo['p']['keep']]
        m=Chem.Mol(memo['p']['mol'])
        require(torch.equal(pk['element'],memo['prot_z']) and np.array_equal(pk['graph']['pos'].numpy(),memo['pocket']),'pocket mismatch')
    require(xyz.dtype==np.float32 and len(xyz)==n and matches(to_world(stereo(m,xyz)[0],pk['frame']),bare),'terminal mismatch')
    occ=set(y['deco']['occupied'])
    require(occ=={j for b in y['links'] for j in b},'linked ports')
    for a in m.GetAtoms():a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    g=pk['graph']
    p,s,o=clean(m,xyz,frag,occ,SimpleNamespace(graph=g,xyz=g['pos']))
    require(not p['x'][:,9].any() and not (p['active']&p['port_occupied']).any(),'chirality/ports')
    h=arm.encode(enc,[o])
    require(not h[0]['chem'][:,9].any(),'chiral input')
    probs=base(h).softmax(-1).cpu().numpy()
    if not edit:
        require(np.array_equal(p['atom'],memo['p']['atom']) and np.array_equal(s['tips'],memo['sample']['tips']),'cached placement')
        require(np.array_equal(probs.argmax(1),memo['probs'].argmax(1)),'baseline argmax mismatch')
        probs=memo['probs']
    hosts=[m.GetAtomWithIdx(int(i)) for i in p['atom']]
    r=dict(atom=p['atom'],active=p['active'],types=[(a.GetAtomicNum(),int(a.GetHybridization())) for a in hosts],neighbors=[sorted(b.GetIdx() for b in a.GetNeighbors()) for a in hosts])
    h[0]['probe'],_=probes(o,r)
    pred=net(h).softmax(-1).cpu().numpy()
    prot=g['pos'].numpy();rz=pk['element']
    anchor=dump(bare,folder/'bare.rdmol')
    out={}
    for head,prob in [('ArmA',probs),('DecoV2',pred)]:
        inp=dict(p=p,sample=s,probs=prob,prot_z=rz,pocket=prot)
        raw,actions,rawmol,rawxyz=prep_plain(p,s,prot,prob,False)
        before=contacts(rawxyz[n:],prot,elements(rawmol)[n:],rz)
        for gate in (['D0','D2'] if not edit else ['D0'] if head=='ArmA' else ['D2']):
            name=head+'_'+gate
            status,acts,md,x=use(inp,gate)
            require(np.array_equal(x[:n],xyz) and not occ.intersection(a['anchor'] for a in acts),'core or port changed')
            c=geom(md,x,prot,n,y['links'])
            after=contacts(x[n:],prot,elements(md)[n:],rz)
            require(not (after['hard'] or c['new_protein'] or c['new_intra'] or c['added_angles_lt85']),'new hard collision')
            require(gate!='D2' or after['pairs']==0,'D2 soft collision')
            ok=int(status['valid'] and y['bare_success'] and not (c['protein'] or c['intra']))
            actions=[[a[k] for k in ('anchor','slot','top','chosen')] for a in acts]
            rec=dict(eligible=1,success=ok,strict=int(ok and status['attached']>0),added=status['attached'],fallbacks=status['fallbacks'],raw_n=raw['attached'],raw=before,post=after,actions=actions,bare=anchor,full=None)
            if status['valid']:
                world=to_world(stereo(md,x)[0],pk['frame'])
                rec['full']=dump(world,folder/(name+'.rdmol'))
            if head=='ArmA':
                old=row if gate=='D0' else ref2
                original=ref if gate=='D0' else sealed(old['files']['full'],WORK)
                require(ok==old['output']['success'] and actions==old['output']['deco']['actions'] and matches(world,original),'baseline replay regression')
                rec['verified_against']=old['files']['full']['sha256']
            out[name]=rec
    write(target,out)
    return out
def main():
    global prep_plain
    if (R/'DONE_2_gpu.json').exists():return
    require((R/'DONE_1.json').exists(),'missing stage 1')
    state('2','核验两套已归档终态，零额外扩散')
    check_inputs()
    require(sha(S/'TASKS.jsonl')==manifest(S)['TASKS.jsonl'],'A3 manifest')
    src=[json.loads(s) for s in (S/'TASKS.jsonl').read_text().splitlines()]
    source={(x['slot'],x['arm']):x for x in src}
    zrows=[json.loads(s) for s in (Z/'TASKS.jsonl').read_text().splitlines()]
    with gzip.open(A/'test_dev.csv.gz','rt') as f:roster={r['pocket'] for r in csv.DictReader(f)}
    require(Counter(x['pocket'] for x in zrows)==Counter({h:3 for h in roster}) and len(set(x['slot'] for x in zrows))==90,'development roster mismatch')
    with exclusive():
        dev=gpu()
        enc,base=frozen(dev)
        net=DecoV2()
        ck=load(R/'best_deco_v2.pt')
        require(ck['step']==read('FROZEN_AFTER.json')['best'] and ck['split']==sha(R/'SPLIT_AUDIT.json'),'validation seal')
        net.load_state_dict(ck['decoder']);net.to(dev).eval().requires_grad_(False)
        store=arm.Pockets()
        clean,prep_plain=prep_deco()
        use=place_factory()
        result=[]
        for item in zrows:
            slot=item['slot'];h=item['pocket'];pk=store.get(h)
            src=source[slot,A3]
            require(h==src['pocket'] and item['seed']==src['seed'],'pair mismatch')
            for panel in ['main','combined']:
                edit=bool(panel=='combined' and item['accepted'] and item['trigger']['Active'])
                row=dict(item['edit'],slot=slot) if edit else src
                folder=BIG/'panels'/('edited' if edit else 'main')/str(slot)
                variants=['ArmA_D0','DecoV2_D2'] if panel=='combined' else ['ArmA_D0','ArmA_D2','DecoV2_D0','DecoV2_D2']
                if row['output']['success']:
                    records=replay(row,edit,pk,(enc,base,net),folder,clean,use,source[slot,'D2'])
                else:
                    records={v:dict(eligible=0,success=0,strict=0,added=0,fallbacks=0,raw_n=0,raw=None,post=None,actions=[],bare=None,full=None,failure=row['output']['failure']) for v in variants}
                for v in variants:
                    result.append(dict(slot=slot,pocket=h,seed=src['seed'],panel=panel,edited=edit,arm=v,**records[v]))
        require(len(result)==540,'denominators')
        for panel,n in [('main',76),('combined',79)]:
            require(sum(x['success'] for x in result if x['panel']==panel and x['arm']=='ArmA_D0')==n,'baseline count')
        write('TASKS.jsonl',''.join(json.dumps(x,allow_nan=False)+'\n' for x in result))
        write('DECISION_LOCK.json',dict(tasks=sha(R/'TASKS.jsonl'),checkpoint=sha(R/'best_deco_v2.pt'),extra_diffusion_steps=0))
        write('FROZEN_AFTER.json',dict(read('FROZEN_AFTER.json'),after_replay=audit(enc,base)))
    mark('2_gpu','双面板逐槽决策已封存，GPU 已释放')
if __name__=='__main__':run(main)
