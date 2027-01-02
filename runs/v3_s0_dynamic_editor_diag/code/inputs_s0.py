from safety import *
from inputs_c import PINS as previous,TRAIN_SHA,payloads
from collections import Counter
from types import SimpleNamespace as NS
DS=M33/'SLOTS_M33.csv'
CS=C/'SLOTS_M33C.csv'
D1=B/'DEV90_STANDARD.json'
D2=B/'DEV_K7_10_PANEL.json'
PINS={**{k:v for k,v in previous.items() if k.name not in ('REPLAY.json','mechanisms.py','model_m2.py')},
 R/'PREREGISTERED_GATES.json':'d2844c9f9d354022b50bab467782198983fbe7f31121db934ddde868c2a12bd4',
 START:W_SHA,D1:'ec0bb5ec5334b5d86533efd666d9f8af763f0e91f15fae05414ceebbc83e74b5',
 D2:'d5df7fcd22ce5cbb1ac9e6be8fafb9e974859f7a3910d2d740077da3c5f362cf',
 DS:'cad5d662bd545506d2261b352123c2779290a716d587640d0d367da25a5f6c1a',
 CS:'a476e5566f6d37fa0623c14aeb8273892067cbf29d0790853af36bce6b51e1b0',
 C/'code/mechanisms.py':'c8210f70347a6447cad076403b967aac245a6921b68f23b446b8f20ede7fa1b6',
 C/'code/routing.py':'52a45f7b30bef1824cdd7b58454181f7b1d023267cb13d69e4fcc5db7c5d990c',
 C/'code/networks.py':'a292d84f91f1eaae6fd006021dfbb734401dda7f7c4301ca07b8cb8db4d05269',
 C/'code/card.py':'32a11519c52f9cd821c6280fa09cb55af986aeeb8714f8d7442a393846c5d91c',
 C/'code/evaluate_c.py':'91b91c96b7828ed727b2ae79288e69f89e05eaebf9d04028d169f5647262c532',
 CACHE71/'sets.json':TRAIN_SHA,GEOM/'bodies_bare_geom_union.pt':'86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05'}
def canaries():
    out={}
    for name in 'm32_fake m34_fake official100_canary PB308/x PB428/x split_by_name.pt data/test/x crossdocked_pocket10/x'.split()+[k+'x' for k in DENY]:
        try:sys.audit('open',str(TMP/name),'r',os.O_RDONLY)
        except Stop:out[name]='blocked'
        else:raise Stop('canary '+name)
    return out
def data():
    panels={(a['panel'],a['slot']):a for a in read(D1)+read(D2)['slots']}
    tests=read(B/'SCORING_PROTOCOL.json')['tests']
    result=[]
    for path,arm in ((DS,'2'),(CS,'C2')):
        with path.open() as f:
            for a in csv.DictReader(f):
                if a['arm']!=arm:continue
                p=a.get('panel','C2')
                i=int(a['slot'])
                b=panels['D1' if p=='C2' else p,i]
                bag=json.loads(a['final_bag']) if p=='C2' else b['bag']
                check((b['pocket'],b['seed'],len(bag))==(a['pocket'],int(a['seed']),int(a['k'])),'join')
                check(int(a['joint'])==int(a['success']=='1' and all(a[t]=='1' for t in tests)),'joint')
                result.append(NS(panel=p,slot=i,key=f'{p}_{i}',bag=bag,pocket=b['pocket'],seed=b['seed'],a=a))
    check(len(set(r.key for r in result))==len(result)==270,'unique slots')
    for p,n,m in [('D1',79,74),('D2',36,25),('C2',83,73)]:
        rs=[r for r in result if r.panel==p]
        check(Counter((r.pocket,r.seed) for r in rs)==Counter(itertools.product({r.pocket for r in rs},DEV_SEEDS)) and len(rs)==90,'blocks')
        check([sum(int(r.a[k]) for r in rs) for k in ('success','joint')]==[n,m],'counts')
    return result
MAIN,W='M2_OPEN_BASE','M2_OPEN_W1_UNCOND'
def locate(r):
    a,i,p=r.a,str(r.slot),r.panel
    sel=a['selected']
    check(sel in (MAIN,W),'selection')
    root=(C if p=='C2' else M33)/'.work'
    if p=='C2':
        d=root/'slots/2'/i
        base=d/'edit_A3' if int(a['editor_accepted']) else root/'slots'/('1' if sel==MAIN else '2')/i/'common'
        picked=(d/'edit_A3' if int(a['editor_accepted']) else d/'common')/('main' if sel==MAIN else 'suffix')
    else:
        d=root/'slots/2'/p/i
        old=M29/'.work/gen'/p/i
        rescue=a['selection']=='protect_native_W_rescue'
        check(rescue==(p=='D2' and i in ('30','32')),'native rescue')
        base=old/'common' if sel==MAIN else old/'0' if rescue else d
        picked=d/'picked'
    doc=read(d/'summary.json')
    q=doc['row'] if p=='C2' else doc
    check(doc['slot']==r.slot and doc['arm']==2 and all(a[k]==q[k] for k in ['selected','selection','terminal']),'selection join')
    if p=='C2':check(q['bag']==r.bag and int(q['edited'])==int(a['editor_accepted']),'final bag')
    check(a['world_sha256']==doc['world_sha256'],'world digest')
    files=doc['row']['files']
    if files:
        for k,name in [('bare','bare.rdmol'),('full','DI.rdmol')]:
            h=files[k]['sha256']
            check(root/files[k]['path']==picked/name and h==(a['world_sha256'] if k=='full' else a.get('bare_sha256',h)),'molecule path')
            fixed(picked/name,h)
        actions=read(picked/'DI_actions.json')
        check(sum(bool(x['chosen']) for x in actions)==int(a['added']),'decoration')
    else:
        check(a['disconnected']=='1' and not a['world_sha256'] and not a.get('bare_sha256',''),'missing molecule')
    pt=base/(sel+'.pt')
    check(pt.is_file() and pt.resolve()==pt,'terminal absent '+r.key)
    allowed_pt.add(pt)
    return pt,picked,doc
def pose(z,r):
    pt,picked,doc=locate(r)
    v=z.saved(pt)
    check(z.hash_t(v['T'],v['R'])==r.a['terminal']==(doc['row'] if r.panel=='C2' else doc)['terminal'],'terminal '+r.key)
    check(v['protocol']==z.version and v['seed']==r.seed and v['T'].shape==(len(r.bag),3),'tensor identity')
    return v,picked,doc
def setup():
    import torch
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)
    from networks import precision,fp32
    precision(False)
    fp32()
    check(torch.backends.cuda.math_sdp_enabled(),'math_sdp')
def gate():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    g=dict(passed=False,training_steps=0,parameter_changes=0,model_selections=0,canaries=canaries(),weight=W_SHA)
    for p,h in PINS.items():
        fixed(p,h)
        if p in (DS,CS):
            check([s.split()[0] for s in (p.parent/'ARTIFACTS.sha256').read_text().splitlines() if s.split()[-1]==p.name]==[h],'manifest')
    g['pins']={str(p.relative_to(V6)) if p.is_relative_to(V6) else p.name:h for p,h in PINS.items()}
    rs=data()
    hs={r.pocket for r in rs}
    boxes=read(B/'BOXES.json')
    check(len(hs)==60 and hs==set(boxes),'development')
    g['payloads']=payloads(hs)
    for h in sorted(hs):
        for file,key in [('protein.pdb','protein'),('receptor.pdbqt','pdbqt')]:fixed(M29/'.work/receptors'/h/file,boxes[h][key])
    g.update(receptors=120,precision='FP32',tf32=False,autocast=False,grad=False,math_sdp=True,deterministic=True)
    assets()
    setup()
    import sampler
    z,_=sampler.runtime()
    t=g['time']=z.spec(MAIN)['time']
    print('MAIN time',t,flush=True)
    j=g['start_gentle']=min(range(0,17,2),key=lambda k:abs(t[k]-.135))
    g['refresh']=list(range(j,17,2))+[17]
    hashes={}
    for r in rs:
        try:
            v,d,doc=pose(z,r)
            pt=locate(r)[0]
            hashes[r.key]=[r.a['terminal'],sha(pt),r.a['world_sha256'],sha(d/'DI_actions.json') if r.a['world_sha256'] else '']
        except Exception:
            print('Gate-0 stopped at',r.key,'verified',len(hashes));raise
    g.update(verified_terminals=len(hashes),world_files=sum(bool(x[2]) for x in hashes.values()),slots_digest=digest(hashes))
    write(TMP/'hashes.json',hashes)
    write(TMP/'input.json',g)
    status('CPU_GATE_PASS',slots=len(hashes),start=j)
if __name__=='__main__':gate()
