"""One time eligibility checks, six original replays and two sign tests precede any panel generation."""
from common6b import *
from unittest.mock import patch
import inspect
def preflight():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    write('HISTORY_BEFORE.json',history())
    pins=checks()
    write('CONFIG.json',config())
    arc=check_tasks()
    write('INPUT_LOCK.json',dict(pinned=pins,archive_sha=arc,external_sha_origin='individual zip CRC + first observed SHA-256, later rechecked. Pose anchored in sealed TASKS terminal T/R SHA-256, graph and reconstructed coordinates',
        gpu_source={p.name:sha(p) for p in (R/'code').glob('*') if p.name in ('env.sh','run.sh','execute6b.py','common6b.py','launch6b.py')}))
    a,z,_=load_gpu6()
    import torch,numpy as np
    from witness4 import independent_check
    assert not torch.cuda.is_initialized()
    meta=old(O,'OFFICIAL100_POCKETS_AUDIT.json')
    assert meta['sources']=={'official.sqlite':76,'frozen_read_pocket':24}
    tries={p['slot']:p for p in lines(Z/'PROPOSALS.jsonl') if p['status']=='feasible'}
    assert len(tries)==1000
    align=[];candidates=[];data=[];zero={};extra=[]
    for j in jobs():
        s,info=a.sample(j)
        slot=j['slot'];i=j['id'];h=j['pocket'];o=j['output'];pr=tries[slot]
        assert pr['bag']==j['bag'] and pr['attempt']==j['attempts'] and pr['nodes']<=25000 and pr['layout_total']==s.l.total<=250000
        assert independent_check(a.sol.bank,s.keys,pr['witness'])
        source=meta['records'][i];assert source['pocket']==h and source['id']==i
        pk=a.pockets[h];assert all(torch.equal(s.pk.graph[k],pk['graph'][k]) for k in ('pos','x','mask','node_entity'))
        main=a.pose_at(s,o['raw'],srcdir(j))
        other=a.pose_at(s,o['suffix'],srcdir(j))
        assert o['adopt']==int(a.rescore.choose(o['raw'],o['suffix']))
        v=other if o['adopt'] else main
        assert o['selected']==(SP if o['adopt'] else MAIN)
        assert main['id']==o['stable_id'] and main['seed']==j['seed']
        align.append(dict(slot=slot,id=i,source=source['source'],terminal=o['raw']['terminal'],coords_exact=True,**info))
        if o['raw']['success']:
            dist=(main['core_A'][:,None]-s.pk.xyz[None]).norm(dim=-1)
            d1,d2=dist.flatten().topk(2,largest=False).values.tolist()
            if d1<2.2:candidates.append((d2-d1,slot))
        rec=dict(slot=slot,id=i,pocket=h,seed=j['seed'],geometry={},links=a.physical(s,v))
        if o['success']:
            zero.setdefault((source['source'],o['trigger']),slot);extra.append(slot)
        for kind in ['bare','full']:
            if not (o['success'] if kind=='full' else o['bare_success']):continue
            obj=a.previous(j,kind);fr=pk['frame']
            x=((torch.tensor(a.points(obj))-fr['origin'].double())@fr['axes'].double()).float()
            n=len(s.f)
            assert float((x[:n]-v['core_A']).abs().max())<1.e-5
            x[:n]=v['core_A']
            g=a.metrics(x,obj,s)
            assert abs(g['min_protein_A']-o['bare_contacts' if kind=='bare' else 'final_contacts']['min_protein'])<1.e-5
            rec['geometry'][kind]=g
        data.append(rec)
        if (slot+1)%200==0:state('0',f'已逐原子核对 {slot+1} 槽的输入、主轨和封存图')
    sign=[]
    for gap,slot in sorted(candidates,key=lambda x:(-x[0],x[1])):
        if slot//10 not in {s//10 for s in sign}:sign.append(slot)
        if len(sign)==2:break
    zero=list(zero.values())
    assert len(zero)==4 and len(sign)==2
    for slot in extra:
        if slot//10 not in {s//10 for s in zero}:zero.append(slot)
        if len(zero)==6:break
    summary={}
    for kind in ('bare','full'):
        g=[p['geometry'][kind] for p in data if kind in p['geometry']]
        summary[kind]=dict(n=len(g),median_min_A=float(np.median([x['min_protein_A'] for x in g])),
            cutoffs={k:dict(clash_count=sum(x['pairs'+k]>0 for x in g),clash_rate=float(np.mean([x['pairs'+k]>0 for x in g])),mean_E=float(np.mean([x['E'+k] for x in g]))) for k in ['75','85','90']})
    write('STAGE0_BASE_DIAGNOSIS.json',dict(n=1000,aligned=align,summary=summary,geometry=data,sign=sign,zero=zero,
        verified_main_sha=1000,verified_witness=1000,source_counts=meta['sources'],pockets=100))
    assert not torch.cuda.is_initialized()
def device(index):
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(index) and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
    import torch,numpy as np
    assert not torch.cuda.is_initialized()
    ref=read('DEVICE.json')['devices'][str(index)];d=idle(index).get(index)
    if not d:raise Blocked('no longer idle before CUDA initialization')
    assert all(d[k]==ref[k] for k in ('index','name','bus','uuid'))
    assert torch.cuda.device_count()==1
    prop=torch.cuda.get_device_properties(0)
    assert prop.name==d['name'] and 'GPU-'+str(prop.uuid).removeprefix('GPU-')==d['uuid']
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_default_dtype(torch.float32);torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True);torch.set_num_threads(1)
    random.seed(20261218);np.random.seed(20261218);torch.manual_seed(20261218)
    dev=torch.device('cuda:0')
    assert torch.arange(5,device=dev,dtype=torch.float32).square().sum().item()==30
    assert not (torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32)
    d.update(visible_count=1,torch_uuid=str(prop.uuid),logical='cuda:0',fp32=True,amp=False,tf32=False,benchmark=False,deterministic=True,
        torch=str(torch.__version__),cuda=torch.version.cuda,pid=os.getpid())
    write(f'DEVICE_{index}.json',d);print(d,flush=True)
    return dev
def hard_tests(a,eng,z,records):
    import torch
    selections=read('STAGE0_BASE_DIAGNOSIS.json')
    u=dict(passed=False,align=1000,main_verified=1000,zero=[],sign=[],no_leak=a.leak())
    try:
        for slot in selections['zero']:
            if (R/'STOP.json').exists():raise InterruptedError
            j=records[slot]
            q=a.zero(j)
            q.update(id=j['id'],trigger=j['output']['trigger'],source=selections['aligned'][slot]['source'])
            u['zero'].append(q);print('zero',q,flush=True)
        gen=torch.Generator().manual_seed(a.cfg['se3_seed'])
        source=inspect.getsource(a.sign)
        assert source.count('.85')==2
        ns=vars(a).copy()
        exec(compile(source.replace('.85','.90'),'locked sign test at c=0.90','exec'),ns)
        with patch.object(z.basepath.move,'heads',eng.hybrid):
            for slot in selections['sign']:
                v=ns['sign'](records[slot],gen);u['sign'].append(v)
                yes,no=v['protein'],v['control']
                assert yes['prot_dummy_force']==0. and yes['prot_dummy']>0 and yes['prot_c']==.90
                assert yes['minimum']>no['minimum'] and yes['pair_distance']>no['pair_distance'],v
                assert max(v['se3_errors'])<1e-5 and yes['dT_bound_A']<=.2 and yes['dR_bound_rad']<=.12
        u['passed']=True
    finally:write('UNIT_TESTS.json',u)
def worker(index,first,last):
    import torch
    dev=device(index)
    locks=read('INPUT_LOCK.json')
    assert all(sha(R/'code'/n)==h for n,h in locks['gpu_source'].items())
    a,z,dual=load_gpu6()
    import deco6
    from backend4 import Engine,to_world
    records=jobs()
    py=old(O,NAME+'/FROZEN_AFTER.json')['before']
    engine=Engine(a.sol,z,a.rescore,dev)
    assert engine.identity==py
    a.engine=engine;a.original=engine.place;a.to_world=to_world
    a.extra=dual.combine=a.mount(dual)
    a.extra.policy=lambda k:(0.,.90)
    with torch.no_grad():
        if first==0:hard_tests(a,engine,z,records)
        else:
            while not (R/'UNIT_TESTS.json').exists():
                if (R/'STOP.json').exists():raise InterruptedError
                time.sleep(1)
        assert read('UNIT_TESTS.json')['passed']
        assert engine.fingers()==py
        print('Start ID',first,last-1,flush=True)
        place=deco6.place_factory()
        tag=f'shard_{first:02}'
        with patch.object(z.basepath.move,'heads',engine.hybrid),(R/(tag+'.jsonl')).open('x') as out:
            for j in records[first*10:last*10]:
                if (R/'STOP.json').exists():raise InterruptedError
                p=srcdir(j)/(MAIN+'.pt')
                assert sha(p)==locks['archive_sha'][pathkey(p)]
                s,_=a.sample(j)
                row=a.run_arm(j,s,D0);row.update(id=j['id'],method=D0)
                y=row['output']
                if y['trigger']:assert y['suffix'] and y['suffix']['steps']==9 if y['suffix']['complete'] else True
                assert not y['raw']['success'] or y['bare_success']
                t=time.monotonic()
                sec=deco6.modify(row,'D2',a.pockets[j['pocket']],place)
                sec.update(arm=D2,method=D2,secondary_seconds=time.monotonic()-t)
                assert row['files'].get('bare')==sec['files'].get('bare')
                for v in [row,sec]:
                    o=v['output']
                    if o['success']:assert o['bare_success'] and o['valid_final'] and not any(o['final_contacts'][k] for k in ['new_protein','new_intra','protein','intra'])
                    emit(out,v)
                if j['slot']%10==9:
                    progress=dict(id=j['id'],slots_done=j['slot']+1-first*10,last=last-1,time=now())
                    print(progress,flush=True);write(tag+'.json',progress)
    assert engine.fingers()==py and not (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32 or torch.is_autocast_enabled())
    write(f'FROZEN_{first:02}.json',dict(before=py,after=engine.fingers(),gpu=index,ids=[first,last-1],trained=0,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':
    if sys.argv[1]=='preflight':stop('0',preflight)
    else:stop('0-1',lambda:worker(*map(int,sys.argv[1:])))
