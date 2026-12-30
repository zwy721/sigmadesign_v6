from routing import *
from card import owner

def save(e,r,a,nets):
    proposal=read(prop(r,{2:1,4:0}.get(a,a)))
    bag=proposal['bag']
    d=folder(r,a)
    d.mkdir(parents=True,exist_ok=True)
    if a==4:
        for other in [2,3]:
            prev=read(folder(r,other)/'summary.json')
            if prev['initial_bag']==bag and bag is not None:
                # C2 and C3 have bitwise identical non-BagHead tensors. BagHead is never
                # invoked by branch(). Reuse the identical full production branch.
                sm.record(d/'summary.json',dict(prev,arm=4,reuse=other,attempts=len(proposal['attempts']),
                          proposal_sha=digest(proposal),proposal_source=0))
                return
    shared=None
    if a==2:shared=folder(r,1)/'common'
    if a==3 and bag is not None and read(prop(r,1))['bag']==bag:shared=folder(r,1)/'common'
    net=nets[{2:1,4:1}.get(a,a)]
    e.select(net,a,r,shared)
    if bag is None:
        row=dict(output=dict(success=0,strict=0,added=0,status='no_feasible_proposal',failure=['proposal']),
                 files={},edited=False,tried=False,before_pass=0,reason='proposal',bag=None)
        audit={}
    else:
        seed_everything(r['seed'])
        # Ensure no second proposal or implicit BagHead call during synthesis.
        with patch.object(net.bag_head,'forward',blocked):
            row,audit=e.branch_c(bag,d)
    for f in row['files'].values():fixed(TMP/f['path'],f['sha256'])
    check(row['output']['strict']==int(row['output']['success'] and row['output']['added']>0),'strict')
    fp32()
    record=dict(arm=a,panel='C',slot=r['slot'],pocket=r['pocket'],seed=r['seed'],initial_bag=bag,
        attempts=len(proposal['attempts']),proposal_sha=digest(proposal),proposal_source={2:1,4:0}.get(a,a),reuse=None,
        row=row,paths=e.paths,editor={k:audit.get(k) for k in ['decision','index','current','candidate','before','after','margin']},
        world_sha256=row['files'].get('full',{}).get('sha256',''))
    sm.record(d/'summary.json',record)

def worker():
    stage,rank,n=sys.argv[1:]
    rank,n=int(rank),int(n)
    owner()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    precision(False)
    seed_everything(642011)
    dev=torch.device('cuda:0')
    u='GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    check(torch.cuda.device_count()==1 and u==os.environ['CUDA_VISIBLE_DEVICES'] and torch.arange(5.,device=dev).square().sum()==30,'GPU')
    status('SELFTEST',stage_name=stage,rank=rank,uuid=u)
    rows=panels()
    if stage=='rescue':
        test=read(TMP/'test.json')
        check(digest(test)==read(TMP/'input.json')['rescue_test_sha'],'test lock')
        net,_=model(1,dev)
        e=Engine(Dev([test['pocket']]),net,.79)
        e.select(net,2,test)
        seed_everything(test['seed'])
        result,_,_=e.generate(test['pocket'],test['seed'],test['bag'],TMP/'rescue'/str(os.getpid()),True)
        q,=e.paths
        check(q['raw_success']==0 and q['kind']=='native' and q['why']=='rescued' and q['w_success']==1 and
              result['D2']['output']['success']==1 and not q['reused_main'],'D2 slot 30 rescue')
        write(TMP/'rescue.json',dict(slot=30,origin='D2',passed=True,**q))
        status('D2_RESCUED',main=q['main']['terminal'],terminal=q['w']['terminal'])
        return
    nets,models={},{}
    for a in [0,1,3]:nets[a],models[str(a)]=model(a,dev)
    check(models['1']['non_bag_digest']==models['3']['non_bag_digest'] and models['0']['bag_digest']==models['3']['bag_digest'],'splice')
    e=Engine(Dev({r['pocket'] for r in rows}),nets[0],.79)
    precision(False)
    if stage=='generate':
        gate=read('GATE0.json')
        check(gate['passed'] and gate['models']==models and gate['uuid']==u,'gate')
    else:check(stage=='propose' and read(TMP/'rescue.json')['passed'],'stage')
    status('RUNNING',stage_name=stage,worker=rank)
    for i,r in enumerate(rows[rank::n],1):
        owner()
        if stage=='propose':
            for a,net in nets.items():
                e.select(net,a,r)
                seed_everything(r['seed'])
                ans=e.propose(r['pocket'],r['seed'])
                dest=prop(r,a)
                dest.parent.mkdir(exist_ok=True,parents=True)
                sm.record(dest,ans)
        else:
            for a in [0,1,2,3,4]:
                save(e,r,a,nets)
                owner()
        if i==1 or i%3==0:status('PROGRESS',stage_name=stage,worker=rank,done=i,total=len(rows[rank::n]))
    anchor={str(a):nets[a].backbone.zero_calls for a in (1,3)}
    check(all(anchor.values()),'no B1 anchor hook')
    write(TMP/f'{stage}_{rank}.json',dict(models=models,anchor_calls=anchor))
    owner()
if __name__=='__main__':worker()
