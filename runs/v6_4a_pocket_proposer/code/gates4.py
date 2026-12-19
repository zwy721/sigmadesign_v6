"""Pre-training gates. No optimizer step, no developer-test examples."""
from data4 import *
from model4 import *
from gpu4 import gpu,encoder,finger
from protein4 import features,OnlyGraph,rigid,protein,Pockets
from cache4 import make
from witness4 import Solver,independent_check
import math
from contextlib import nullcontext

def rigid_tests(net,enc,ds,store,indices,dev,tests):
    rng=torch.Generator().manual_seed(642000)
    source=Pockets()
    ids=[ds.pockets[k] for k in indices]
    v,y,_=ds.get(indices,dev)
    p,mask,real=store.pack(ids,dev)
    def forward(net,tokens,x,m=mask,r=real):
        raw,allowed,aux=net(tokens,x,m,r)
        finite(raw,aux)
        return raw,allowed
    net.eval()
    with torch.no_grad():
        z=net.double()
        packed=p.double()
        ref,allow=forward(z,v,packed)
        tests['decoder_FP64']=[]
        for _ in range(3):
            changed=packed.clone()
            for j in range(len(ids)):
                changed[j,:,128:131]=rigid({'pos':packed[j,:,128:131].cpu()},rng)['pos'].to(dev)
            raw,a=forward(z,v,changed)
            gap=float((raw-ref).abs().max())
            tests['decoder_FP64'].append(gap)
            assert torch.equal(allow,a) and gap<1e-10,('FP64 decoder',gap)
        net.float()
        raw,a=forward(net,v,p)
        tests['batch_1_vs_8']=[]
        for j,h in enumerate(ids):
            single,allowed=forward(net,v[j:j+1],*store.pack([h],dev))
            delta=float((raw[j:j+1]-single).abs().max())
            tests['batch_1_vs_8'].append(delta)
            assert torch.equal(a[j:j+1],allowed) and delta<1.e-5,('padding',j,delta)
        tests['raw_to_logits_FP32']=[]
        for j in range(3):
            h=ids[j];g=source.get(h)['graph']
            def encode(payload):
                rec=protein(OnlyGraph(payload),h)
                hp=features(enc,[rec])[0]
                u=make(rec[1],hp)[0].unsqueeze(0).to(dev)
                return hp,forward(net,v[j:j+1],u,torch.ones(u.shape[:2],device=dev,dtype=torch.bool),real[j:j+1])[0]
            h0,x=encode(dict(graph=g))
            h1,y0=encode(dict(graph=g,targets=object(),ligand=object(),R0=object(),xyz=object()))
            assert torch.equal(h0,h1) and torch.equal(x,y0)
            _,u=encode(dict(graph=rigid(g,rng)))
            e=float((x-u).abs().max())
            tests['raw_to_logits_FP32'].append(e)
            assert e<1e-4,('E2E rigid',e)
        tests['ligand_tamper_diff']=0.
        # Equal-shaped valid sequences whose first two entered cores agree.
        seqs=[[int(t)]*6 for t in torch.argsort(net.rank)[10:18].cpu().tolist()]
        altered=[q[:2]+[int(torch.argsort(net.rank)[-1])]*4 for q in seqs]
        v0,_=encode_targets(seqs);v1,_=encode_targets(altered)
        v0,v1=v0.to(dev),v1.to(dev)
        st=torch.cuda.get_rng_state()
        f0,m0=forward(net,v0,p);bar0,_=net.prefix(v0)
        torch.cuda.set_rng_state(st)
        f1,m1=forward(net,v1,p);bar1,_=net.prefix(v1)
        gap=float((f0[:,:3]-f1[:,:3]).abs().max())
        tests['future_diff']=gap
        assert gap==0. and torch.equal(m0[:,:3],m1[:,:3]) and torch.equal(bar0[:,:3],bar1[:,:3])
        assert not torch.equal(f0[:,3:],f1[:,3:])
        nullreal=torch.zeros_like(real)
        null1=forward(net,v,p,mask,nullreal)[0]
        null2=forward(net,v,torch.zeros_like(p),mask,nullreal)[0]
        assert torch.equal(null1,null2)
        b=[0,0];e=[2]*10
        vx,labels=encode_targets([b,e]);vx,labels=vx.to(dev),labels.to(dev)
        x,allowed=forward(net,vx,None,None,nullreal[:2])
        t,s=nll(x,allowed,labels);finite(t,s)
        assert not allowed[:,:2,EOS_C].any() and allowed[:,2,EOS_C].all()
        assert allowed[1,10].sum()==1 and allowed[1,10,EOS_C] and t[1,10]==0
        assert allowed[0,1,0] and torch.equal(allowed[0,1,:M],net.rank>=net.rank[0])
        assert (t[0,3:]==0).all() and labels[0,2]==EOS_C and (labels[0,3:]==IGNORE).all()
        assert int(classes_to_tokens(torch.tensor(EOS_C)))==EOS and x.shape[-1]==2184
        tests.update(null_finite=True,null_pocket_independent=True,EOS=True,rank=True,repeated=True)
        net.mode='GeomOnly'
        v2=p.clone();v2[:,:,:128]=0.
        assert torch.equal(forward(net,v,p)[0],forward(net,v,v2)[0])
        net.mode='EqV2'
        tests['geom_channel_isolated']=True

def run():
    assert (R/'logs/backend_smoke.exit').read_text().strip()=='0' and read('BACKEND_SMOKE_TEST.json')['passed']
    prev=read('UNIT_TESTS.json');assert prev['protein']['passed'] and 'proposer' not in prev
    assert read('INPUT_LOCK.json')==assets()
    state('1','提议器开训前的因果与数值检查、显存预检')
    dev=gpu('proposer-gates')
    ds=DataSet('train');ge=DataSet('geom_train')
    store=Store(also_train=True)
    enc=encoder(dev);before=finger(enc)
    assert before==prev['protein']['frozen_before']
    tests=dict(passed=False)
    prev['proposer']=tests
    try:
        seed_all(642000)
        net=get_model('EqV2').to(dev)
        tests['parameters']=sum(p.numel() for p in net.parameters())
        indices=np.arange(8)
        tests['ids']=[int(ds.ids[i]) for i in indices]
        rigid_tests(net,enc,ds,store,indices,dev,tests)
        sol=Solver();cfg=read('CONFIG.json')
        witness=read('WITNESS_TESTS.json')
        assert witness['passed'] and witness['joint_conflict'][0]=='proven_infeasible' and witness['isolated']['status']=='proven_infeasible'
        for x in witness['development']:
            if x['status']=='feasible':
                assert independent_check(sol.bank,[sol.keys[j] for j in x['bag']],x['witness'])
        tests['witness_verified']=True
        tests['frozen_backend']=read('BACKEND_SMOKE_TEST.json')['before']==read('BACKEND_SMOKE_TEST.json')['after']
        assert tests['frozen_backend']
        draw(ds,ge)
        net.train();net.zero_grad(set_to_none=True)
        r=backprop(net,ds,indices,[True]+[False]*7,store,dev,8)
        grads={}
        for name,module in net.named_children():
            ps=[p.grad for p in module.parameters() if p.requires_grad]
            assert ps and all(t is not None for t in ps),name
            finite(*ps)
            grads[name]=sum(float(t.abs().sum()) for t in ps)
        grads['null_pocket']=float(net.null_pocket.grad.abs().sum())
        assert all(v>0 and math.isfinite(v) for v in grads.values())
        tests['CD_grad_l1']=grads
        net.zero_grad(set_to_none=True)
        g=backprop(net,ge,indices,[True]*8,store,dev,8)
        assert net.aux.weight.grad is None and net.pocket_proj[0].weight.grad is None
        assert all(t.grad is not None and t.grad.abs().sum()>0 for t in [net.w_chem.weight,net.classifier.weight,net.null_pocket])
        tests['GEOM_grad_norm']=float(g[-1])
        assert finger(enc)==before
        tests.update(frozen_grads=0,frozen_unchanged=True)
        del enc
        net.zero_grad(set_to_none=True)
        # Conservative working bound includes RBF materialization, scores and both encoder layers.
        def count(h):
            x=store.index[h];return x['end']-x['start']
        largest=np.argsort([-count(h) for h in ds.pockets],kind='stable')[:16]
        worst=max(map(count,store.index))
        torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info()
        micro=next((n for n in (16,8,4,2,1) if n*worst**2*640+4*2**30<.75*free),None)
        if micro is None:raise Blocked('No safe gradient accumulation configuration')
        torch.cuda.reset_peak_memory_stats()
        res=backprop(net,ds,largest,[False]*16,store,dev,micro)
        finite(res)
        peak=torch.cuda.max_memory_allocated()
        if peak>.9*total:raise Blocked('Insufficient memory reserve')
        tests['memory']=dict(effective=16,microbatch=micro,accumulation=16//micro,largest_nodes=[count(ds.pockets[i]) for i in largest],
                        p_max=worst,peak_bytes=peak,device_total=total,before_free=free)
        cfg.update(microbatch=micro,accumulation=16//micro,parameters=tests['parameters'],memory=tests['memory'],
           schema='[h128 (zero for GeomOnly), train norm x10, entity16 residue16, train normalized radial1 density3 global5], real atom statistics. PAD ignore.',
           rbf='24 Gaussian, 0..23 A, sigma 1 A',progress='n/10, total bare heavy/50, average max degree/4',
           data_hash=sha(R/'STREAMS.json'),pre_smoke_config_sha=sha(R/'CONFIG.json'))
        # Preserve the pre-smoke configuration and its checksum independently.
        shutil.copyfile(R/'CONFIG.json',R/'PRE_SMOKE_CONFIG.json')
        write('CONFIG.json',cfg)
        tests['passed']=True;prev['passed']=True
    finally:write('UNIT_TESTS.json',prev)
    state('1','预检通过，锁定有效批量 16',microbatch=micro,params=tests['parameters'])
if __name__=='__main__':execute('1',run)
