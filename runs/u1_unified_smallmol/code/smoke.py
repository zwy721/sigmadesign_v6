"""CPU-only integration check on a training row. Never selects a model."""
import safety
import os,torch
from safety import check, TMP, read
from sampler import Sampler, MAIN, W, runtime, seed
from dataset import Source
from unified_model import UnifiedModel
from geometry import observe, place_decor
from objectives import seed_everything

@torch.no_grad()
def run():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    torch.set_num_threads(1)
    seed_everything(82)
    runtime()
    src=Source()
    net,ref=UnifiedModel.initial(src.arr)
    del ref
    net.load_state_dict(torch.load(TMP/'progress.pt',map_location='cpu',weights_only=False)['model'])
    net.eval().requires_grad_(False)
    engine=Sampler(src,net,0.)
    r=next(x for x in src.rows['train'][:50] if int(x['n'])==3)
    h=r['pocket']
    pk=src.pocket(h)
    m=src.pose(r,False).mol
    x=src.record(r)
    bag=[src.ids[k] for k in x['keys']]
    frag=sum(([i]*len(src.q[j]) for i,j in enumerate(bag)),[])
    p,s,o=observe(m,x['xyz'],frag,set(),pk)
    local,f,sc=net.production([o])
    prob=net.deco_head(sc,local).softmax(-1).numpy()
    print('deco',place_decor(p,s,pk['graph']['pos'].numpy(),prob,True)[0],flush=True)
    sd=14317
    folder=TMP/'smoke'/str(__import__('time').time_ns())
    z=engine.z
    b=engine.sample(h,bag,pk,folder)
    prior=z.start(b.i,sd)
    print('start',h,bag,flush=True)
    q,v=engine.simulate(b,sd,MAIN,folder,prior)
    print('terminal',q,flush=True)
    if v:
        ob,u=src.editor_features(engine.terminal(b,h,bag,v))
        print('edit',net.editor_head(net.encode([ob])[1],[u])[0],flush=True)
    if q.get('eligible'):
        print(engine.simulate(b,sd,W,folder,prior,(q,v),a3=True)[0],flush=True)
    from train import trajectory
    import evaluate
    native=evaluate.original(torch.device('cpu'))
    grid=z.spec(MAIN)
    ex=src.pose(r,False)
    seed_everything(sd)
    a,=trajectory(native,[ex],grid)
    print('mode1 original',a[0],flush=True)
    if torch.equal(next(net.backbone.parameters()),next(native.parameters())):
        assert all(torch.equal(a,b) for a,b in zip(net.backbone.parameters(),native.denoiser.model.parameters(),strict=True))
        seed_everything(sd)
        b,=trajectory(net,[ex],grid)
        print('mode1 delta',float((a-b).abs().max()),flush=True)
        assert torch.equal(a,b)
    pp=engine.propose(h,sd)
    print('proposal',pp['bag'],len(pp['attempts']),flush=True)
    for enabled in [False,True]:
        res=engine.branch(h,sd,bag,folder/'branch',enabled)
        print('branch',enabled,res['audit']['decision'],res['results']['D2']['output']['status'],flush=True)
    print('smoke done')
if __name__=='__main__':run()
