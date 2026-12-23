"""Single allocated GPU after CPU split verification, through frozen decision."""
import safety as s
from safety import *
from runtime import exclusive,setup,verify_ownership

def main():
    s.PHASE='train'
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules,'CUDA order')
    test_boundary()
    a=read('SPLIT_AUDIT.json')
    check(a['passed'] and not a['official_access'] and not any(sum(v.values()) for group in
        [a['after'],a['sm']['overlap']] for v in group.values()),'audit gate')
    for k,p in [('sets',W/'sets.json'),('graphs',P5W/'graphs.json'),('chains',W/'chains.json')]:fixed(p,a[k])
    fixed(U1,SHA)
    for part,rows in roster().items():check(a['sm']['digests'][part]==digest(rows),'SM inputs')
    check(digest(read(W/'geom.json'))==a['geom_digest'],'GEOM set')
    if LOCK.exists():
        fixed(WEIGHT,read(LOCK)['sha256'])
        return
    with exclusive() as info:
        dev=setup(info)
        from gate_m1 import gate,load_model,seed_everything,BASE_SEED,Library,Mixed
        from dataset import Source
        from fit_m1 import fit,config
        seed_everything(BASE_SEED)
        net=load_model(dev)
        data=Mixed(Library(),Source())
        grid=read(P2/'CONFIG.json')['grid']
        path=R/'GATE0_M1.json'
        if path.exists() and read(path)['passed']:
            g=read(path)
            check(g['split']==sha(R/'SPLIT_AUDIT.json'),'split mismatch')
        else:g=gate(dev,net,data,grid)
        check(g['passed'],'incomplete gates')
        if not (R/'CONFIG.json').exists():write('CONFIG.json',config(g,grid))
        cfg=read('CONFIG.json')
        check(cfg['gate']==sha(path) and cfg['init']==SHA,'config drift')
        verify_ownership()
        fit(net,data,cfg)
    status('GPU_RELEASED')
if __name__=='__main__':guard(main)
