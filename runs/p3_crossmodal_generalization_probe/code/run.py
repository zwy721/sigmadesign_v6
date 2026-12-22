"""This interpreter stays CUDA-free until the completed CPU audit has been verified."""
import safety as safe
from safety import *
from runtime import exclusive,verify_ownership,setup

def preflight():
    check('torch' not in sys.modules and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU entry')
    safe.PHASE='train'
    test_boundary()
    a=read('SPLIT_AUDIT.json')
    check(a['passed'] and a['device']=='CPU' and not a['official_access'] and not a['train_cyclic'] and
          a['max_roundtrip_A']<1.e-4 and a['cp_intersection']==19,'failed gate')
    for sets in (a['train_intersection_raw'],a['validation_intersection'],a['sm']['overlap']):
        check(not any(any(v.values()) for v in sets.values()),'nonzero split overlap')
    fixed(W/'graphs.json',a['graph_digest'])
    fixed(W/'sets.json',a['set_digest'])
    fixed(U1,SHA)
    sets=read(W/'sets.json')
    check({k:len(v) for k,v in sets.items()}==a['group_counts'] and digest(sets['train'])==a['train_id_digest'],'split')
    check(len(sets['pep_val_select'])==24 and len(sets['CPSea_zeroshot'])==20 and
          'CP07' not in sets['CPSea_zeroshot'] and 'CP07' in sets['CPSea_P0_P2'],'length panels')
    graphs=read(W/'graphs.json')
    for k in sets['train']+sets['pep_val_select']:
        path=W/graphs[k]['path']
        check(path.parent==W/('train' if k in sets['train'] else 'val'),'phase')
        fixed(path,graphs[k]['sha256'])
    for name,h in a['sm']['digests'].items():
        if name!='test_dev':check(digest(roster()[name])==h,'SM set')
    status('CPU_GATE_VERIFIED',counts=a['group_counts'])
    return a
def main():
    if (W/'completed.json').exists():return
    a=preflight()
    with exclusive() as info:
        dev=setup(info)
        if not LOCK.exists():
            from fit import fit
            fit(dev,a)
        import gc,torch
        gc.collect()
        torch.cuda.empty_cache()
        verify_ownership()
        from blind import run
        run(dev)
    status('RELEASED',physical=info['physical'])
if __name__=='__main__':guard(main)
