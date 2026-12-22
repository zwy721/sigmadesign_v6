"""One gated job. The parent has no torch import or CUDA visibility until the CPU gate passes."""
import safety as safe
from safety import *
from runtime import exclusive,setup,verify_ownership

def preflight():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules,'premature torch')
    safe.PHASE='train'
    test_boundary()
    a=read('SPLIT_AUDIT.json')
    check(a['passed'] and a['device']=='CPU' and not a['official_access'] and not a['train_cyclic'] and
          a['max_roundtrip_A']<1.e-4 and a['ProtFrag']['records']==70498,'CPU audit')
    for d in (a['intersections'],a['sm']['overlap']):
        check(all(not any(v.values()) for v in d.values()),'overlap')
    fixed(U1,SHA)
    fixed(W/'graphs.json',a['graph_digest']);fixed(W/'sets.json',a['set_digest'])
    sets=read(W/'sets.json');meta=read(W/'graphs.json')
    check(len(sets['pep_val_4_6'])==38 and digest(sets['train'])==a['train_digest'],'rosters')
    check(set(meta)==set(sets['train']+sets['pep_val_4_6']),'graph roster')
    for k,v in meta.items():
        check(v['path']=='pep_cache/'+k+'.pt' and 4<=v['aa']<=6 and not v['rings'],'cache scope')
        fixed(W/v['path'],v['sha256'])
    for key,rows in roster().items():check(digest(rows)==a['sm']['digests'][key],'SM roster')
    status('GATE_PASS',counts=a['counts'])
    return a

def main():
    if (W/'completed.json').exists():return
    a=preflight()
    with exclusive() as info:
        dev=setup(info)
        if not LOCK.exists():
            from joint_p4 import fit
            fit(dev,a)
        import gc,torch
        gc.collect()
        torch.cuda.empty_cache()
        verify_ownership()
        from replay_p4 import replay
        replay(dev)
    status('RELEASED',physical=info['physical'])
if __name__=='__main__':guard(main)
