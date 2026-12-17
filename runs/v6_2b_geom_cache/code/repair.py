"""Recover only the independent deco records for unknown, multiport capped atoms."""
from shared import *
import scan
def main():
    doc=read(Q/'SCAN_AUDIT.json')
    if not doc['train']['counts'].get('error_partition_AssertionError'):return
    scan.split='train'
    scan.fd=os.open(G/'train_data.pickle',os.O_RDONLY)
    index=np.load(Q/'tmp/train.npy')
    prior.setup()
    recovered=[]
    for i,name,trace in get('train_exceptions.pkl'):
        if name!='error_partition_AssertionError':continue
        assert 'unknown_with_stereo_h' in trace
        item,status=scan.scan_one((i,*index[i].tolist()))
        assert status=='retained' and not item['full'] and item['deco_only_unknown_cap']
        recovered.append(item)
    os.close(scan.fd)
    assert len(recovered)==doc['train']['counts']['error_partition_AssertionError']
    from heapq import merge
    merged=merge(records('geom_train.partitions'),recovered,key=lambda r:r['i'])
    ik=set();sc=set();last=-1
    with (H/'recovered.tmp').open('wb') as f:
        for r in merged:
            assert r['i']>last
            last=r['i'];ik.add(r['fp'][1]);sc.add(r['fp'][2]);dump(f,r)
    val=list(records('geom_val.partitions'))
    assert not ik&{v['fp'][1] for v in val}
    (H/'recovered.tmp').replace(H/'geom_train.partitions')
    doc['train']['counts']['retained']+=doc['train']['counts'].pop('error_partition_AssertionError')
    doc.update(train_inchi14=len(ik),train_murcko=len(sc),overlap_murcko=len(sc&{v['fp'][2] for v in val}),
               val_molecules_seen_murcko=sum(t['fp'][2] in sc for t in val),
               recovered_deco_only=[v['i'] for v in recovered])
    save('SCAN_AUDIT.json',doc)
    stamp('deco recovered',doc['recovered_deco_only'])
if __name__=='__main__':main()
