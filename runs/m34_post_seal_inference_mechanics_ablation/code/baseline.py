"""Independent, read-only verification of all m32 B1 base rankings."""
from ledger import *
def verify():
    src=archive_pb()
    total=Counter()
    for k in read(BL/'ids.json'):
        folder=BL/'rank/base'/k
        if not all((folder/str(i)/'blind.json').exists() for i in range(20)):continue
        rows=[read(folder/str(i)/'blind.json')['raw'] for i in range(20)]
        old=src['B1',k]
        for x,y in zip(rows,old,strict=True):
            check(x['sha']==y['pred'] and x['seed']==y['seed'],'base binding')
            total['p5_diff']+=int(x['p5']!=y['pb5'])
            total['energy_diff']+=int(x['energy']!=y['vinardo'])
        x=max(rows,key=lambda r:r['old5'])
        y=max(old,key=lambda r:r['rank'])
        total['n']+=1
        total['same_seed']+=int(x['seed']==y['seed'])
        total['joint']+=old[x['seed']]['joint']
        total['mono_seed_changes']+=int(x['seed']!=max(rows,key=lambda r:r['score5'])['seed'])
        total['orig_joint']+=max(src['orig',k],key=lambda r:r['rank'])['joint']
    print(dict(total),flush=True)
    if total['n']==307:
        check(total['joint']==189 and total['same_seed']==307 and total['orig_joint']==228,'baseline')
        write(EV/'control.json',dict(total))
    return total
if __name__=='__main__':verify()
