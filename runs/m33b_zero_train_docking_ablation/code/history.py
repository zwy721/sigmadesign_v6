"""Independent control comparison after the baseline has been ranked."""
from safety import *
from collections import Counter
def verify_base():
    base=M29/'PB30_B1.csv'
    fixed(base,'6ef65c1f836c43bcca8d5e00a74f1ce72d5b39280169725df9c2f7ccd0a7d827')
    with base.open() as f:old={r['pocket']:r for r in csv.DictReader(f) if r['model']=='B1'}
    hits=Counter()
    changes=[]
    for k in IDS:
        rows=[read(TMP/'blind/base'/k/str(s)/'blind.json')['raw'] for s in range(20)]
        r=max(rows,key=lambda x:x['old5'])
        ref=old[k]
        check(r['seed']==int(ref['seed']) and r['p5']==float(ref['pb5']) and r['energy']==float(ref['vinardo']),'replay '+k)
        hits['matches']+=1
        hits['joint']+=int(ref['joint'])
        u=max(rows,key=lambda x:x['old7'])
        v=max(rows,key=lambda x:x['score'])
        for s,x in enumerate(rows):
            prev=read(rec(k).parent/f'B1{s}.json')
            check(prev['sha']==x['sha'],'archive SHA')
            if prev['energy']!=x['energy']:changes.append((k,s))
            hits['nonnegative']+=int(x['energy']>=0)
        hits['change_PB7']+=int(r!=u)
        hits['change_sign']+=int(u!=v)
    check(hits['matches']==30 and hits['joint']==19,'historical control')
    return dict(hits,changed_vinardo=changes)

def orig5():
    p=M28/'task1a/PB308_M25_10A_PAIRED.csv'
    fixed(p,'0102fecfa486f1cbc7ff1a8b43c587ec7864150b650ba85af78f6c09f632d9a3')
    with p.open() as f:
        old={r['id']:r for r in csv.DictReader(f) if r['model']=='M2.5_M2.6_Unified' and r['selection']=='Vinardo-PB5'}
    check(set(old)==set(IDS) and sum(int(x['orig_joint']) for x in old.values())==19,'Orig 5 A')
    return old
