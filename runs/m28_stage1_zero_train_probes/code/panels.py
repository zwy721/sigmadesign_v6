from safety import *
from collections import Counter
B=R/'task1b'
protocol=S/'tmp/work/engine'
def historical():
    fixed(M25/'.work/sm_C.json','9a3f4f558f70a4e1dc1a0e2265aafed48b3f8873085a139b7e69768f31fca9d5')
    return {r['slot']:r for r in read(M25/'.work/sm_C.json') if r['mode']=='A3' and r['gate']=='D2'}
def get_src():
    import dataset
    from unittest.mock import patch
    # Inherit M25's immutable selection lock before constructing the test-only reader.
    fixed(M25/'DECISION_LOCK.json','7dbb0e7b50d47dad4adbfe1b0a6174312b7638d24dfd8a9e73de972a6189f8b1')
    check(read(M25/'DECISION_LOCK.json')['sha256']==W_SHA,'decision')
    with patch.object(dataset,'R',M25):src=dataset.Source(test=True)
    return src
def panels():
    assets()
    for p,h in [(H/'SPLIT_AUDIT.json','d27c88d139b42a5c7d193b71b915fe7cb4a2aaece216a85e6a1d803568cce37f'),
        (A/'POCKET_SPLIT_AUDIT.json','993dfad2dceedd32d0f96903b5f4ec91a8937ede66c3c5ca468ac286915107ea'),
        (REF/'SPLIT_AUDIT.json','cfdcdde3b9de32c067aacd82264ce471abe7acc970dc6be377931d2798798cac'),
        (S/'TASKS.jsonl','a6fcc23e317c3b93c7eade042317b27201e89cc7f6f5c3841d3a6981cc4ee3ef'),
        (GEOM/'cd_linker_bare.sqlite','39e14d50dde38dc4e5f0b88389ea5892556ddff095e54489d8de9af7cc0d77df'),
        (GEOM/'cd_deco_clean.sqlite','7b17a755da7f7e8715333a021eb96079891b03476454c31b808ceab1eead223a'),
        (GEOM/'bodies_bare_geom_union.pt','86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05'),
        (A/'core_static.npz','a6772ac95667dfa4a4341c8d62b405d1b3cbe21d8a69d366493c748aee7ec499'),
        (CKPT,'db15427ca349e6f1e5f894bff841112c7360384886aa472667d8011307cad382')]:fixed(p,h)
    a,b,c=read(A/'POCKET_SPLIT_AUDIT.json'),read(H/'SPLIT_AUDIT.json'),read(REF/'SPLIT_AUDIT.json')
    check(a['exclusions']['pocket']==100 and a['exclusion_digest']==b['exclusion_digest']==c['exclusion_digest'],'seal')
    t=roster()
    with db(GEOM/'cd_deco_clean.sqlite') as con:
        for x in t['test_dev']:
            v=con.execute('select uid from examples where split=? and id=?',(x['original'],x['id'])).fetchone()
            if v:x['uid']=v[0]
    proof={}
    for split in ('test_dev','val_select'):
        check(digest(t[split])==b['digests'][split]==c['digests'][split],'roster')
        f=A/(split+'.csv.gz');fixed(f,a['digests'][f.name])
        fields=['pocket','pdb','identity']
        def keys(rows):return {tuple(x[k] for k in fields) for x in rows}
        with gzip.open(f,'rt') as g:check(keys(t[split])<=keys(csv.DictReader(g)),'subset')
        proof[split]={k:a['official_overlap'][split][k] for k in fields}
        check(not any(proof[split].values()),'exclusion')
    d1=[dict(panel='D1',**{k:x[k] for k in ['slot','pocket','seed','bag','prior_sha']})
        for x in map(json.loads,(S/'TASKS.jsonl').read_text().splitlines()) if x['arm']=='Base']
    hist=historical()
    check(len(d1)==len(hist)==90 and {(x['pocket'],x['seed']) for x in d1}==
        set(itertools.product([x['pocket'] for x in t['test_dev']],DEV_SEEDS)),'pairing')
    old={(r['pocket'],r['seed']):r for r in hist.values()}
    same=sum(old[x['pocket'],x['seed']]['initial_bag']==x['bag'] for x in d1)
    print('Historical identical inputs',same)
    src=get_src()
    pool=[(split,r) for split in proof for r in t[split] if 7<=int(r['n'])<=10]
    # One unique pocket per complex, 8/8/7/7. Exclude D1 pockets for independent blocks.
    used=set(src.allow);d2=[]
    rejected=[]
    while len(d2)<30:
        k=7+len(d2)%4
        split,r=min(((a,x) for a,x in pool if int(x['n'])==k and x['pocket'] not in used),
                    key=lambda v:digest([642011,v[1]['pocket'],v[1]['id']]))
        h=r['pocket'];used.add(h);src.allow.add(h)
        x=src.record(r)
        bag=sorted([src.ids[j] for j in x['keys']],key=lambda j:src.arr['rank'][j])
        check(len(bag)==k,'bare count')
        total=int(src.sol.layouts.get(tuple(src.keys[j] for j in bag)).total)
        if total>250000:
            rejected.append(dict(id=r["id"],k=k,total=total));continue
        d2.append(dict(panel='D2',pocket=h,bag=bag,source=split,id=r['id'],pdb=r['pdb'],identity=r['identity']))
    rows=[dict(r,seed=sd,slot=i) for i,(sd,r) in enumerate(itertools.product(DEV_SEEDS,d2))]
    pin(B/'DEV_K7_10_PANEL.json',dict(slots=rows,sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        source='cd_linker_bare.sqlite',real=90,layout_rejected=rejected,generated=0,eligible_rows=len(pool),k_counts=dict(Counter(str(len(r['bag'])) for r in rows))))
    pin(B/'DEV90_STANDARD.json',d1)
    import torch,io
    pp={}
    for h in sorted(used):
        for conn in src.pdb:
            blob=conn.execute('select payload from pockets where sha=?',(h,)).fetchone()
            if blob:break
        pp[h]=hashlib.sha256(blob[0]).hexdigest()
    pin(B/'ASSETS.json',dict(seal=a['exclusion_digest'],subset_overlap=proof,method='signed-by-hash parent audit + tuple subset; identity = canonical isomeric SMILES digest',
        panels=[sha(B/f) for f in ['DEV90_STANDARD.json','DEV_K7_10_PANEL.json']],pocket_payload_sha256=pp,
        code_sha256=sha(R/'code/upstream.sha256'),weight=W_SHA,matched_history=same,canaries=boundary_tests()))
    print('PANELS_LOCKED',len(pp))
def load_panels():
    q=read(B/'ASSETS.json')
    for n,h in zip(['DEV90_STANDARD.json','DEV_K7_10_PANEL.json'],q['panels']):fixed(B/n,h)
    return read(B/'DEV90_STANDARD.json'),read(B/'DEV_K7_10_PANEL.json')['slots']
if __name__=='__main__':panels()
