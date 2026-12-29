"""The only admitted inputs are the two locked development panels and two EMAs."""
from safety import *
from collections import Counter

PINS={
    B/'ASSETS.json':'fd7844cb240578435e8d096767999bfb91aded1bee06dd28db20005cffeb73e7',
    B/'SLOTS.csv':'a89f4a597a539e400f2027b0b470a7abd7ac968a6a7b05c18c44900f3dbf8a2f',
    M29/'SLOTS_B1.csv':'a89bd5facea9cc6edf5e6df8b41dc9b25b1e2eb2ca6b76432bc1eba71f4ff47c',
    B/'BOXES.json':'2111af69c695fcaadf6f8a7899298c0df77940d0e4b6ebca6d605dce68beae5f',
    B/'SCORING_PROTOCOL.json':'1627abdb3f373833554c54af71ba75eec301ebc888e582a6c0f1dfd5c7150dac',
    M31/'FROZEN_SHA256.json':'8cfd417cb01aa2b335c9653155be3720dfe77bba9ae206caea83abdea951f1d3',
    M31/'code/inter31.py':'3a668456b75c1b5f5b8664f112c37eff135a727737452a3d9dab21bc9cd5730e',
    M29/'code/b1.py':'4663a134873eba1b9b13b1b06f3996b3571c4f649a1dd2be0278035d860f8f4a',
    M25/'code/empty_sites.py':'56a9c1a3ff17aa6ffd3c2aeb30d4e1b9af3b8681c1958a4b569e6dd1bce485b5',
    H/'code/sampler.py':'90e36ea260b5fca7bc38ca1600e5798a1ea3140bd856ab681da55fa5f4206b38',
    H/'code/geometry.py':'7bc6871a717e15ca9bcda8548fae71445b914c271af61e943690ba6b09cc71f1',
    Path(os.environ['S'])/'code/force6.py':'7ab52eb0bad3e57419d297078f7b68c90a2591c62c9acc8e213ef1ffea16898f'
}
FILES=['DEV90_STANDARD.json','DEV_K7_10_PANEL.json']
EXPECTED={'D1':(78,71),'D2':(36,23)}
NAMES=['B1_Base','B1_DecorIntra','B1_SplitHopW_DecorIntra','M31_k10_SplitHopW_DecorIntra']
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def panels():
    for p,h in PINS.items():fixed(p,h)
    doc=read(B/'ASSETS.json')
    for name,h in zip(FILES,doc['panels'],strict=True):fixed(B/name,h)
    rows=[read(B/FILES[0]),read(B/FILES[1])['slots']]
    ref={(r['panel'],int(r['slot'])):r for r in table(M29/'SLOTS_B1.csv') if r['arm']==r['panel']+'_B1'}
    orig={(r['panel'],int(r['slot'])):r for r in table(B/'SLOTS.csv') if r['arm']=='0'}
    check(len(orig)==len(ref)==180,'baseline ledger')
    tests=read(B/'SCORING_PROTOCOL.json')['tests']
    for panel,rs in zip(EXPECTED,rows,strict=True):
        ids={r['pocket'] for r in rs}
        check(len(ids)==30 and len(set(r['slot'] for r in rs))==90,'panel')
        check(Counter((r['pocket'],r['seed']) for r in rs)==Counter(itertools.product(ids,DEV_SEEDS)),'pairs')
        for r in rs:
            k=panel,r['slot']
            check(panel==r['panel'] and (panel=='D1' or 7<=len(r['bag'])<=10),'panel size')
            for a in (orig[k],ref[k]):
                check((a['pocket'],int(a['seed']),int(a['k']))==(r['pocket'],r['seed'],len(r['bag'])),'slot')
                check(a['initial']==orig[k]['initial']==r.get('prior_sha',a['initial']),'prior')
            r.update(prior_sha=orig[k]['initial'],ref=ref[k])
            q=ref[k]
            check(int(q['joint'])==int(q['success']=='1' and all(q[t]=='1' for t in tests)),'PB22 ledger')
        check(tuple(sum(int(r['ref'][k]) for r in rs) for k in ['success','joint'])==EXPECTED[panel],'baseline counts')
    data=rows[0]+rows[1]
    check(set(doc['pocket_payload_sha256'])>={r['pocket'] for r in data}==set(read(B/'BOXES.json')),'allowlist')
    return data

def folder(r,a):return TMP/'slots'/str(a)/r['panel']/str(r['slot'])
def old(r):return M29/'.work/gen'/r['panel']/str(r['slot'])
def payloads():
    hashes=read(B/'ASSETS.json')['pocket_payload_sha256']
    payload={h:hashes[h] for h in read(B/'BOXES.json')}
    cons=[db(TRAIN_DB),db(EXTRA_DB)]
    try:
        for h,checksum in payload.items():
            for con in cons:
                row=con.execute('SELECT payload FROM pockets WHERE sha=?',(h,)).fetchone()
                if row:break
            check(row and hashlib.sha256(row[0]).hexdigest()==checksum,'payload')
    finally:
        for con in cons:con.close()
    return payload

def audit():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    c=boundary_tests()
    fixed(START,W_SHA)
    fixed(EMA,INTER_SHA)
    data=panels()
    payload=payloads()
    assets()
    import torch
    def target(k):
        return '.rad_func.10.' in k or k.endswith('distance_encoders.inter_fragments.bessel_fn.bessel_weights')
    def raw(t):return t.contiguous().numpy().tobytes()
    first,second=[torch.load(p,map_location='cpu',weights_only=False)['model'] for p in (START,EMA)]
    keys={k for k in first if not target(k)}
    check(len(keys)==3205 and keys<=second.keys(),'frozen keys')
    initial={k:hashlib.sha256(raw(first[k])).hexdigest() for k in keys}
    check(initial==read(M31/'FROZEN_SHA256.json'),'frozen manifest')
    changed=[k for k in keys if first[k].dtype!=second[k].dtype or first[k].shape!=second[k].shape or raw(first[k])!=raw(second[k])]
    check(not changed,'frozen tensor change')
    constants={k:hashlib.sha256(raw(t)).hexdigest() for k,t in second.items() if not target(k) and k not in keys}
    check(len(constants)==4 and sum(map(target,second))==41,'target / constant buffers')
    out=dict(canaries=c,training_steps=0,reselection=False,fp32=True,autocast=False,tf32=False,deterministic=True,
        b1_sha256=W_SHA,m31_sha256=INTER_SHA,frozen_original=len(keys),frozen_changed=len(changed),
        frozen_manifest=digest(initial),new_constant_buffers=constants,pocket_payloads_verified=len(payload),
        panels=dict(zip(FILES,read(B/'ASSETS.json')['panels'])),slots=len(data),inputs={str(p.relative_to(V6)):h for p,h in PINS.items()})
    write(TMP/'preflight.json',out)
    status('INPUT_PASS',frozen_changed=0,canaries=c,pockets=len(payload))
if __name__=='__main__':audit()
