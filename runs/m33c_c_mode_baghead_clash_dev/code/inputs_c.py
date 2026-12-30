"""Project D1 identifiers only and admit D2/30 solely for the rescue test."""
from safety import *
from collections import Counter

PINS={
    B/'ASSETS.json':'fd7844cb240578435e8d096767999bfb91aded1bee06dd28db20005cffeb73e7',
    B/'BOXES.json':'2111af69c695fcaadf6f8a7899298c0df77940d0e4b6ebca6d605dce68beae5f',
    B/'SCORING_PROTOCOL.json':'1627abdb3f373833554c54af71ba75eec301ebc888e582a6c0f1dfd5c7150dac',
    M29/'code/b1.py':'4663a134873eba1b9b13b1b06f3996b3571c4f649a1dd2be0278035d860f8f4a',
    M25/'code/empty_sites.py':'56a9c1a3ff17aa6ffd3c2aeb30d4e1b9af3b8681c1958a4b569e6dd1bce485b5',
    H/'code/sampler.py':'90e36ea260b5fca7bc38ca1600e5798a1ea3140bd856ab681da55fa5f4206b38',
    H/'code/geometry.py':'7bc6871a717e15ca9bcda8548fae71445b914c271af61e943690ba6b09cc71f1',
    Path(os.environ['S'])/'code/force6.py':'7ab52eb0bad3e57419d297078f7b68c90a2591c62c9acc8e213ef1ffea16898f'
}
import mmap,re
PINS.update({
    M25/'code/model_m2.py':'e9da0115f54f9b4a3a8da673d523a419b11e8de10f1322fbd7e403afb6b0b489',
    M25/'code/cone.py':'2eaf3822abd4a60483ad655dc2f6e0849bb2cb903f2add178d2eaed22c8dbb98',
    H/'code/dataset.py':'6d05c589b0dd9cf5f1467ef117a7625d5a9c3ebedc7a9e96e26e299f4818030a',
    H/'code/unified_model.py':'9269b041c343ff7dffa3fc7d5f70245ef96253a5764bee10fd7ac2bee5679515',
    A/'core_static.npz':'a6772ac95667dfa4a4341c8d62b405d1b3cbe21d8a69d366493c748aee7ec499',
    B/'REPLAY.json':'60fb7237b665c88b96f8717065660778ac269cad1d9bba287d4f5600dc847301',
    M33/'code/mechanisms.py':'fa15080f7872b45d64f12140721ac14994a1c79e3d750c0b3a940d1000856f5a'
})
ARMS=['C_M25_Base','C_B1_Base','C_B1_SplitHopW_DecorIntra','C_B1_M25BagHead_SplitHopW_DecorIntra','C_M25Proposal_B1_SplitHopW_DecorIntra']
HIST_SHA='9a3f4f558f70a4e1dc1a0e2265aafed48b3f8873085a139b7e69768f31fca9d5'
TRAIN_SHA='aff161d6a2e6d2eee593f8e0b038af7dc4c6668fd13418db3f151876a089698c'
def projected():
    # Match only these three adjacent fields of each D1 header. Never decode the R1 arrays.
    with (B/'DEV90_STANDARD.json').open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buf:
        data=[dict(slot=int(i),pocket=h.decode(),seed=int(s)) for i,h,s in re.findall(
            rb'"slot": (\d+),\s+"pocket": "([0-9a-f]{64})",\s+"seed": (\d+),',buf)]
    hs={r['pocket'] for r in data}
    check(len(hs)==30 and len({r['slot'] for r in data})==90 and
        Counter((r['pocket'],r['seed']) for r in data)==Counter(itertools.product(hs,DEV_SEEDS)),'pairs')
    with (B/'DEV_K7_10_PANEL.json').open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buf:
        match=re.search(rb'\{[^{}]*?"slot": 30\s*\}',buf)
        test=json.loads(match.group())
    check(test['slot']==30 and test['panel']=='D2' and test['pocket'] not in hs,'separate rescue test')
    return data,{k:test[k] for k in ['slot','pocket','seed','bag']}
def panels():
    rows=read(TMP/'panel.json')
    check(digest(rows)==read(TMP/'input.json')['projected_sha'],'projected panel')
    return rows
def folder(r,a):return TMP/'slots'/str(a)/str(r['slot'])
def prop(r,a):return TMP/'proposals'/str(a)/f"{r['slot']}.json"
def payloads(hs):
    doc=read(B/'ASSETS.json')['pocket_payload_sha256']
    cons=[db(TRAIN_DB),db(EXTRA_DB)]
    try:
        for h in hs:
            for con in cons:
                row=con.execute('SELECT payload FROM pockets WHERE sha=?',(h,)).fetchone()
                if row:break
            check(row and hashlib.sha256(row[0]).hexdigest()==doc[h],'pocket payload')
    finally:
        for con in cons:con.close()
    return {h:doc[h] for h in sorted(hs)}
def archive():
    fixed(HISTORY,HIST_SHA)
    lookup={(r['pocket'],r['seed']):r for r in read(HISTORY) if r['mode']=='A3' and r['gate']=='D2'}
    match={r['slot']:r for r in read(B/'REPLAY.json')}
    check(len(lookup)==len(match)==90,'m28 archive')
    out={}
    for r in panels():
        x=lookup[r['pocket'],r['seed']]
        old=match[r['slot']]
        check(old['archive_slot']==x['slot'] and old['archive_terminal']==x['terminal'] and old['archive_byte_parity'],'m28 replay link')
        out[r['slot']]=x
    return out
def audit():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU gate')
    for p,h in PINS.items():fixed(p,h)
    fixed(START,W_SHA)
    fixed(EMA,M_SHA)
    fixed(GEOM/'bodies_bare_geom_union.pt','86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05')
    cfg=read(B/'ASSETS.json')
    check(not any(cfg['subset_overlap']['test_dev'].values()),'dev separation')
    for name,h in zip(['DEV90_STANDARD.json','DEV_K7_10_PANEL.json'],cfg['panels'],strict=True):fixed(B/name,h)
    data,test=projected()
    hs={r['pocket'] for r in data}
    check(hs<=set(read(B/'BOXES.json')),'boxes')
    ph=payloads(hs)
    payloads([test['pocket']])
    assets()
    write(TMP/'panel.json',data)
    write(TMP/'test.json',test)
    write(TMP/'input.json',dict(training_steps=0,reselection=False,canaries=boundary_tests(),threshold=.79,
        seed_list=DEV_SEEDS,b1=W_SHA,m25=M_SHA,projected_sha=digest(data),panels_sha256=cfg['panels'],
        panel_fields=['slot','pocket','seed'],R1_bag_decoded=False,pockets=len(hs),slots=90,
        rescue_test_sha=digest(test),pocket_payloads=digest(ph),deterministic=True,precision='FP32',tf32=False,
        autocast=False,dependencies={str(p.relative_to(V6)):v for p,v in PINS.items()}))
    status('INPUT_PASS',canaries=6,slots=90,pockets=30)
if __name__=='__main__':audit()
