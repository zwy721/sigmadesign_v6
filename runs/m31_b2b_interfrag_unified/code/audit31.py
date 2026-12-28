from safety import *
import math
CARD='GPU-3a00b74a-9865-9d79-6e45-554eee70f6bb'
ROWS='55484e458ebced9d5dff33b95fc45fe1a003889bc7b694c3e632a633e55b48ca'
B=M28/'task1b'
C=GEOM/'cd_linker_bare.sqlite'
VHASH='53cac791a1b46fa1ca2f26de6b9a2ca2bb379e6cc8fcf914478052fd70118f81'
def manifest(root,p):
    d={line.split()[1]:line.split()[0] for line in (root/'ARTIFACTS.sha256').read_text().splitlines()}
    fixed(root/p,d[p])
def pb_panel():
    manifest(M28,'task1a/PROTOCOL.json')
    cfg=read(M28/'task1a/PROTOCOL.json')
    ids=cfg['ids']
    check(len(set(ids))==len(ids)==30,'PB panel')
    fixed(M28/'.work/A_assets.json',cfg['sha'])
    PB_IDS.update(ids)
    return ids,read(M28/'.work/A_assets.json')
def verify():
    check(boundary_tests()==6,'canary')
    fixed(START,W_SHA)
    fixed(M29/'.work/rows.json',ROWS)
    fixed(M30/'VL2_IDS.json',VHASH)
    for f in ['DECISION_LOCK.json','SPLIT_AUDIT.json','BARE_AUDIT.json','code/b1.py','INPUT_LOCK.json']:manifest(M29,f)
    d=read(M29/'DECISION_LOCK.json')
    check(d['step']==5000 and d['sha256']==W_SHA and d['file']==START.name,'decision')
    a=read(M29/'SPLIT_AUDIT.json')
    check(a['rows_sha']==ROWS and a['passed'] and not any(any(v.values()) for v in a['overlap'].values()) and
          not any(read(M29/'BARE_AUDIT.json')['overlap'].values()),'split audit')
    manifest(M28,'task1b/ASSETS.json')
    panels=read(B/'ASSETS.json')
    for p,h in zip(['DEV90_STANDARD.json','DEV_K7_10_PANEL.json'],panels['panels'],strict=True):fixed(B/p,h)
    check(a['exclusion_digest']==panels['seal'],'seal')
    pb_panel()
def audit():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules,'cpu')
    verify()
    assets()
    deps=read(M29/'INPUT_LOCK.json')
    hashes={}
    for p in [C,TRAIN_DB,V6/'runs/v6_1_decoration/additional_pockets.sqlite',GEOM/'bodies_bare_geom_union.pt',A/'core_static.npz']:
        fixed(p,deps[str(p)]);hashes[str(p)]=deps[str(p)]
    pin('INPUT_LOCK.json',dict(hashes,checkpoint=W_SHA,rows=ROWS,vl2=VHASH))
    r=read(M29/'.work/rows.json')
    count={k:len(v) for k,v in r.items()}
    check(count==dict(train=27784,full=31565,val_select=3443,val_full=32,growth=30,test_dev=30),'roster')
    pin('SPLIT_AUDIT.json',dict(passed=True,canaries=6,official_access=False,PB30_only=True,counts=count,
        overlap=read(M29/'SPLIT_AUDIT.json')['overlap'],bare=read(M29/'BARE_AUDIT.json')['overlap'],rows_sha=ROWS,
        validation_excludes_test_dev=True,gate_only='D2 input and PB30 input with no accuracy computation'))
    pin('VL2_IDS.json',read(M30/'VL2_IDS.json'))
    import random
    masks=[]
    for i,row in enumerate(r['val_full']):
        n=row['k']-1
        hidden=sorted(random.Random(642011+i).sample(range(n),(n+1)//2))
        masks.append(dict(index=i,id=row['id'],n=n,hidden=hidden))
    pin('V2_PARTIAL_MASK.json',masks)
    status('CPU_PASS',counts=count)
if __name__=='__main__':audit()
