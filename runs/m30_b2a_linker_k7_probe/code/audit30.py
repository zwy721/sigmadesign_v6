"""Pinned CPU preflight. Empty admission is a stop, never an implicit wildcard."""
from safety import *
from collections import Counter
from contextlib import closing
import pickle,zlib
CARD='GPU-3a00b74a-9865-9d79-6e45-554eee70f6bb'
ROWS='55484e458ebced9d5dff33b95fc45fe1a003889bc7b694c3e632a633e55b48ca'
GEOM_DIGEST='cf1cbb66a638b4860a516671fb74850e6ccf787fe6c4c8d29e9c04efe880bd05'
K=GEOM/'geom_linker.sqlite'
C=GEOM/'cd_linker_bare.sqlite'
PINS={
 START:W_SHA,M29/'.work/rows.json':ROWS,
 M29/'DECISION_LOCK.json':'60bddefe4556c4fd61776f40dbfb96856df00ede956e612fa0f5ed812fab9e8e',
 M29/'SPLIT_AUDIT.json':'bfa22d8c00e44513d183dbfa4db940858ce1ced72f5b11b6e59cedc8be968fda',
 M29/'DATA_INVENTORY.json':'667b1b29ee62583c1d21f72265af8cbddd0a9f33a6a11cdd1072a7ff66e10bea',
 M29/'BARE_AUDIT.json':'2492769fc76a6be1c2c37e470205769cb009e3c5c0165371d2dc09cede03df28',
 M29/'code/safety.py':'dc0c65ad83e8fc552f7d3ff0a68f92209e1118d9d84c64b2652f109e74059bad',
 M29/'code/b1.py':'4663a134873eba1b9b13b1b06f3996b3571c4f649a1dd2be0278035d860f8f4a',
 M29/'code/validation.py':'f324ce8efc670285871cdc43f220319a7d23659696ff38105e053272f133b0d3',
 M29/'code/pool.py':'0923360306c3ee5ccc964c3abd911aab976d645411c78261970f38ab7ebac38d',
 M29/'.work/pb.json':'14aa410eb97fd9e5f7df6baf63c21baa56f9f9e46a44def88dcb466e3dbcbf79',
 A/'tmp/deny.json':'f961986a2f85b70fa7a5d0bb9d3583bbe786ee56311832908fcab7620d5d21b5',
 M28/'task1b/ASSETS.json':'fd7844cb240578435e8d096767999bfb91aded1bee06dd28db20005cffeb73e7',
 C:'39e14d50dde38dc4e5f0b88389ea5892556ddff095e54489d8de9af7cc0d77df',
 K:'1997d7878ae25e67be603fcdfeec5e01d32df39937d7a9902c6fee2e29948adb'}
def inventory(ns):
    c=Counter(map(int,ns))
    check(all(1<=v<=10 for v in c),'k range')
    return {f'{i}-{j}':sum(c[k] for k in range(i,j+1)) for i,j in [(1,3),(4,6),(7,10)]}|dict(total=sum(c.values()))
def domains(rows):
    return dict(inchi14={r['inchi14'] for r in rows},pdb4={r[k] for r in rows for k in ('pdb','lig_pdb') if k in r},
                pocket={r['pocket'] for r in rows if 'pocket' in r})
def pinned():
    check(os.environ['CUDA_VISIBLE_DEVICES']=='' and not 'torch' in sys.modules,'cpu only')
    for f,h in PINS.items():fixed(f,h)
    a,b=read(M29/'SPLIT_AUDIT.json'),read(M29/'DECISION_LOCK.json')
    check(b['step']==5000 and b['file']==START.name and b['sha256']==W_SHA and abs(b['V1']['linker']-8.659137)<1e-4,'start lock')
    check(a['passed'] and a['rows_sha']==ROWS and not any(any(x.values()) for x in a['overlap'].values()),'split')
    check(not any(read(M29/'BARE_AUDIT.json')['overlap'].values()),'bare species leakage')
    check(read(M29/'DATA_INVENTORY.json')['PB428']['blacklist_sha256']==PINS[M29/'.work/pb.json'],'PB hash')
    parent=read(M28/'task1b/ASSETS.json')
    check(a['exclusion_digest']==parent['seal'] and not any(any(x.values()) for x in parent['subset_overlap'].values()),'seal')
    for n,h in zip(['DEV90_STANDARD.json','DEV_K7_10_PANEL.json'],parent['panels'],strict=True):fixed(M28/'task1b'/n,h)
    geom=read(M29/'.work/geom.json')
    check(a['geom_digest']==digest(geom)==GEOM_DIGEST,'GEOM digest')
    check(boundary_tests()==6,'canaries')
    for probe in ('published_test','test_original_protected','crossdocked_published_split'):
        try:sys.audit('open',str(TMP/probe/'canary'),'r',os.O_RDONLY)
        except Stop:continue
        raise Stop('sealed-path probe failed')
    pin('INPUT_LOCK.json',{str(f):h for f,h in PINS.items()}|{str(M29/'.work/geom.json'):sha(M29/'.work/geom.json')})
    return geom
def splits():
    sets=roster()
    pb=read(M29/'.work/pb.json')
    deny=set(read(A/'tmp/deny.json')['inchi14'])
    check(len({r['id'] for r in pb})==428 and len(deny)==96,'blacklist size')
    # Only metadata for exclusion tests, never open the development outcomes.
    d2=read(M28/'task1b/DEV_K7_10_PANEL.json')['slots']
    check(len({r['pocket'] for r in d2})==30,'D2 panel')
    with closing(db(C)) as cd:
        for key in ['train','val_select']:
            for row in sets[key]:
                q=cd.execute('select n from examples where split=? and id=?',(row['original'],int(row['id']))).fetchone()
                check(q==(int(row['n']),),'k mismatch')
        hold=[]
        for r in d2[:30]:
            q=cd.execute("select payload from examples where split='val' and id=?",(int(r['id']),)).fetchone()
            x=pickle.loads(zlib.decompress(q[0]))
            check(x['pocket_sha256']==r['pocket'] and x['n']==len(r['bag']),'D2 exclusion key')
            hold.append(dict(pocket=r['pocket'],pdb=r['pdb'],inchi14=x['inchi14']))
    keys={k:domains(v) for k,v in dict(**sets,PB428=pb,D2=hold).items()}
    keys['seal']=dict(inchi14=deny)
    overlap={n:{k:len(s&keys['train'][k]) for k,s in v.items()} for n,v in keys.items() if n!='train'}
    check(not any(any(x.values()) for x in overlap.values()),'train leak')
    check(not keys['val_select']['pocket']&(keys['D2']['pocket']|keys['test_dev']['pocket']),'VL overlap')
    return sets,{k:x['inchi14'] for k,x in keys.items() if k!='train'},overlap
def prepare_validation(v):
    high=[r for r in v if int(r['n'])>=7]
    check(len(high)==310,'high-k count')
    vl2=sorted(high,key=lambda x:digest([642011,x['original'],x['id']]))[:128]
    def key(r):return dict(id=int(r['id']),split=r['original'],k=int(r['n']),pocket=r['pocket'])
    pin('VL1_IDS.json',dict(rows=list(map(key,v[:128])),batch=2,seed='742020 + even row index, reset torch to seed + 1'))
    pin('VL2_IDS.json',dict(rows=list(map(key,vl2)),pool=len(high),indices=[4,6,8,10,14],selection='ascending digest([642011,split,id])'))
def dependencies():
    fixed(M29/'INPUT_LOCK.json','0d0e0718711b3b30160530e5b5cf3a1c35c4e4261a68952982790a3166b975f8')
    deps=read(M29/'INPUT_LOCK.json')
    files=[TRAIN_DB,V6/'runs/v6_1_decoration/additional_pockets.sqlite',A/'core_static.npz',GEOM/'bodies_bare_geom_union.pt']
    for p in files:fixed(p,deps[str(p)])
    assets()
    pin('DEPENDENCIES.json',{str(p):deps[str(p)] for p in files})
def audit():
    check(pinned()==[],'unexpected inherited pool')
    dependencies()
    sets,forbid,cross=splits()
    prepare_validation(sets['val_select'])
    if (R/'SPLIT_AUDIT.json').exists():
        verify();return
    ids=[];excluded=[];keys=set();before=set()
    with closing(db(K)) as g:
        for i,n,raw in g.execute("select id,n,payload from examples where split='train' and n between 1 and 10 order by id"):
            x=pickle.loads(zlib.decompress(raw))
            ik=x['inchi14']
            check(len(ik)==14 and x['split']=='train' and x['id']==i and not x['pocket_sha256'] and not x['quarantined']
                  and len(x['keys'])==x['n']==n and 2<=n<=10,'GEOM identity')
            before.add(ik)
            hits=[j for j,v in forbid.items() if ik in v]
            if hits:excluded.append(dict(id=i,reason=hits));continue
            ids.append([i,n]);keys.add(ik)
    post={k:len(keys&v) for k,v in forbid.items()}
    check(not any(post.values()) and len(ids)>0 and len(ids)+len(excluded)==137048,'GEOM audit')
    pin(TMP/'geom.json',[i for i,n in ids]);pin(TMP/'geom_k.json',ids)
    inv=dict(cd_linker_bare_train=inventory(r['n'] for r in sets['train']),
        geom_linker_admitted=inventory(n for i,n in ids),val_select=inventory(r['n'] for r in sets['val_select']))
    pin('DATA_INVENTORY.json',inv)
    pin('SPLIT_AUDIT.json',dict(passed=True,source='authorized M30 rebuild, geom_linker train k<=10, no new CD rows',
        train_overlap=cross,inherited_geom_digest=GEOM_DIGEST,inherited_count=0,inherited_intersection={k:0 for k in forbid},
        geom_input=137048,geom_admitted=len(ids),geom_before={k:len(before&v) for k,v in forbid.items()},geom_after=post,
        excluded=excluded,canaries=6,extra_seal_probes=3,official_access=False,deny_key_count=len(forbid['seal']),
        PB428_keys=len(forbid['PB428']),geom_digest=digest([i for i,n in ids]),geom_sha=sha(TMP/'geom_k.json'),
        rows_sha=ROWS,VL1=sha(R/'VL1_IDS.json'),VL2=sha(R/'VL2_IDS.json')))
    verify()
    print('CPU PASS',inv,flush=True)
def verify():
    q=read('SPLIT_AUDIT.json')
    check(q['passed'] and q['geom_admitted'] and not any(q['geom_after'].values()) and
        q['geom_digest']==digest(read(TMP/'geom.json')) and boundary_tests()==6,'pool')
    fixed(TMP/'geom_k.json',q['geom_sha'])
    for k in ['VL1','VL2']:fixed(R/(k+'_IDS.json'),q[k])
    fixed(START,W_SHA)
if __name__=='__main__':audit()
