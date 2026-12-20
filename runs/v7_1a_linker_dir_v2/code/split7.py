"""CPU gate. Only split columns, no example payload or test structures."""
from base7 import *
import reader
def audit():
    import random
    pins={p:h for p,h in PINS.items() if p.name!='geom_linker.sqlite'}
    pins.update({T/'SPLIT_AUDIT.json':'609f7870b96e4885ae6202dd25682897b2efdbee50b921d4c8a59924fa4457e1',
        T/'parents.csv':'c4eab83cfaa6385448939f840d3cc279ab4989b19aef1cdccb8a4aa4bb77d300',
        T/'pairs.csv':'d30cd82b2d9576c344964a0a301ccd8ff116ab06f445e6c87a8f71fd1877f090',
        LINK/'CONFIG.json':'e861b31ab09e233fb145e9f1ecebeb6538c7582ba225de2e522f4f667daa5c0e'})
    for p,h in pins.items():require(sha(p)==h,'asset mismatch '+p.name)
    require(read(LINK/'CONFIG.json')['tau']['c']['tau_A']==TAU,'tau')
    write('INPUT_LOCK.json',{pathkey(p):h for p,h in pins.items()})
    old=historical(A,'POCKET_SPLIT_AUDIT.json')
    deny=read(T/'SPLIT_AUDIT.json')
    refs=historical(A,'TEST_REFERENCES.json')
    with gzip.open(locked(A,'test_dev.csv.gz'),'rt') as f:
        dev={int(x['id']):x for x in csv.DictReader(f)}
    require(len(dev)==len(refs)==len({x['pocket'] for x in refs})==30,'test size')
    with (T/'parents.csv').open() as f:
        parent={int(x['graph']):hashlib.sha256(x['canonical'].encode()).hexdigest() for x in csv.DictReader(f)}
    with (T/'pairs.csv').open() as f:
        pairs={int(x['id']):(int(x['graph']),x['pocket_sha256'],x['split']) for x in csv.DictReader(f)}
    db=reader.connect(B,'cd_linker_bare')
    raw={'train':{},'val':{}}
    for i,s,g,n in db.execute('SELECT id,split,parent,n FROM examples ORDER BY id'):
        a,h,part=pairs[i]
        require(a==g and len(h)==64 and part==('train' if s=='train' else 'val_unseen_parents'),'ID join')
        raw[s][i]=(g,parent[g],h,n)
    db.close()
    tr,va=raw.values()
    require([len(tr),len(va)]==[77279,5197] and tr.keys().isdisjoint(va),'source split')
    for r in refs:
        i=r['id']
        require(i in dev and i in va and va[i]==(r['parent'],r['identity'],r['pocket'],r['n']) and dev[i]['pocket']==r['pocket'],'test membership')
    test={i:va[i] for i in dev}
    def sets(rows):
        return dict(sample=set(rows),graph={x[0] for x in rows.values()},identity={x[1] for x in rows.values()},pocket={x[2] for x in rows.values()})
    ts,ds=map(sets,(tr,test))
    blocked=ds['pocket']|ts['pocket']
    val={i:x for i,x in va.items() if x[2] not in blocked and x[1] not in ds['identity'] and x[0] not in ds['graph']}
    parts=dict(train=tr,val_select=val,test_dev=test)
    stats={k:sets(v) for k,v in parts.items()}
    overlaps={a+'__'+b:{k:len(stats[a][k]&stats[b][k]) for k in ts} for a,b in itertools.combinations(stats,2)}
    # Exact same raw ID universe as v6-4a (sealed before any eligibility filtering).
    # A zero intersection on a superset is also zero on every selected subset.
    src={}
    for s,d in raw.items():
        z=sets(d)
        src[s]=dict(rows=len(d),identity=len(z['identity']),pocket=len(z['pocket']),ids_sha=digest(sorted(d.items())))
        require(len(d)==old['sources'][s]['rows'] and all(len(z[k])==old['sources'][s]['unique'][k] for k in ('pocket','identity')),'raw metadata')
    off={s:dict(graph=len(z['graph']&set(deny['excluded_test_graphs'])),
            **{k:old['official_overlap_before']['train' if s=='train' else 'val'][k] for k in ('pocket','identity')}) for s,z in stats.items()}
    passed=(deny['passed'] and deny['official_test']==old['exclusions']['pocket']==100 and
        old['exclusions']['identity']==deny['test_canonical_parents']==96 and len(val)>=512 and
        all(not any(v.values()) for v in [*overlaps.values(),*off.values()]))
    doc=dict(passed=passed,raw=src,counts={s:{k:len(x) for k,x in z.items()} for s,z in stats.items()},
        definition='graph ID and SHA256 of release canonical isomeric SMILES; pocket SHA256',paired_slots=90,
        removed_val=dict(total=len(va)-len(val),test_parent=sum(x[1] in ds['identity'] for x in va.values()),
            test_pocket=sum(x[2] in ds['pocket'] for x in va.values()),train_pocket=sum(x[2] in ts['pocket'] for x in va.values())),
        intersections=overlaps,official_upper_bounds=off,official_data_opened=False,
        exclusion_proof=dict(graph_ids=deny['excluded_test_graphs'],digest=old['exclusion_digest'],
            evidence='v6-1 excluded graph IDs plus v6-4a locked full split SHA/identity zero-intersection certificate, inherited by subsets. No direct read of the 100 pocket files or manifest.',
            audit_sha=sha(A/'POCKET_SPLIT_AUDIT.json'),prior_inchi14_overlap={s:v['inchi14'] for s,v in old['official_overlap_before'].items()}))
    write('SPLIT_AUDIT.json',doc)
    require(passed,'data leakage or incomplete exclusion proof')
    rng=random.Random(SEED)
    static=rng.sample(sorted(val),512)
    proxy=rng.sample([i for i,x in val.items() if 2<=x[3]<=10 and i not in static],128)
    groups=collections.defaultdict(list)
    for i,x in tr.items():
        if 2<=x[3]<=10:groups[x[1]].append(i)
    draw=[rng.choice(groups[g]) for g in rng.sample(sorted(groups),1000)]
    require(len({tr[i][0] for i in draw})==1000,'parent deduplication')
    ids=dict(static=static,proxy=proxy,dagger=draw)
    write('FIXED_IDS.json',ids)
    doc.update(fixed_ids_sha=sha(R/'FIXED_IDS.json'),selection_sha=digest(sorted(val)),static_proxy_overlap=0)
    write('SPLIT_AUDIT.json',doc)
    return parts
