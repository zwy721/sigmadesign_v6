"""Component-level train and model-selection exposure. No developer-test payloads."""
from split4 import *
from functools import lru_cache
import numpy as np
FIX=V/'experiments/2026-12/12/library_label_fix/runs'
ROUTE=V/'experiments/2026-12/13/connection_training_route/runs'
def load_table(part):
    with gzip.open(R/(part+'.csv.gz'),'rt') as f:return list(csv.DictReader(f))
def run():
    assert sha(R/'TEST_REFERENCES.json')==read('POCKET_SPLIT_AUDIT.json')['digests']['TEST_REFERENCES.json']
    test=read('TEST_REFERENCES.json')
    with gzip.open(L/'library/parents.jsonl.gz') as f:
        allpar={x['graph_id']:x['canonical'] for x in map(json.loads,f)}
    with (T/'pairs.csv').open() as f:
        pair={int(x['id']):(int(x['graph']),x['pocket_sha256']) for x in csv.DictReader(f)}
    @lru_cache(None)
    def identity(g):
        sm=allpar[g];ik,sc=ids(sm)
        return dict(parent=tagged(sm),scaffold=tagged(sc),inchi14=ik)
    def group(index,lookup):
        o={k:set() for k in ('pocket','parent','scaffold','inchi14')}
        for i in index:
            g,h=lookup[i]
            if h:o['pocket'].add(h)
            for a,b in identity(g).items():o[a].add(b)
        return o
    def proposer(xs):
        return {k:{r['identity' if k=='parent' else k] for r in xs} for k in ('pocket','parent','scaffold','inchi14')}
    def geom(xs):
        return {k:{r[k] for r in xs} for k in ('scaffold','inchi14')}
    def statuses(x,domain=None,ge=False,complete=True):
        y={}
        for k in ('pocket','parent','scaffold','inchi14'):
            if ge and k=='pocket':y[k]='not_applicable';continue
            if domain is None:y[k]='unknown';continue
            if ge and k=='parent':
                y[k]='unknown' if x['inchi14'] in domain['inchi14'] else 'clean'
                continue
            value=x['identity' if k=='parent' else k]
            y[k]='exposed' if value in domain[k] else 'clean' if complete else 'unknown'
        return y
    # C0 actual draws from all three stages, plus identifiable historical dev use.
    logs=read(ROUTE/'LINEAGE.json')['stages']
    ix=set();trace={}
    for phase in ('original','template','edge'):
        stage=logs[phase];seen=[]
        for name,h in stage['logs'].items():
            path=V/name
            assert sha(path)==h
            with path.open() as f:
                for x in map(json.loads,f):
                    if x.get('updated',True):seen.extend(x.get('inputs',x)['ids'])
        assert len(seen)==stage['visits']
        ix.update(seen)
        trace[phase]=dict(visits=len(seen),unique=len(set(seen)),sha=digest(seen))
    meta=reader.connect(FIX,'frames')
    hashes=dict(meta.execute('select id,psha from frames'))
    meta.close()
    ledger=L/'replay_inputs/library_r1/pairs.jsonl.gz'
    with gzip.open(ledger) as f:lookup={r['pair_id']:(r['graph_id'],hashes.get(r['pair_id'])) for r in map(json.loads,f)}
    assert all(lookup[i]==v for i,v in pair.items())
    c0=group(ix,lookup)
    missing=sum(not lookup[i][1] for i in ix)
    cfg=read(LINK/'CONFIG.json')
    cd=reader.connect(B,'cd_linker_bare');ge=reader.connect(B,'geom_linker')
    cx=reader.sample_index(cd,'train');gx=reader.sample_index(ge,'train')
    assert [x[0] for x in reader.sample_index(cd,'val')]==cfg['validation_ids']['c']
    w=np.array([x[3] for x in gx]);cdf=np.cumsum(w)/w.sum()
    sampled=defaultdict(set)
    for phase,name,last in ((1,'v6_2c_linker_c1',21000),(2,'v6_2d_linker_c1b',16000)):
        rng=np.random.default_rng(20261217+phase)
        k=0 if phase==1 else 7
        drops=0
        with (CACHE/name/'training.jsonl').open() as f:
            for step in range(1,last+1):
                v=json.loads(next(f));ii=rng.integers(len(cx),size=k)
                drops+=int((rng.random(k)<.05).sum())
                assert (v['step'],v['stage'],v['cd_drops'])==(step,phase,drops)
                sampled['cd'].update(cx[j][0] for j in ii)
                sampled['ge'].update(gx[j][0] for j in np.searchsorted(cdf,rng.random(8-k)))
                rng.random(8);rng.random(8)
        trace[name]=dict(through_step=last,matched_cumulative_drops=drops)
    with (ARM/'train_A.jsonl').open() as f:
        for step,row in enumerate(map(json.loads,f),1):
            assert step==row['step']
            sampled['arm'].update(row['ids'])
    assert step==20000
    assert sha(B/'cd_coverage.csv')=='02651624591d31cfb7d5e60d41be2745e2b14e08d92ec4a63b0d9b3cde66818e'
    with (B/'cd_coverage.csv').open() as f:
        deco_val={int(x['id']) for x in csv.DictReader(f) if x['split']=='val' and int(x['deco'])}
    def ge_meta(part,selection):
        for i in sorted(selection):
            t=reader.get_example(ge,part,int(i))
            yield dict(scaffold=tagged(t['murcko']),inchi14=t['inchi14'])
    gtrain=geom(ge_meta('train',sampled['ge']))
    gval=geom(ge_meta('val',cfg['validation_ids']['g']))
    cd.close();ge.close()
    pools={'SigmaDock_train':None,'SigmaDock_selection':None,'C0_train':c0,'C0_selection':None,
      'C1b_CD_train':group(sampled['cd'],pair),'C1b_GEOM_train':gtrain,
      'C1b_CD_selection':group(cfg['validation_ids']['c'],pair),'C1b_GEOM_selection':gval,
      'Deco_ArmA_train':group(sampled['arm'],pair),'Deco_ArmA_selection':group(deco_val,pair),
      'Proposer_CD_train':proposer(load_table('train')),'Proposer_GEOM_train':geom(load_table('geom_train_tokens')),
      'Proposer_CD_selection':proposer(load_table('val_select')),'Proposer_GEOM_selection':geom(load_table('geom_val_tokens')),
      'template_CD_candidate_inventory':group(pair,pair),'template_CD_donors':None,'template_GEOM_donors':None,'preexisting_protocol_selection':None}
    audited=[]
    for x in test:
        rows={k:statuses(x,d,'GEOM' in k,not (k=='C0_train' and missing)) for k,d in pools.items()}
        ok=all(v in ('clean','not_applicable') for obj in rows.values() for v in obj.values())
        assert rows['Proposer_CD_train']['pocket']=='clean'
        audited.append(dict(pocket=x['pocket'],reference_id=x['id'],components=rows,strict=ok))
    summary={k:{dim:Counter(row['components'][k][dim] for row in audited) for dim in ('pocket','parent','inchi14','scaffold')} for k in pools}
    strict=[v['pocket'] for v in audited if v['strict']]
    doc=dict(test_pockets=len(test),strict_pockets=strict,strict_n=len(strict),strict_metrics=None,
             definitions='Parent = sealed canonical stereo. GEOM InChIKey14 misses prove no exact match, hits alone do not prove exact stereo match. Selection covers known evaluation pools. Draws count even when pocket dropped.',
             limitations=['SigmaDock train/selection and complete C0 model-selection lists not certified. Unknown is never clean.',
                 'Vocabulary/port library derives from release and v6-2a + v6-2b training-only expansion. CD source coverage is the upstream train + val candidate inventory, not proof that every row contributed a template. Full donor provenance not established.',
                 'Hybrid and fixed sampler were chosen in an earlier project context. No match-level historical selection roster assumed.',
                 'Target identity is not determined by hash. Test-dev is a proposer pocket holdout, not a full-pipeline blind panel.'],
             logs=trace,C0_missing_pocket_ids=missing,visits_unique={k:len(v) for k,v in sampled.items()},
             summary=summary,per_pocket=audited)
    write('EXPOSURE_AUDIT.json',doc)
    print('strict',len(strict),'pocket statuses',{k:s['pocket'] for k,s in summary.items()})
if __name__=='__main__':execute('0-exposure',run)
