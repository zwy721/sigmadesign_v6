"""Recalculate denominators and expansion from the published sample ledger, offline."""
import ast,csv,json,math,random,hashlib,sys
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parents[1]
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with (P/p).open(newline='') as f:result=list(csv.DictReader(f))
    assert result and all(None not in r and None not in r.values() for r in result)
    return result
def load(p):return json.loads((P/p).read_text())
def verify():
    if not __debug__:raise RuntimeError('Enable assertions')
    d=load('PROBE_5000.json');s=load('SOURCE_SCHEMA.json')
    assert list(sorted(s['schemas']))==['train','val'] and not s['test_deserialized']
    assert s['files']['test']['access']=='bytes for SHA256 only'
    for k in ('train','val'):
        g=s['schemas'][k];c=g['conformer_count_histogram']
        assert sum(c.values())==g['molecules'] and sum(int(k)*v for k,v in c.items())==g['conformer_entries']
    indices=list(map(int,(P/'train_indices.txt').read_text().splitlines()))
    assert hashfile(P/'train_indices.txt')==s['sampling']['index_sha256']
    assert indices==sorted(random.Random(s['sampling']['seed']).sample(range(s['schemas']['train']['molecules']),5000))
    a=rows('molecule_audit.csv')
    assert indices==[int(t['train_index']) for t in a]
    assert not d['throughput']['cuda_initialized'] and d['throughput']['cuda_visible_devices']==''
    for r in a:
        assert int(r['clean'])==int(r['connected']=='1' and r['elements']=='1' and 8<=int(r['heavy'])<=50 and not r['overlap'])
    x=[r for r in a if r['clean']=='1']
    assert d['funnel1']['passed']['n']==len(x)
    b=[r for r in x if r['read_ok']=='1']
    assert d['funnel2']['read_observation_clean']['n']==len(b)
    ok=[r for r in b if r['deco']=='usable']
    assert len(ok)==d['funnel2']['geom_deco']['n']
    assert all(t['roundtrip']=='1' and int(t['active_sites'])>0 for t in ok)
    for k,v in d['funnel2']['frequency'].items():
        assert sum(int(r[k[1:]] or 0) for r in a)==v['raw_observed']
        assert sum(int(r[k[1:]]) for r in ok)==v['clean_usable']
        assert math.isclose(v['projected_train'],v['clean_usable']*d['train_rows']/len(a))
    def gaps(r):return list(map(int,r['missing_ranks'].split('|'))) if r['missing_ranks'] else []
    for r in b:
        assert bool(gaps(r))==(r['all_hit']=='0')
    m=[r for r in b if int(r['N'])>=2]
    for name,sub in [('multi',m),('all',b)]:
        count=sum(int(t['N']) for t in sub)
        stats=d['funnel3'][name]
        assert count==stats['fragments']
        assert count-sum(len(gaps(t)) for t in sub)==stats['hits']['n']
        by_reason=Counter(v for t in sub for v in t['missing_reasons'].split('|') if v)
        assert all(by_reason[k]==v for k,v in stats['failures'].items())
        for v in d['expansion']['curve']:
            assert sum(all(0<i<=v['requested'] for i in gaps(r)) for r in sub)==v[name]['n']
    ranks=Counter(i for r in b for i in gaps(r) if i)
    assert len(ranks)==d['expansion']['distinct']
    top=rows('missing_cores_top200.csv')
    assert len(top)==min(200,len(ranks))
    assert all(int(t['rank'])==j and int(t['fragment_count'])==ranks[j] for j,t in enumerate(top,1))
    assert sum(t['matches_any'] for t in d['expansion']['official_13_top500']['records'])==d['expansion']['official_13_top500']['any_match']
    full=[r for r in m if r['all_hit']=='1']
    f=d['funnel4']
    assert all(r['double_checked']=='1' and int(r['tree'])<=int(r['pairs']) and math.isfinite(float(r['fit_max_A'])) for r in full)
    assert len(full)==f['n']==f['frozen_dp_comparisons']
    for label,col in [('true_pairs_available','pairs'),('true_tree_assignable','tree')]:
        assert sum(int(t[col]) for t in full)==f[label]['n']
    assert sum(float(t['fit_max_A'])<=.5 and int(t['tree']) and not int(t['reference_double_bonds']) for t in full)==f['fit_and_strict_tree']['n']
    assert sum(float(t['fit_max_A'])<=.5 for t in full)==f['fit_max_A_le_050']['n']
    assert sum(x['n'] for x in f['by_n'].values())==len(full)
    files=sorted(p for p in P.rglob('*') if p.is_file() and p.name!='ARTIFACTS.sha256'
                 and not {'tmp','__pycache__'}.intersection(p.relative_to(P).parts))
    for p in files:
        assert not p.is_symlink() and p.stat().st_size
        if p.suffix=='.py':ast.parse(p.read_text())
        if p.suffix=='.json':json.dumps(load(p),allow_nan=False)
    text=''.join(hashfile(p)+'  '+p.relative_to(P).as_posix()+'\n' for p in files)
    if '--seal' in sys.argv:(P/'ARTIFACTS.sha256').write_text(text)
    if (P/'ARTIFACTS.sha256').exists() and '--metrics-only' not in sys.argv:
        assert text==(P/'ARTIFACTS.sha256').read_text()
    print('OK',len(files),'files,',len(a),'sampled rows,',len(b),'clean partitions,',len(full),'DP comparisons')
if __name__=='__main__':verify()
