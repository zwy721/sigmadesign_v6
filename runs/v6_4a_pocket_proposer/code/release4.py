"""After sealing, an independent CPU reader projects each authorized example to core identities only."""
from base4 import *
import reader,csv,gzip
def sealed():
    assert (R/'FINAL_SELECTION.sha256').read_text()==sha(R/'FINAL_SELECTION.json')+'  FINAL_SELECTION.json\n'
    doc=read('FINAL_SELECTION.json')
    for name,value in doc['sources'].items():assert sha(R/name)==value,name
    assert doc['task_count']==360 and doc['seeds']==[14317,28109,46703]
    plan=read('TEST_REFERENCES.json')
    assert len(plan)==len({r['pocket'] for r in plan})==30
    return doc,plan
def release():
    s,plan=sealed()
    assert (R/'logs/cache_test.exit').read_text().strip()=='0'
    assert not (R/'PROPOSALS.jsonl').exists()
    donors=read('test_dev_DONORS.json')
    assert read('CACHE_test_dev.json')['splits']['test_dev']['donor_sha']==sha(R/'test_dev_DONORS.json')
    assert set(donors)=={r['pocket'] for r in plan}
    assert all(h!=d and d in donors for h,d in donors.items())
    with gzip.open(R/'vocabulary.csv.gz','rt') as f:vocab={r['key']:(int(r['id']),int(r['rank'])) for r in csv.DictReader(f)}
    assert len(vocab)==2183
    assert sha(B/'cd_linker_bare.sqlite')==PINS[B/'cd_linker_bare.sqlite']
    db=reader.connect(B,'cd_linker_bare')
    multiset={}
    for r in plan:
        row=reader.get_example(db,r['original'],int(r['id']))
        h=r['pocket']
        assert row['pocket_sha256']==h and row['parent']==int(r['parent']) and row['inchi14']==r['inchi14']
        assert len(row['keys'])==int(r['n']) and not row['quarantined']
        multiset[h]=[vocab[k][0] for k in sorted(row['keys'],key=lambda k:vocab[k][1])]
        del row
    db.close()
    write('REFERENCE_BAGS.json',multiset)
    jobs=[dict(pocket=r['pocket'],seed=sd,method=m) for r in plan for sd in s['seeds'] for m in s['sampler']['groups']]
    assert len(jobs)==360
    write('TEST_TASKS.json',dict(slots=jobs,donors=sha(R/'test_dev_DONORS.json'),bags=sha(R/'REFERENCE_BAGS.json'),
        test_cache=sha(R/'CACHE_test_dev.json'),final=sha(R/'FINAL_SELECTION.json'),reference_payload='tokens only'))
    state('4','已锁定 30 个目标的 Donor 与 360 个任务，参考袋仅传递已排序的核身份')
if __name__=='__main__':execute('4-release',release)
