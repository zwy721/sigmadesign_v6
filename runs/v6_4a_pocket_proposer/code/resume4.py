"""Single authorized resume of the atom-map false alarm. CPU, no feature extraction."""
from base4 import *
A=R/'incident_smoke_atommap'
def check():
    from data4 import Store
    from lock4 import source_lock
    from smoke4 import phosphate_regression
    import torch,numpy as np
    assert not torch.cuda.is_initialized()
    assert sha(A/'ARTIFACTS.sha256')=='3adb98a425ca49535aeb7e636ea2eb6ef1aa06780678985d59df3f32ca212898'
    manifest={str(Path(n)):s for s,n in (r.split('  ',1) for r in (A/'ARTIFACTS.sha256').read_text().splitlines())}
    for name,expected in manifest.items():
        path=(A/name if (A/name).is_file() else R/name)
        assert sha(path)==expected,name
    primary={name:sha(R/(name+'.json')) for name in ['INPUT_LOCK','POCKET_SPLIT_AUDIT','VOCAB_AUDIT','WITNESS_TESTS','UNIT_TESTS','CACHE_development']}
    assert all(v==manifest[k+'.json'] for k,v in primary.items())
    assert read('INPUT_LOCK.json')==assets()
    assert source_lock()==read('BACKEND_LOCK.json')['hashes']
    split=read('POCKET_SPLIT_AUDIT.json')
    assert all(sha(R/f)==h for f,h in split['digests'].items())
    assert all(o['pocket']==0 for o in split['overlap'].values()) and split['test_bands']==[10]*3
    v=read('VOCAB_AUDIT.json')
    assert v['active']==2183 and v['static_sha']==sha(R/'core_static.npz')
    assert v['vocabulary_sha']==sha(R/'vocabulary.csv.gz')
    assert all(sha(R/(s+'_tokens.csv.gz'))==v['labels_sha'][s] for s in v['corpora'])
    w=read('WITNESS_TESTS.json')
    assert w['passed'] and w['budget']==read('CONFIG.json')['search_limit']
    p=read('UNIT_TESTS.json')['protein'];doc=read('CACHE_development.json')
    assert p['passed'] and p['tamper_diff']==0 and not p['cross_edges']
    assert max(p['rigid_diff'])<1.e-4 and max(p['batch_diff'])<1.e-5
    assert doc['frozen_sha']==p['frozen_after']==p['frozen_before']
    state('resume','已核验原始六项摘要，正在只读复核开发缓存索引及全部分片')
    store=Store(also_train=True)
    assert len(store.index)==79541 and len(store.donors)==5103
    assert [doc['splits'][s]['unique'] for s in ('train','val_select')]==[74438,5103]
    assert sum(len(m) for m in store.maps.values())==sum(s['rows'] for s in doc['splits'].values())
    for x in store.maps.values():assert np.isfinite(x).all() and not x.flags.writeable
    assert not (BIG/'test_dev').exists() and not (R/'FINAL_SELECTION.json').exists()
    info=phosphate_regression()
    assert not torch.cuda.is_initialized()
    rec=dict(passed=True,base_commit='92d82dcfe7da728f36154fd11c9feebc377b9cae',manifest=sha(A/'ARTIFACTS.sha256'),
        stage0_sha256=primary,development_version=doc['version_sha'],pockets=len(store.index),shards=len(store.maps),
        regenerated=0,all_shards_rehashed_and_finite=True,regression=info,prior_smoke_unchanged=True)
    assert all(sha(BIG/n)==s for n,s in read(A/'INCIDENT.json')['smoke_files'].items())
    write('RESUME_AUDIT.json',rec)
    state('resume','79,541 个已缓存开发口袋复核完成，无映射号磷酸基 SDF 回归通过',shards=len(store.maps))
if __name__=='__main__':
    assert not (R/'ERROR.json').exists() and not (R/'RESUME_AUDIT.json').exists()
    assert read('STATE.json')==read(A/'STATE.json') and read('STATE.json')['status']=='FAILED_INTEGRITY'
    assert 'smoke_1_bare' in read(A/'ERROR.json')['detail']
    state('resume','按用户授权从映射号误报现场恢复。保留原始记录，禁止重新生成开发口袋特征')
    execute('resume',check)
