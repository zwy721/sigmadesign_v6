"""All writes use the v6-4b environment. Reuse v6-4a only through whitelisted read paths."""
from base4 import *
A=Path(os.environ['A'])
OLD_BIG=Path(os.environ['OLD_BIG'])
assert R==D/'runs/v6_4b_proposer_upgrade' and A==D/'runs/v6_4a_pocket_proposer'
assert BIG==CACHE/'v6_4b_proposer_upgrade' and OLD_BIG==CACHE/'v6_4a_pocket_proposer'
PARENT='191b390c48ded78356472e78d51978e797bcb2eb'
ARCHIVE=('06b023864820a4044e4107be77b569d80b7c9e56d6af0432637fdf32ca2f5144',
         '11efdbbf6cd22daffd8c97a5151a6175054904d6ae2d9dd59a379793ac507024')
GEOM='69ec7ecd5062a18fb2183d897f4df111a269e6fb2611d71d03fd60044e2b2d9e'
BASELINE='ff352791c64b416cb3a60a4519ec9c81ed8186de11ea52a6763c709958e683c7'
SEAL='FINAL_SELECTION_V6_4B'
RECIPES=['R1_CD_Reg','R2_GEOM_CD_Mix','R3_GEOM_CD_Pure']
OLD='Proposer_B'
TEST_FILES=['test_dev.csv.gz','TEST_REFERENCES.json','CACHE_test_dev.json','test_dev_DONORS.json',
    'DENOVO_30_RESULTS.json','SCORING.json','TEST_TASKS.json','REFERENCE_BAGS.json','TASKS.jsonl','PROPOSALS.jsonl',
    'MOLECULES.jsonl','REFERENCE_RESULTS.json','scoring/pairs.json','scoring/details.json','EXPOSURE_AUDIT.json']
def manifest():
    path=A/'ARTIFACTS.sha256'
    assert sha(path) in ARCHIVE
    return {str(Path(n)):s for s,n in (v.split('  ',1) for v in path.read_text().splitlines())}
def sealed():
    checksum,name=(R/(SEAL+'.sha256')).read_text().strip().split('  ')
    assert name==SEAL+'.json' and sha(R/name)==checksum
    d=read(name)
    assert d['eligible'] and d['checkpoint']['sha256']==sha(R/d['checkpoint']['file'])
    assert sha(R/'CONFIG.json')==d['config_sha'] and d['manifest']==sha(A/'ARTIFACTS.sha256')
    return d
def oldread(p):
    path=(A/p).resolve()
    # The two index roots have different trust anchors. External index
    # digests are in the sealed cache descriptor, not in ARTIFACTS.sha256.
    if OLD_BIG in path.parents:
        rel=path.relative_to(OLD_BIG).as_posix()
        if rel=='test_dev/test_dev.json':
            sealed()
        elif rel not in ('development/train.json','development/val_select.json'):
            raise PermissionError('unexpected cache index')
        label,part=rel.split('/')
        meta=oldread('CACHE_'+label+'.json')
        assert sha(path)==meta['splits'][part.removesuffix('.json')]['index_sha']
        return read(path)
    name=str(path.relative_to(A))
    if name in TEST_FILES:sealed()
    assert sha(path)==manifest()[name],name
    return read(path)
def bind(final=False):
    """Redirect historical read-only model input modules. base4.write remains rooted in this run."""
    if final:sealed()
    import cache4,data4,protein4,model4,witness4
    for m in [cache4,data4,protein4,model4,witness4]:
        m.R=A;m.read=oldread
    data4.BIG=OLD_BIG
    return data4
def locks():
    subprocess.run(['sha256sum','--quiet','-c','TRAIN_CODE.sha256'],cwd=R,check=True)
    lock=read('INPUT_LOCK.json')
    assert lock['manifest']==sha(A/'ARTIFACTS.sha256')
    for n,h in lock['files'].items():
        assert sha(A/n)==h,n
def verify_cache(final=False):
    import torch,numpy as np
    if final:sealed()
    data=bind(final)
    label='test_dev' if final else 'development'
    doc=oldread('CACHE_'+label+'.json')
    s=data.Store(also_train=not final,final=final)
    assert len(s.index)==(30 if final else 79541) and len(s.donors)==(30 if final else 5103)
    assert sum(map(len,s.maps.values()))==sum(d['rows'] for d in doc['splits'].values())
    for arr in s.maps.values():
        assert not arr.flags.writeable and np.isfinite(arr).all()
    assert not torch.cuda.is_initialized()
    return dict(version=doc['version_sha'],pockets=len(s.index),shards=len(s.maps),
        indices={k:v['index_sha'] for k,v in doc['splits'].items()},finite=True,rehash_all=True,regenerated=0)
def start():
    state('0','校验封存的主资产、开发索引、后端、预训练权重及历史代码')
    incident=R/'incident_index_path'
    assert read('RESUME.json')['snapshot']==sha(incident/'ARTIFACTS.sha256')
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=incident,check=True)
    assert not BIG.exists() and not BIG.is_symlink()
    write('START.json',dict(time=now(),base=PARENT,repo='zwy721/sigmadesign_v6',
        local='git status -sb returned 128 in workspace. Use isolated repository for publication.',
        runs=sorted(p.name for p in (D/'runs').iterdir() if p!=R),external_cache_exists=False))
    d=read('DEVICE.json');prev=read(A/'DEVICE.json')
    assert d['index']==3 and hashlib.sha256(d['uuid'].encode()).hexdigest()=='7b6b5f759a50d76a2afeae0158133e434ec886e9bee62872aacada564fafdc70'
    assert all(d[k]==prev[k] for k in ['index','name','uuid','bus'] if k in prev)
    if d['used_MiB']>=1024 or d['util_percent']>=10:raise Blocked('GPU 3 busy')
    m=manifest()
    assert m['best_GEOM.pt']==GEOM and m['best_Proposer_B.pt']==BASELINE
    files=['CONFIG.json','INPUT_LOCK.json','BACKEND_LOCK.json','POCKET_SPLIT_AUDIT.json','VOCAB_AUDIT.json','TRAIN_NORMALIZATION.json',
      'core_static.npz','vocabulary.csv.gz','train.csv.gz','val_select.csv.gz','val_select_DONORS.json','val_references.csv.gz',
      'best_GEOM.pt','best_Proposer_B.pt','CACHE_development.json','WITNESS_TESTS.json','UNIT_TESTS.json',
      'paired_Proposer_B.json.gz','TRAINING_RESULTS.json']
    files+=sorted(n for n in m if n.endswith('_tokens.csv.gz') or n.startswith('code/'))
    for n in files:
        assert n not in TEST_FILES and sha(A/n)==m[n],n
    assert all(k in m for k in TEST_FILES)
    locked=assets()
    assert locked==oldread('INPUT_LOCK.json')
    from lock4 import source_lock,snapshot
    assert source_lock()==oldread('BACKEND_LOCK.json')['hashes']
    assert oldread('VOCAB_AUDIT.json')['active']==2183
    assert oldread('CONFIG.json')['search_limit']==25000
    assert oldread('CACHE_development.json')['frozen_sha']==oldread('UNIT_TESTS.json')['protein']['frozen_after']
    write('INPUT_LOCK.json',dict(base=PARENT,manifest=sha(A/'ARTIFACTS.sha256'),files={n:m[n] for n in files},
        assets=locked,pending_after_selection={k:m[k] for k in TEST_FILES}))
    write('PROTECTED_START.json',snapshot())
    state('0','正在逐分片校验开发缓存 SHA256 和有限性，测试缓存保持封存')
    cache=verify_cache()
    write('CACHE_AUDIT.json',cache)
    state('0','已确认 79,541 个开发口袋及冻结资产，未重新提取特征')
if __name__=='__main__':execute('0',start)
