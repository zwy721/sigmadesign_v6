"""Start only the untouched generation stage after stage-0 GPU load has drained."""
from launch5 import *
def start_generation():
    assert not any((base/k).exists() for k in ARMS for base in (R,BIG))
    seal=read('STAGE0_SEAL.json')
    for k,v in dict(config='CONFIG.json',slots='SLOTS.json',cache='protein/CACHE.json',exposure='EXPOSURE_OFFICIAL100.json',inputs='INPUT_LOCK.json').items():
        assert sha(R/v)==seal[k]
    for k,h in seal['code'].items():assert sha(R/'code'/k)==h
    assert read('protein/UNIT_TESTS.json')['passed'] and read('protein/STATE.json')['status']=='COMPLETED'
    assert sha(EXT/'features.pt')==read('protein/CACHE.json')['sha']
    assert sha(EXT/'proteins.pt')==read('OFFICIAL100_POCKETS_AUDIT.json')['cache_sha']
    assert read('incident_02/STATE.json')['status']=='BLOCKED' and read('incident_02/ERROR.json')['kind']=='Blocked'
    assert lock_inputs()==read('INPUT_LOCK.json') and config()==read('CONFIG.json')
    assert snapshot()==read('PROTECTED_START.json')
    devices('1-generation')
    run_group(list(ARMS))
    doc=read('DEVICE.json')
    doc['runtime']={n:read(R/n/'RUNTIME.json') for n in ['protein',*ARMS]}
    write('DEVICE.json',doc)
    for k in ARMS:
        rows=jsonl(R/k/'TASKS.jsonl')
        assert [(r['slot'],r['id'],r['seed']) for r in rows]==[(i,i//10,SEEDS[i%10]) for i in range(1000)]
        assert read(R/k/'FROZEN_AFTER.json')['jobs_sha']==sha(R/k/'TASKS.jsonl')
    assert lock_inputs()==read('INPUT_LOCK.json')
    write('GENERATION_DONE.json',dict(slots=2000,training_steps=0,arms={k:sha(R/k/'TASKS.jsonl') for k in ARMS}))
    state('1-complete','两卡均已释放，2000 个任务的索引、种子和权重已核对')

if __name__=='__main__':execute('1-coordinator',start_generation)
