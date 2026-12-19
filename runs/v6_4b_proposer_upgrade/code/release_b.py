"""No test-feature or panel access until the new choice and temperature are sealed."""
from common_b import (R,A,SEAL,read,oldread,sha,sealed,manifest,verify_cache,write,state,execute,bind)
from offline_b import snapshot
from witness_b import Solver,compare_cases
import json

def panel():
    doc=sealed()
    for k,h in doc['sources'].items():
        assert sha(R/k)==h,k
    assert doc['task_count']==360 and doc['seeds']==[14317,28109,46703]
    assert doc['sampler']['groups']==['Proposer-Real','Proposer-Null','Proposer-Donor','Reference-Bag']
    plan=oldread('TEST_REFERENCES.json')
    assert len(plan)==len(set(x['pocket'] for x in plan))==30
    bind(True)
    return doc,plan

def run():
    snapshot()
    assert (R/'logs/offline.exit').read_text().strip()=='0'
    doc,plan=panel()
    state('4-release','封存摘要校验成功，开始对第二次使用的 30 个开发测试口袋只读复核')
    pins=doc['test_locked']
    for n in list(pins)+['FINAL_SELECTION.json','FINAL_SELECTION.sha256']:
        assert sha(A/n)==manifest()[n],n
        if n in pins:assert pins[n]==manifest()[n]
    assert sha(A/'FINAL_SELECTION.json')==(A/'FINAL_SELECTION.sha256').read_text().split()[0]
    cache=verify_cache(final=True)
    write('TEST_CACHE_AUDIT.json',dict(**cache,selection=sha(R/(SEAL+'.json')),input_sha256=pins,reuse_number=2))
    hs=[x['pocket'] for x in plan]
    donor=oldread('test_dev_DONORS.json')
    ref=oldread('REFERENCE_BAGS.json')
    assert set(donor)==set(hs)==set(ref)
    assert all(h!=d and d in hs for h,d in donor.items())
    assert all(len(ref[x['pocket']])==int(x['n']) for x in plan)
    base=oldread('TEST_TASKS.json')
    jobs=[dict(pocket=h,seed=s,method=m) for h in hs for s in doc['seeds'] for m in doc['sampler']['groups']]
    assert len(jobs)==360 and jobs==base['slots']
    assert base['donors']==pins['test_dev_DONORS.json'] and base['bags']==pins['REFERENCE_BAGS.json']
    assert base['test_cache']==pins['CACHE_test_dev.json']
    lock=dict(pockets=hs,plans=pins['TEST_REFERENCES.json'],donors=pins['test_dev_DONORS.json'],
        bags=pins['REFERENCE_BAGS.json'],test_cache=pins['CACHE_test_dev.json'],slots=jobs,
        final=sha(R/(SEAL+'.json')),historical_tasks=pins['TEST_TASKS.json'],reference_payload='identity multiset only')
    write('TEST_TASKS.json',lock)
    previous={}
    for line in (A/'PROPOSALS.jsonl').read_text().splitlines():
        x=json.loads(line)
        if x['method']=='Reference-Bag':
            h=x['pocket']
            assert x['bag']==ref[h] and jobs[x['slot']]=={k:x[k] for k in ('pocket','method','seed')}
            previous.setdefault(h,[]).append(x)
    trials=[]
    for h in hs:
        rows=previous[h]
        assert len(rows)==3 and all(x['status']==rows[0]['status'] for x in rows)
        trials.append(dict(id=h,bag=ref[h],status=rows[0]['status'],layout_total=rows[0]['layout_total']))
    test=compare_cases(trials,Solver())
    assert test['n']==30 and test['old_budget']==5
    tests=read('WITNESS_UPGRADE_TESTS.json')
    assert tests['reference'] is None
    tests.update(reference=test,reference_slots_recovered=3*test['recovered'],passed=True,selection=lock['final'])
    write('WITNESS_UPGRADE_TESTS.json',tests)
    state('4-release',f"30 个参考袋复核完成，原有 5 个超预算口袋中恢复 {test['recovered']} 个")
if __name__=='__main__':execute('4-release',run)
