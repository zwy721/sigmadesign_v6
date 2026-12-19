"""Reuse frozen v6-4a postprocessing. Supply scoped inputs and the new seal."""
from fixed_eval import R,A,SEAL,sha,manifest,execute,oldread,read,write,state,snapshot,panel as sealed_panel
from witness_b import Solver
from quality4 import (getmol,frame_info,sdf_check,prepare,describe,metrics_of,molecular,group_compare)
import quality4,score4,vocab4
import json,sys
import numpy as np

def view(name):
    if name in ('BACKEND_SMOKE_TEST.json','REFERENCE_BAGS.json','test_dev_DONORS.json','REFERENCE_BAGS.json','VOCAB_AUDIT.json','EXPOSURE_AUDIT.json'):
        return oldread(name)
    return read(name)

def setup():
    snapshot()
    sealed_panel()
    assert read('FROZEN_AFTER.json')['before']==read('FROZEN_AFTER.json')['after']==oldread('BACKEND_SMOKE_TEST.json')['before']
    assert sha(R/'code/vina_worker4.py')==manifest()['code/vina_worker4.py']
    quality4.read=view
    quality4.sealed=sealed_panel
    vocab4.R=A
    score4.Solver=Solver

# Source and selection digests reflect the actual cross-run dependency.
def sources():
    return {SEAL+'.json':sha(R/(SEAL+'.json')),'TASKS.jsonl':sha(R/'TASKS.jsonl'),
       **{'v6_4a/'+n:sha(A/n) for n in ('TEST_REFERENCES.json','BACKEND_LOCK.json','code/smoke4.py')}}
def cases(jobs,plan,refs,pockets,detail):
    folder=R/'cases';folder.mkdir()
    items=[];seen=set()
    for row in jobs:
        h=row['pocket']
        if row['method']!='Proposer-Real' or not row['output']['strict'] or h in seen:continue
        seen.add(h)
        n=len(items);slot=row['slot']
        case=folder/f'{n+1:02}_slot_{slot:03}';case.mkdir()
        bare=getmol(row,'bare');full=getmol(row,'full')
        names=dict(bare_assembled=bare,e2e_decorated=full,reference_bare=refs[h]['bare'],reference_ligand=refs[h]['full'])
        checks={k:sdf_check(v,case/(k+'.sdf'),k) for k,v in names.items()}
        meta=dict(source=detail[h],task=slot,pocket=h,seed=row['seed'],method=row['method'],tokens=row['bag'],
            source_hashes=sources(),
            inverse_protein_transform=frame_info(pockets[h]),atom_indices='zero based in SDF order. SDF AtomMapNum = 0.',
            heavy_bare_to_decorated=list(range(bare.GetNumAtoms())),fragment_by_bare_index=row['output']['frag'],
            added_indices=list(range(bare.GetNumAtoms(),full.GetNumAtoms())),checks=checks)
        assert full.GetNumAtoms()-bare.GetNumAtoms()==row['output']['added']
        write(case/'case.json',meta)
        items.append(dict(path=str(case.relative_to(R)),pocket=h,slot=slot,seed=row['seed'],added=row['output']['added'],
            max_error_A=max(x['max_error_A'] for x in checks.values()),meta_sha=sha(case/'case.json')))
        if len(items)==8:break
    count=len({r['pocket'] for r in jobs if r['method']=='Proposer-Real' and r['output']['strict']})
    assert len(items)==min(8,count)
    result=dict(available=count,exported=len(items),sdf_files=4*len(items),items=items,
        note='SDF round-trip error only. Sealed order, first strict Real success per pocket, capped at 8. No resampling.')
    write('CASE_INDEX.json',result)
    return result
def analyze():
    state('4-analysis','核对逐任务分母、固定参考结构与世界坐标 SDF')
    doc,plan,jobs,attempts,pockets,refs,detail,files,training,known=prepare()
    heavy=np.load(A/'core_static.npz')['heavy']
    ref_bags={h:[tuple(t)] for h,t in oldread('REFERENCE_BAGS.json').items()}
    features={'bare':{},'full':{}}
    info={}
    for h in refs:
        for label in features:
            features[label][h]=describe(refs[h][label],training)
        info[h]=dict(detail[h],**{k:features[k][h][0] for k in features})
        assert info[h]['bare']['heavy']==sum(heavy[j] for j in ref_bags[h][0])
    write('REFERENCE_RESULTS.json',info)
    with (R/'MOLECULES.jsonl').open('x') as f:
        for row in jobs:
            h=row['pocket'];slot=row['slot']
            for label in row['files']:
                m=getmol(row,label)
                features[label][slot]=describe(m,training,features[label][h])
                rec=dict(pocket=h,slot=slot,method=row['method'],seed=row['seed'],kind=label,
                    passed=row['output']['bare_success' if label=='bare' else 'success'],metrics=features[label][slot][0])
                f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n')
    panel=cases(jobs,plan,refs,pockets,detail)
    strict=set(oldread('EXPOSURE_AUDIT.json')['strict_pockets'])
    methods={m:[v for v in jobs if v['method']==m] for m in doc['sampler']['groups']}
    strata={}
    for name,hs in [('all',set(refs)),('proposer_double_unseen',{r['pocket'] for r in plan if r['scaffold'] not in training[1]}),('pipeline_strict',strict)]:
        n=len(hs)
        if not n:
            strata[name]=dict(n=0,slots_per_method=0,metrics=None,reason='No pocket clean across all required historical components and dimensions')
            continue
        tab0={k:metrics_of([v for v in vs if v['pocket'] in hs],attempts,heavy,known,ref_bags,features) for k,vs in methods.items()}
        for k,o in tab0.items():
            assert o['slots']==n*3 and o['pockets']==n and sum(o['status'].values())==n*3
            assert o['counts']['strict']<=o['counts']['success']<=o['counts']['bare_success']<=o['counts']['backend']<=n*3
            assert o['molecules']['full']['passed']['n']==o['counts']['success']
        strata[name]=dict(n=n,slots_per_method=3*n,metrics=tab0,paired=group_compare(methods,hs),
            reference={k:molecular([(h,h) for h in sorted(hs)],v) for k,v in features.items()})
    assert strata['all']['n']==30 and strata['proposer_double_unseen']['n']==oldread('VOCAB_AUDIT.json')['CD_exposure_against_combined_train']['test_dev']['double_unseen']['pockets']
    docout=dict(groups=strata,case_index=panel,slots=len(jobs),frozen=read('FROZEN_AFTER.json'),
        interpretation='Unconditional slot rates and pocket-level Pass@3. Conditional success uses actual backend calls only. Empty subsets are NA.',
        paired='2000 equal-weight pocket replicates, percentile CI. Keep all methods and seeds in each sampled pocket.',
        metrics='All valid connected vs passing molecules separately, matched to fixed reference of same type. N and heavy composition from bare atom counts, no MW before connectivity.',
        known=dict(CD_GEOM_bags=len(known),CD_GEOM_inchi14=len(training[0]),CD_GEOM_scaffolds=len(training[1])),
        novelty=doc['sampler']['novelty'],protocol=doc['gates'],extra_coverage=oldread('EXPOSURE_AUDIT.json')['limitations'])
    write('DENOVO_30_RESULTS.json',docout)
    print('fixed tasks',len(jobs),'exported',panel['exported'])
    state('4-analysis','端点、配对统计、药化和案例核验完成')

def main():
    setup()
    if sys.argv[1]=='quality':
        analyze()
    elif sys.argv[1]=='score':
        score4.run()
        sc=read('SCORING.json')
        prior=oldread('SCORING.json')
        assert sc['status'] in ('COMPLETED','PARTIAL')
        assert sc['versions']==prior['versions'] and sc['settings']==prior['settings']
        assert all(t==prior['targets'][h] for h,t in sc['targets'].items() if h in prior['targets'])
    else:
        raise ValueError('stage')
if __name__=='__main__':execute('4-'+sys.argv[1],main)
