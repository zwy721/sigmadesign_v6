"""Independent archive and denominator checks after the last model and scoring processes exit."""
from fixed_eval import (A,U,R,BIG,SEAL,SEEDS,GROUPS,sha,write,read,execute,state,now,oldread,upgrade,
    panel,verify_cache,snapshot,software)
from lock4 import snapshot as protection_snapshot
from collections import Counter,defaultdict
import json,gzip,subprocess,re,math
from rdkit import Chem
import numpy as np
import torch

def finite(x):
    if isinstance(x,dict):
        for v in x.values():finite(v)
    elif isinstance(x,list):
        for v in x:finite(v)
    elif isinstance(x,float) and not math.isfinite(x):
        raise FloatingPointError('Non-finite numeric observation')

def records(file):
    return [json.loads(line) for line in (R/file).read_text().splitlines()]

def tasks(doc,plan):
    from witness_b import Solver,independent_check
    from draw4 import proposal_seed
    jobs=records('TASKS.jsonl');proposals=records('PROPOSALS.jsonl')
    assert len(jobs)==360 and jobs and not torch.cuda.is_initialized()
    finite(proposals);finite(jobs)
    slots=read('TEST_TASKS.json')['slots']
    assert slots==oldread('TEST_TASKS.json')['slots'] and len(slots)==len(jobs)
    assert slots==[dict(pocket=z['pocket'],seed=k,method=m) for z in plan for k in SEEDS for m in GROUPS]
    assert read('TEST_TASKS.json')['final']==sha(R/(SEAL+'.json'))
    sol=Solver()
    by=defaultdict(list)
    proof=0
    for q in proposals:
        i=q['slot'];by[i].append(q)
        assert q['attempt']==len(by[i]) and q['nodes']<=25000
        assert all(q[k]==v for k,v in slots[i].items())
        assert q['status'] in ('feasible','budget_exceeded','proven_infeasible')
        assert q['proposal_seed']==(None if q['method']==GROUPS[-1] else proposal_seed(q['pocket'],q['seed'],q['attempt']-1))
        assert 2<=len(q['bag'])<=10 and all(0<=t<2183 for t in q['bag'])
        if q['status']=='feasible':
            keys=tuple(sol.keys[t] for t in q['bag'])
            assert q['layout_total']==sol.layouts.get(keys).total<=250000
            assert independent_check(sol.bank,keys,q['witness'])
            proof+=1
    donors=oldread('test_dev_DONORS.json')
    ref=oldread('REFERENCE_BAGS.json')
    fz=read('FROZEN_AFTER.json')
    assert fz['jobs_sha']==sha(R/'TASKS.jsonl') and fz['proposals_sha']==sha(R/'PROPOSALS.jsonl')
    assert fz['test_tasks_sha']==sha(R/'TEST_TASKS.json') and fz['calls']==proof
    assert fz['before']==fz['after']==oldread('FROZEN_AFTER.json')['after']
    assert fz['assets']==read('INPUT_LOCK.json')['frozen'] and fz['backend_sha']==sha(A/'BACKEND_LOCK.json')
    result=read('DENOVO_30_RESULTS.json')
    assert result['slots']==len(jobs)
    for i,row in enumerate(jobs):
        h=row['pocket'];out=row['output'];tries=by[i]
        assert i==row['slot'] and all(row[k]==v for k,v in slots[i].items())
        assert h==row['backend_target'] and row['conditioning_id']==dict(zip(GROUPS,[h,None,donors[h],None]))[row['method']]
        assert len(tries)==row['attempts'] and 1<=len(tries)<=8
        assert all(z['status']!='feasible' for z in tries[:-1])
        assert row['accepted']==(tries[-1]['status']=='feasible')==bool(out['backend'])
        assert row['first_ok']==(tries[0]['status']=='feasible') and row['first_bag']==tries[0]['bag'] and row['bag']==tries[-1]['bag']
        if row['method']==GROUPS[-1]:assert len(tries)==1 and row['bag']==ref[h]
        elif not row['accepted']:assert len(tries)==8
        assert out['strict']==bool(out['success'] and out['added'])
        for key in ('new_intra','new_protein','added_angles_lt85'):assert not out.get('final_contacts',{}).get(key,0)
        for key in ('chiral_nonzero','occupied_edits'):assert not out.get('deco',{}).get(key,0)
        if out['success']:
            assert out['physical'] and out['bare_success'] and out['connected'] and out['valid_final']
            assert not any(out['final_contacts'][k] for k in ('intra','protein'))
        for item in row['files'].values():
            path=BIG/item['path']
            assert path.resolve().is_relative_to(BIG) and sha(path)==item['sha256']
    paired=read('PAIRED_VS_4A.json')
    assert paired['protocol_sha']==sha(R/(SEAL+'.json')) and paired['n_bootstrap']==2000
    proof_tab={}
    for k,panel0 in paired['panels'].items():
        p=set(panel0['pockets']); assert len(p)==(30 if k=='all' else 9)
        proof_tab[k]={}
        for name,m in result['groups'][k]['metrics'].items():
            xs=[x for x in jobs if x['pocket'] in p and x['method']==name]
            assert len(xs)==m['slots']==3*len(p)
            assert set(Counter(z['pocket'] for z in xs).values())=={3}
            assert m['counts']==panel0['new_counts'][name]['counts']
            for tag,c in m['counts'].items():
                assert c==sum(y['first_ok'] if tag=='first_ok' else y['output'].get(tag,0) for y in xs)
                if tag in m['rates']:assert m['rates'][tag]==c/len(xs)
            for tag,c in m['pass3'].items():
                assert c==len(set(y['pocket'] for y in xs if y['output'][tag])) and c/len(p)==m['pass3_rate'][tag]
            proof_tab[k][name]=dict(slots=len(xs),success=m['counts']['success'],strict=m['counts']['strict'],
                pass3=m['pass3']['success'],backend=m['counts']['backend'])
    assert sum(x['slots'] for x in proof_tab['all'].values())==360 and result['groups']['pipeline_strict']['n']==0
    assert paired['reference_replay']['entered']==read('WITNESS_UPGRADE_TESTS.json')['reference_slots_recovered']
    return jobs,dict(summary=proof_tab,proposals=len(proposals),backend_calls=proof,witnesses_checked=proof,
        zero_new_clashes=True,proposer_parameter_digest=fz['proposer_before_after'])

def cases(jobs):
    from smoke4 import normalize_stereo,stereo_key
    targets={}
    for j in jobs:
        if j['method']==GROUPS[0] and j['output']['strict']:
            targets.setdefault(j['pocket'],j['slot'])
    case=read('CASE_INDEX.json')
    assert [q['slot'] for q in case['items']]==list(targets.values())[:8]
    assert case['available']==len(targets) and case['exported']==min(len(targets),8)
    errors=[]
    for item in case['items']:
        d=R/item['path'];j=jobs[item['slot']]
        assert sha(d/'case.json')==item['meta_sha']
        doc=read(d/'case.json')
        assert doc['source_hashes'][SEAL+'.json']==sha(R/(SEAL+'.json'))
        assert set(doc['checks'])=={'bare_assembled','e2e_decorated','reference_bare','reference_ligand'}
        for title,info in doc['checks'].items():
            path=d/(title+'.sdf')
            assert info['all_atom_maps_zero'] and info['elements_bonds_charge_maps_stereo']
            assert info['sha256']==sha(path) and info['max_error_A']<1.e-4
            back,=list(Chem.SDMolSupplier(str(path),sanitize=True,removeHs=False,strictParsing=True))
            assert back is not None and back.GetNumAtoms()==info['atoms'] and back.GetConformer().Is3D()
            assert all(a.GetAtomMapNum()==0 for a in back.GetAtoms())
            assert stereo_key(normalize_stereo(back))==info['stereo_smiles']
            if title in ('bare_assembled','e2e_decorated'):
                label='bare' if title=='bare_assembled' else 'full'
                original=Chem.Mol((BIG/j['files'][label]['path']).read_bytes())
                assert original.GetNumAtoms()==back.GetNumAtoms()
                error=float(np.linalg.norm(original.GetConformer().GetPositions()-back.GetConformer().GetPositions(),axis=1).max())
                assert abs(error-info['max_error_A'])<1.e-12 and error<1.e-4
            errors.append(info['max_error_A'])
        assert max(info['max_error_A'] for info in doc['checks'].values())==item['max_error_A']
    assert case['sdf_files']==len(errors)==len(list((R/'cases').rglob('*.sdf')))
    return dict(exported=case['exported'],files=len(errors),max_error_A=max(errors,default=None))

def scores(jobs):
    sc=read('SCORING.json')
    assert sc['versions']==software()==oldread('SCORING.json')['versions']
    assert sc['settings']==oldread('SCORING.json')['settings']
    original=oldread('SCORING.json')['targets']
    assert all(original[h]==t for h,t in sc['targets'].items())
    target={x['pocket'] for x in jobs if x['output']['success']}
    assert sc['attempted']==2*sum(t['output']['success'] for t in jobs)+len(target)
    d=read('scoring/details.json')
    assert len(d)==sc['attempted'] and sum(y['status']=='OK' for y in d)==sc['n']
    counts={}
    for stage in ['original','optimized']:
        with gzip.open(R/'scoring'/(stage+'.sdf.gz'),'rb') as f:
            counts[stage]=sum(l.rstrip()==b'$$$$' for l in f)
        assert counts[stage]==sc['n']
    return dict(status=sc['status'],attempted=sc['attempted'],returned=sc['n'],native_references=len(target),sdf=counts)

def run():
    assert not (R/'ERROR.json').exists()
    for task in ['preflight','release','denovo4','quality4','score4','paired','report']:
        assert (R/'logs'/(task+'.exit')).read_text().strip()=='0'
    snapshot()
    doc,plan=panel()
    assert upgrade('STATE.json')['status']=='BLOCKED'
    assert not (U/'FINAL_SELECTION_V6_4B.json').exists()
    cache=verify_cache()
    assert all(read('TEST_CACHE_AUDIT.json')[k]==v for k,v in cache.items())
    device=read('DEVICE.json')
    assert device['visible_count']==1 and device['device']=='cuda:0' and device['deterministic']
    assert device['model_dtype']=='FP32' and not any(device[k] for k in ('matmul_tf32','cudnn_tf32','amp','cudnn_benchmark'))
    check,=device['checks']
    assert check['runtime_matched'] and check['before'][2:4]==[device['uuid'],device['bus']]
    assert int(check['before'][5])<1024 and int(check['before'][6])<10
    assert str(check['pid']) not in (R/'tmp/released.csv').read_text().split()
    jobs,paired=tasks(doc,plan)
    sample=cases(jobs)
    vina=scores(jobs)
    for file in [*R.glob('*.json'),*R.glob('scoring/*.json')]:
        finite(read(file))
    assert not torch.cuda.is_initialized()
    path=R/'REPORT_V6_4B_R1_EVAL30_ZH.md'
    text=path.read_text()
    for href in re.findall(r'\]\(([^)]+)\)',text):
        if href not in ('FINAL_AUDIT.json','ARTIFACTS.sha256'):
            assert (R/href).exists(),href
    assert all(str(r['success'])+'/90' in text for r in paired['summary']['all'].values())
    assert all(str(r['success'])+'/27' in text for r in paired['summary']['proposer_double_unseen'].values())
    assert read('PROTECTED_START.json')==protection_snapshot()
    audit=dict(time=now(),status='COMPLETED',post_hoc=True,training_updates=0,feature_reextractions=0,held_out_use=2,
        frozen_matches=True,historical_archive_status='BLOCKED',protected_changes=[],official_100_access=False,
        GPU3_released=True,selection_sha=sha(R/(SEAL+'.json')),cases=sample,results=paired,score=vina,
        report_sha=sha(path),recommendation=read('INTERPRETATION.json')['recommendation'])
    write('FINAL_AUDIT.json',audit)
    state('complete','后验诊断 360 槽、配对分析、Vina 与世界坐标案例均已核验。历史 BLOCKED 保持原状。',status='COMPLETED',
          training_steps=0,slots=360,case_files=sample['files'],official_100_access=False)
    fs=sorted(f for f in R.rglob('*') if f.is_file() and 'tmp' not in f.relative_to(R).parts and f!=R/'ARTIFACTS.sha256')
    assert all(not p.is_symlink() for p in fs)
    write('ARTIFACTS.sha256',''.join(f'{sha(p)}  ./{p.relative_to(R)}\n' for p in fs))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=R,check=True)
    print('verified',len(fs),'files,',len(jobs),'slots,',sample,vina)

if __name__=='__main__':execute('audit',run)
