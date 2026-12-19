"""Independent consistency checks and local artifact manifest."""
from common5 import *
from lock4 import snapshot
import ast,math,xml.etree.ElementTree as ET
def close(a,b):
    assert (a==b if a is None or b is None else math.isclose(a,b,abs_tol=1e-10)),(a,b)
def run():
    assert read('STAT_TESTS.json')['passed']
    before=read('PROTECTED_START.json')
    current=snapshot()
    assert current==before,[k for k in set(current)|set(before) if current.get(k)!=before.get(k)]
    assert lock_inputs()==read('INPUT_LOCK.json')
    assert not (R/'ERROR.json').exists()
    seal=read('STAGE0_SEAL.json')
    for k,h in seal['code'].items():assert sha(R/'code'/k)==h
    for k,v in dict(config='CONFIG.json',slots='SLOTS.json',cache='protein/CACHE.json',exposure='EXPOSURE_OFFICIAL100.json',inputs='INPUT_LOCK.json').items():
        assert sha(R/v)==seal[k]
    subprocess.run(['sha256sum','--quiet','-c',str(R/'STAGE2_CODE.sha256'),str(R/'SCORE_NA_CODE.sha256')],check=True,cwd=D)
    cards=read('DEVICE.json')
    for a,g in [('4a-B',3),('R1_CD_Reg',4),('protein',3)]:
        rt=cards['runtime'][a]
        assert rt['index']==g and rt['uuid']==cards['devices'][str(g)]['uuid']
        assert rt['visible_count']==1 and rt['runtime_checked'] and rt['deterministic'] and rt['device']=='cuda:0'
        assert not any(rt[k] for k in ('matmul_tf32','cudnn_tf32','amp','cudnn_benchmark'))
    allrows={a:jsonl(R/a/'TASKS.jsonl') for a in ARMS}
    roster=read('SLOTS.json')['pockets']
    for a,xs in allrows.items():
        checks=read(R/a/'FROZEN_AFTER.json')
        assert checks['before']==checks['after'] and checks['jobs_sha']==sha(R/a/'TASKS.jsonl')
        assert checks['proposals_sha']==sha(R/a/'PROPOSALS.jsonl')
        assert len(xs)==1000 and [(x['id'],x['seed']) for x in xs]==[(i,s) for i in range(100) for s in SEEDS]
        assert all(x['backend_target']==roster[x['id']]['pocket'] for x in xs)
    detail=read('SCORE_DONE.json')
    assert sha(R/'VINA_DETAILS.jsonl.gz')==detail['details_sha'] and sha(R/'MOLECULES.jsonl')==detail['molecules_sha']
    with gzip.open(R/'VINA_DETAILS.jsonl.gz','rt') as f:sc=[json.loads(l) for l in f]
    assert len(sc)==100+2*sum(x['output']['success'] for xs in allrows.values() for x in xs)
    assert len({x['id'] for x in sc if x['kind']=='native'})==100
    budget=read('DOCK_BUDGET.json')
    assert budget['full']==(budget['projected_seconds']<=2100) and len(budget['pilot'])==10
    assert budget['selected_n']==detail['counts']['global_requested']
    allowed={tuple(x) for x in read(EXT/'scoring/dock_tasks.json')}
    assert all((i,'native') in allowed for i in range(100))
    for a,xs in allrows.items():
        for i in range(100):
            base='B' if a=='4a-B' else 'R'
            eligible=[(i,base+str(x['slot']).zfill(4)+'_full') for x in xs[10*i:10*i+10] if x['output']['success']]
            assert {p for p in allowed if p[0]==i and p[1].startswith(base)}==set(eligible if budget['full'] else eligible[:3])
    results=read('OFFICIAL100_RESULTS.json')['groups']
    paired=read('PAIRED_4AB_VS_R1.json')['groups']
    props=jsonl(R/'MOLECULES.jsonl')
    for group,item in results.items():
        ids=item['ids']
        assert ids==read('EXPOSURE_OFFICIAL100.json')['groups'][group]
        for a,xs in allrows.items():
            x=[t for t in xs if t['id'] in ids]
            data=item['arms'][a];stats=data['metrics']
            assert len(x)==data['slots']==10*len(ids)
            assert sum(data['failure']['status'].values())==len(x)
            for k in ('strict','success','physical','bare_success','connected','backend'):
                arr=[row['output'][k] for row in x]
                assert data['counts'][k]==sum(arr)
                close(stats[k]['mean'],sum(arr)/len(x))
                if k in ('strict','success'):
                    for n in (3,10):
                        key=('strict_' if k=='strict' else '')+'pass'+str(n)
                        assert data['counts'][key]==len({z['id'] for z in x if z['seed'] in SEEDS[:n] and z['output'][k]})
            assert data['contacts']['final_contacts.new_intra']['pairs']==data['contacts']['final_contacts.new_protein']['pairs']==0
            good=[z['values'] for z in props if z['method']==a and z['id'] in ids and z['kind']=='full']
            assert len(good)==data['counts']['success']
            for k in ('QED','SA_norm','MW','LogP','molecule_novel','scaffold_novel'):
                v=[r[k] for r in good if r[k] is not None]
                close(stats['full.'+k]['mean'],sum(v)/len(v) if v else None)
            for mode in ('score','min','dock'):
                v=[q for q in sc if q['method']==a and q['kind']=='full' and q['id'] in ids and q[mode] is not None]
                assert stats[mode]['n']==len(v)
                if v:
                    close(stats[mode]['mean'],sum(r[mode] for r in v)/len(v))
                    hits={r['id'] for r in v}
                    close(stats[mode+'.top1']['mean'],sum(min(r[mode] for r in v if r['id']==i) for i in hits)/len(hits))
                    native={r['id']:r[mode] for r in sc if r['kind']=='native' and r[mode] is not None}
                    ha=[r[mode]<native[r['id']] for r in v if r['id'] in native]
                    close(stats[mode+'.HA']['mean'],sum(ha)/len(ha) if ha else None)
        for k in item['arms']['4a-B']['metrics']:
            for t in ['mean','macro_mean']:
                v=[item['arms'][a]['metrics'][k][t] for a in ARMS]
                close(paired[group]['metrics'][k][t]['delta'],v[1]-v[0] if None not in v else None)
    # Independently expand all 2,000 resampled ID lists for the principal paired CIs.
    import numpy as np
    for group,item in results.items():
        ids=item['ids']
        w=np.random.default_rng(642011).integers(0,len(ids),size=(2000,len(ids)))
        for key in ('success','strict','full.scaffold_novel','full.molecule_novel','score','min','dock'):
            estimates=[]
            for arm in ARMS:
                if key in ('success','strict'):
                    records=[(x['id'],x['output'][key]) for x in allrows[arm]]
                elif key.startswith('full.'):
                    records=[(x['id'],x['values'][key[5:]]) for x in props if x['method']==arm and x['kind']=='full']
                else:
                    records=[(x['id'],x[key]) for x in sc if x['method']==arm and x['kind']=='full' and x[key] is not None]
                by_id=[[v for j,v in records if j==i] for i in ids]
                sums=np.array(list(map(sum,by_id)),dtype=float)[w].sum(1)
                n=np.array(list(map(len,by_id)))[w].sum(1)
                estimates.append(np.divide(sums,n,out=np.full_like(sums,np.nan),where=n>0))
            conf=np.nanpercentile(estimates[1]-estimates[0],[2.5,97.5])
            for a,b in zip(conf,paired[group]['metrics'][key]['mean']['ci95']):close(a,b)
    c=read('CASE_INDEX.json')['groups']
    assert len(c)==10 and len(list((R/'cases').rglob('*.sdf')))==30
    for a in ARMS:assert len({x['id'] for x in c if x['method']==a})==5
    for x in c:
        p=R/x['folder']
        for n,m in read(p/'metadata.json')['files'].items():
            assert sha(p/(n+'.sdf'))==m['sha256'] and m['max_error_A']<1e-4 and m['all_atom_maps_zero']
    ET.parse(R/'PAIRED_FOREST.svg')
    for p in (R/'code').iterdir():
        if p.suffix=='.py':ast.parse(p.read_text())
        if p.suffix=='.sh':subprocess.run(['bash','-n',str(p)],check=True)
    write('FINAL_AUDIT.json',dict(status='COMPLETED',protocol_unchanged=True,history_matches=True,assets_rechecked=True,
        training_updates=0,slots=2000,casereads=30,report_sha=sha(R/'REPORT_V6_5_OFFICIAL100_ZH.md'),joint_bootstrap_draws=2000,
        generation=read('GENERATION_DONE.json'),scoring=detail,denominators={g:[len(z['ids']),len(z['ids'])*10] for g,z in results.items()}))
    state('complete','两组 2000 槽及评分、30 份案例文件、冻结资产与保护目录核验完成','COMPLETED',training_steps=0)
    files=sorted(p for p in R.rglob('*') if p.is_file() and 'tmp' not in p.relative_to(R).parts and p.name!='ARTIFACTS.sha256')
    assert all(p.suffix not in {'.pt','.npz','.npy','.sqlite','.rdmol','.pyc'} and not p.is_symlink() for p in files)
    write('ARTIFACTS.sha256',''.join(f'{sha(p)}  ./{p.relative_to(R)}\n' for p in files))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],check=True,cwd=R)
if __name__=='__main__':execute('final-audit',run)
