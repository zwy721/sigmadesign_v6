"""Independent checks on the final paired panel, decisions, scores and file boundaries."""
from common6 import *
from stat6 import read_jobs,MODELS
from statistics import mean,median
import math
def same(a,b):
    assert math.isclose(a,b,abs_tol=1.e-10,rel_tol=1.e-10),(a,b)
def audit():
    u=read('UNIT_TESTS.json')
    assert u['passed'] and len(u['sign'])==2 and len(u['zero'])==6
    assert not (R/'STOP.json').exists()
    assert all(not (x['protein']['prot_dummy_force'] or max(x['se3_errors'])>=1e-5) and x['protein']['minimum']>x['control']['minimum'] for x in u['sign'])
    assert all(max(q['diff'].values())<1.e-6 for q in u['zero'])
    assert u['no_leak']['geometry_only']
    by,ref,db=read_jobs()
    doc=read('SCORING.json')
    assert sha(R/doc['score_details'])==doc['score_details_sha']
    win=doc['selection']['winner']
    selection=read('STAGE1_SELECTION.json')
    assert selection==doc['selection']
    for k,d in selection['decision_inputs'].items():assert sha(R/k)==d
    jobs=get_tasks();eligible=[];ctrl=by['Base']
    assert len(jobs)==90 and {j['pocket'] for j in ctrl}==set(ref)
    for a in MODELS:
        g=by[a];x=doc['metrics'][a];tests=doc['group'][a]
        assert len(g)==90 and len({v['slot'] for v in g})==90
        for i,(j,old) in enumerate(zip(g,jobs)):
            out=j['output'];prev=old['output']
            assert (j['bag'],j['seed'],j['pocket'],j['slot'])==(old['bag'],old['seed'],old['pocket'],old['slot'])
            assert j['prior_sha']==prev['prior_sha'] and j['input_sha']==prev['input_sha'] and j['streams']==prev['seeds']
            assert out['strict']==int(out['success'] and out['added']>0)
            if out['success']:
                assert out['bare_success'] and out['valid_final'] and out['valid_bare'] and out['physical']
                assert not any(out['final_contacts'][k] for k in ('intra','protein','new_protein','new_intra'))
            assert all(sha(BIG/v['path'])==v['sha256'] for v in j['files'].values())
            if a=='Base':
                assert all(out[k]==prev[k] for k in ('raw','suffix','adopt','success','strict','trigger','added'))
            if a in DECO:
                orig=by[win][i];assert j['files'].get('bare')==orig['files'].get('bare')
                if a=='D0':assert out==orig['output']
                if a=='D2' and out['valid_final']:assert j['geometry']['full']['pairs75']==j['geometry']['bare']['pairs75']
            if a in ARMS[1:]:
                if a!=ARMS[-1]:assert out['raw']==prev['raw']
                force=j['force']
                assert force['dT_bound_A']<=.20 and force['dR_bound_rad']<=.12 and force['prot_dummy_force']==0.
                assert force['prot_max']<=read('CONFIG.json')['atom_cap']
                raw=out['raw'];suffix=out['suffix']
                key='E90' if a==ARMS[3] else 'E85'
                assert out['trigger']==bool(raw.get('eligible') and (not raw['success'] or j['raw_geom'][key]>0.))
                if raw['success']:
                    assert out['bare_success']
                    assert out['adopt']==bool(suffix and suffix['complete'] and suffix['success'] and j['refined_geom'][key]<j['raw_geom'][key])
                elif suffix and suffix['complete'] and suffix['success']:assert out['adopt']
                if suffix and suffix['complete']:assert suffix['steps']==9 and suffix['init']==raw['terminal']
        for k in ['success','strict','trigger','adopt','physical','bare_success']:
            total=sum(j['output'][k] for j in g)
            same(total/90,x[k]['estimate']);assert total==tests['counts'][k]
            if k in ('success','strict'):
                same(len({j['pocket'] for j in g if j['output'][k]})/30,x[k+'_Pass3']['estimate'])
        for kind in ('bare','full'):
            for stage in ('Score','Min','Dock'):
                vals=[(r['pocket'],r[stage]) for r in db.values() if r['arm']==a and r['kind']==kind and r.get(stage)!=None]
                if not vals:continue
                prefix=kind+'_'+stage+'_'
                assert len(vals)==x[prefix+'mean']['n']
                same(mean(v for _,v in vals),x[prefix+'mean']['estimate'])
                same(median(v for _,v in vals),x[prefix+'median']['estimate'])
                top=[min(v for p,v in vals if p==h) for h in set(t[0] for t in vals)]
                same(mean(top),x[prefix+'Top1']['estimate'])
                ha=[int(v<ref[h][stage]) for h,v in vals if ref[h].get(stage)!=None]
                if ha:same(mean(ha),x[prefix+'HA']['estimate'])
        if a in ARMS:
            b=doc['metrics']['Base']
            if x['success']['estimate']>=b['success']['estimate'] and x['full_Min_mean']['estimate']<=b['full_Min_mean']['estimate']:
                eligible.append((x['full_Score_mean']['estimate'],x['full_Min_mean']['estimate'],ARMS.index(a),a))
    assert min(eligible)[-1]==win
    for v in read('CASE_INDEX.json')['cases']:
        for a,d in v['observations'].items():
            for k,q in d.items():
                assert sha(R/v['folder']/(a+'_'+k+'.sdf'))==q['sdf']['sha256'] and q['sdf']['max_error_A']<1e-4
    with (R/'PAIRED_CI.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)>300
    for row in rows:
        if row['difference']:same(float(row['difference']),float(row['estimate'])-float(row['reference_estimate']))
        if row['diff_low']:assert float(row['diff_low'])<=float(row['diff_high'])
    assert read('FROZEN_AFTER.json')['before']==read('FROZEN_AFTER.json')['after']
    assert read('INPUT_LOCK.json')==lock()
    after=protected()
    write('HISTORY_AFTER.json',after)
    assert after==read('HISTORY_BEFORE.json')
    doc=dict(status='COMPLETED',training_updates=0,official_access=False,stage1=450,stage2=270,paired_slots=90,unit_tests_passed=True,
        history_same=True,history_scope='Metadata in enumerated non-sealed source and run trees, excluding temporary, test and sealed inputs. Byte-level pins for reused inputs. No enumeration of the sealed benchmark.',
        frozen_same=True,check_rows=len(rows),winner=win,cases=len(read('CASE_INDEX.json')['cases']),report_sha=sha(R/'REPORT_V6_6A_PROT_REPULSION_ZH.md'))
    state('归档','已核验五组 450 槽、三档 270 槽、冻结参数与历史目录保护范围','COMPLETED')
    write('FINAL_AUDIT.json',doc)
    paths=sorted(p for root in R.iterdir() if root.name not in ('tmp','ARTIFACTS.sha256') for p in (root.rglob('*') if root.is_dir() else [root]) if p.is_file())
    assert not any(p.suffix in ('.pt','.rdmol','.pyc','.sqlite') or p.is_symlink() for p in paths)
    write('ARTIFACTS.sha256',''.join(f'{sha(p)}  ./{p.relative_to(R)}\n' for p in paths))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=R,check=True)
if __name__=='__main__':stop('最终核验',audit)
