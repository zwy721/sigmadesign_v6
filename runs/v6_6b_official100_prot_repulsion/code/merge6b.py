"""Check one-to-one task pairing, schedule, trigger, force envelope and zero loss on the original main trajectory."""
from common6b import *
import io
import numpy as np
def merge():
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and read('UNIT_TESTS.json')['passed']
    seal=read('FROZEN_AFTER.json')
    assert seal['training_steps']==0 and seal['verified']
    src=jobs();rows=[]
    for k,h in sorted(seal['jobs'].items()):
        assert sha(R/k)==h
        rows.extend(lines(R/k))
    assert len(rows)==2000
    checks=read('STAGE0_BASE_DIAGNOSIS.json')
    config0=read('CONFIG.json')
    assert config0==config()
    root=BIG/D0
    names='k t dt noise reverse native_frame factor alpha pairs_active rep_max prot_alpha prot_c prot_active prot_dummy prot_dummy_force prot_degenerate prot_atom_cap prot_max dT_bound_A dR_bound_rad'.split()
    buf=io.StringIO();wf=csv.DictWriter(buf,fieldnames=['slot','id','seed']+names,lineterminator='\n');wf.writeheader()
    changes=[];main_success=0;factors=[];totals=Counter();last=[]
    result=R/'TASKS.jsonl'
    with result.open('x') as file:
        for i,j in enumerate(src):
            v,u=rows[2*i:2*i+2]
            raw=j['output']['raw']
            o=v['output'];q=u['output']
            assert v['method']==D0 and u['method']==D2 and v['slot']==u['slot']==j['slot']==i
            assert v['files'].get('bare')==u['files'].get('bare')
            assert v['input_sha']==u['input_sha']==j['output']['input_sha']
            assert v['prior_sha']==u['prior_sha']==j['output']['prior_sha']
            assert v['streams']==u['streams']==j['output']['seeds']
            assert o['raw']==q['raw']==raw and o['suffix']==q['suffix'] and o['adopt']==q['adopt']
            assert o['trigger']==bool(raw['eligible'] and (not raw['success'] or v['raw_geom']['E90']>0))
            if raw['success']:
                main_success+=1
                assert o['bare_success'] and o['success'] and q['success']
                assert o['adopt']==bool(o['suffix'] and o['suffix']['complete'] and o['suffix']['success'] and v['refined_geom']['E90']<v['raw_geom']['E90'])
                if o['adopt']:totals['successful_main_improved']+=1
            if o['trigger']:
                totals['triggered']+=1
                s=read(root/str(i)/(W+'.json'));assert s['row']==o['suffix']
                if s['row']['complete']:assert s['row']['init']==raw['terminal'] and [p['k'] for p in s['steps']]==list(range(8,17))
                else:totals['incomplete']+=1
                for step in s['steps']:
                    assert 8<=step['k']<=16 and step['alpha']==config0['alpha']['L']
                    assert step['prot_alpha']==config0['alpha']['M'] and step['prot_c']==.90
                    assert step['prot_dummy_force']==0. and step['prot_max']<=config0['atom_cap']
                    assert step['dT_bound_A']<=.2 and step['dR_bound_rad']<=.12
                    assert step['reverse']==v['streams']['reverse'][step['k']] and step['native_frame']==v['streams']['native_frame'][step['k']]
                    assert np.isfinite([step[n] for n in names]).all()
                    wf.writerow(dict(slot=i,id=j['id'],seed=j['seed'],**{k:step[k] for k in names}))
                    factors.append(step)
                totals['adopted']+=o['adopt']
            else:assert not o['suffix'] and not o['adopt']
            if o.get('deco',{}).get('actions')!=q.get('deco',{}).get('actions'):changes.append(i)
            common={k:j[k] for k in ('accepted','attempts','first_ok','proposal_s','proposal_failures','layout_total')}
            j.update(method='Base',arm='Base',geometry=checks['geometry'][i]['geometry'],links=checks['geometry'][i]['links'],
                     standalone_s=j['total_backend_s'],original_method=NAME)
            for x in (v,u):
                assert all(x[k]==j[k] for k in ('id','slot','pocket','seed','bag'))
                y=x['output']
                x.update(common);y['backend']=1
                x['total_backend_s']=x['standalone_s']+x.get('secondary_seconds',0.)
                assert y['strict']==int(y['success'] and y['added']>0)
                assert y['bare_success']==y['success']
                if y['success']:
                    assert not any(y['final_contacts'][z] for z in ('new_protein','new_intra','protein','intra','added_angles_lt85'))
                    assert y['deco']['chiral_nonzero']==y['deco']['occupied_edits']==0
                    if x is u:assert x['geometry']['full']['pairs75']==x['geometry']['bare']['pairs75']
                assert all(sha(BIG/f['path'])==f['sha256'] for f in x['files'].values())
            for x in (j,v,u):emit(file,x)
            placement=root/str(i)/'placement.pt'
            last.append(dict(slot=i,shared_probability_input=sha(placement) if placement.exists() else None,
                bare=v['files'].get('bare',{}).get('sha256'),terminal=(o['suffix'] if o['adopt'] else raw).get('terminal')))
    assert len(factors)==sum(x['force']['protein_steps'] for x in rows[::2])
    (R/'FORCE_STEPS.csv.gz').write_bytes(gzip.compress(buf.getvalue().encode(),mtime=0))
    totals.update(dict(steps=len(factors),scaled=sum(s['factor']<1 for s in factors),contacts=sum(s['prot_active'] for s in factors),
                       degenerate=sum(s['prot_degenerate'] for s in factors),atom_caps=sum(s['prot_atom_cap'] for s in factors)))
    write('FORCE_CHECK.json',dict(passed=True,totals=totals,maxima={k:max(x[k] for x in factors) for k in ['dT_bound_A','dR_bound_rad','prot_max','prot_dummy_force']},
        protected_main=main_success,main_losses=0,shared=last,action_change_slots=changes,extra_diffusion_D2=0,
        steps_sha=sha(R/'FORCE_STEPS.csv.gz'),tasks_sha=sha(result)))
    state('1复核','已逐步核验 A3 受力、原主轨保护和 D0/D2 共用坐标与概率')
if __name__=='__main__':stop('1复核',merge)
