"""Join immutable generation journals to post hoc, structure-keyed measurements."""
from inputs33 import *
from geometry33 import inspect_world
from tables33 import (csv_text,derive,FAIL,REJECT,CLASH,ENERGY,CHEM,PAIRS,SEED,N)
import math
from functools import lru_cache

REPORT='REPORT_M33_CLASH_ABLATION_ZH.md'
PROTOCOL=read(B/'SCORING_PROTOCOL.json')
TESTS=PROTOCOL['tests']
BOX=read(B/'BOXES.json')
FIELDS=('initial','main_terminal','terminal','trace','suffix_trace','main_rng','suffix_rng','probs_sha256',
        'bare_sha256','world_sha256','main_success','native_trigger','W','W_success','selected','selection','active_steps')

@lru_cache(None)
def external(h,world):
    if not world:
        return dict(pb_evaluable=0,PB22=0,pb_missing='no_molecule',score_status='NA',dock_status='NA',
            **dict.fromkeys(TESTS+list(ENERGY+CHEM)))
    p=TMP/'energy'/digest([h,world])
    pb=read(p/'pb.json')
    v=read(p/'result.json')
    check(pb['source']==world and pb['receptor']==BOX[h]['protein'],'scoring join')
    fixed(p/'raw.sdf',pb['sdf'])
    fixed(p/'mol.sdf',pb['ligand'])
    fixed(p/'receptor.pdbqt',BOX[h]['pdbqt'])
    for name,checksum in v['hashes'].items():fixed(p/name,checksum)
    check(all(read(p/'score_plan.json')[k]==BOX[h][k] for k in ['center','size']),'box')
    t=pb['tests']
    check(list(t)==TESTS and len(t)==22 and all(x in (1,0,None) for x in t.values()),'tests')
    check(pb['passed']==int(all(x==1 for x in t.values())),'missing PB check')
    values={k:v[k] for k in ENERGY}|{k:pb[k] for k in CHEM}
    check(all(x is None or math.isfinite(x) for x in values.values()),'invalid external score')
    return dict(pb_evaluable=1,PB22=pb['passed'],pb_missing='|'.join(k for k,x in t.items() if x is None),
                score_status=v['score_status'],dock_status=v['dock_status'],**t,**values)

def flatten(r,a):
    x=read(folder(r,a)/'summary.json')
    check((x['arm'],x['panel'],x['slot'],x['initial'])==(a,r['panel'],r['slot'],r['prior_sha']),'assignment')
    q=x['row']['output']
    check(q['strict']==int(q['success'] and q['added']>0),'strict')
    for f in x['row']['files'].values():fixed(TMP/f['path'],f['sha256'])
    check(x['world_sha256']==x['row']['files'].get('full',{}).get('sha256',''),'world path')
    if not x['world_sha256']:check(not q['success'] and not q['valid_final'],'missing final mol')
    ext=external(r['pocket'],x['world_sha256'])
    out=dict(panel=r['panel'],arm=a,name=NAMES[a],slot=r['slot'],pocket=r['pocket'],seed=r['seed'],k=len(r['bag']),
        success=q['success'],strict=q['strict'],added=q['added'],bare_success=q['bare_success'],status=q['status'],
        failure='|'.join(q['failure']),joint=int(q['success'] and ext['PB22']),
        **{k:int(k in q['failure']) for k in FAIL},**ext,**{k:x[k] for k in FIELDS},
        extra_trigger=int(x['W']>x['native_trigger']),**{k:x['rejected'].get(k,0) for k in REJECT},
        **inspect_world(r,x),**x['metrics'],**{'raw_'+k:v for k,v in x['raw_metrics'].items()},**x['peak'])
    check(out['active_steps']==(11 if a==3 else 0),'inter switch')
    if a==0:
        ref=r['ref']
        check((out['initial'],out['world_sha256'],out['terminal'])==
              (ref['initial'],ref['world_sha'],read(old(r)/'0/summary.json')['row']['terminal']),'replay hashes')
        check(out['success']==int(ref['success']) and out['joint']==int(ref['joint']),'baseline PB22')
        check(out['pb_evaluable']==int(ref['pb_evaluable']),'evaluable')
    return out

def verify(rows,data,scores,gate,tables):
    keys={digest([r['pocket'],r['world_sha256']]) for r in rows if r['world_sha256']}
    check(len(keys)==scores['n'] and digest(sorted(keys))==scores['keys'],'deduplication')
    counts={}
    for p in EXPECTED:
        subset=[r for r in rows if r['panel']==p and r['arm']==0]
        counts[p]=[sum(r[k] for r in subset) for k in ['success','joint']]
        check(tuple(counts[p])==EXPECTED[p],'counts')
    diff=Counter()
    for i,r in enumerate(data):
        x,y,z,m=[rows[180*a+i] for a in range(4)]
        check(all(x[k]==y[k] for k in FIELDS if k!='world_sha256'),'common generation')
        check(all(x[k]==z[k] for k in ('main_terminal','main_rng','trace','main_success')),'shared main')
        check(x['bare_success']<=z['bare_success'] and all(t['main_success']<=t['bare_success'] for t in (z,m)),'protection')
        for t in (z,m):
            eligible=not t['disconnected']
            awake=eligible and (not t['main_success'] or t['raw_E_total']>0)
            check(t['W']==int(awake),'W trigger')
            check(t['clash_pairs']==sum(t[k] for k in ('pairs_prot_rvdw78','pairs_hop3_rvdw75','pairs_hop4_rvdw80')),'clash sum')
            if t['main_success'] and not t['W_success']:
                check(t['main_terminal']==t['terminal'],'raw fallback')
            if not t['main_success'] and t['W_success']:
                check(t['bare_success'] and t['selected']=='M2_OPEN_W1_UNCOND','W rescue')
            if t['main_success'] and t['W_success'] and t['selected']=='M2_OPEN_W1_UNCOND':
                check((t['clash_pairs'],t['E_total'])<(t['raw_clash_pairs'],t['raw_E_total']),'lexicographic risk')
        if x['pb_evaluable']:
            for k in TESTS:
                expected=r['ref'][k]
                if ('' if x[k] is None else str(x[k]))!=expected:diff[k]+=1
            for k in ENERGY:
                if x[k]!=(float(r['ref'][k]) if r['ref'][k] else None):diff[k]+=1
    check(not diff,'baseline per-check or Vina replay mismatch '+str(diff))
    def maximum(k):return max(row[k] for row in rows)
    peak={k:maximum(k) for k in ['dT_bound_A','dR_bound_rad','residual','intra_max','peak_over_cap']}
    check(peak['dT_bound_A']<=.2 and peak['dR_bound_rad']<=.12 and peak['residual']<1.e-5 and peak['peak_over_cap']<=2,'force guards')
    check(sum(x['active_steps'] for x in rows)==1980,'active step total')
    check(len(rows)==720 and len(data)==180 and len(TESTS)==22 and gate['off_D2_slot0']['passed'],'coverage')
    check(len(tables['PB22_PER_CHECK_M33'])==176,'per check')
    check(all(t['valid_draws']==N for t in tables['PAIRED_CI_M33'] if t['metric']=='e2e_PB22'),'CI coverage')
    per_arm=[]
    for a in range(4):
        block=rows[180*a:180*(a+1)]
        w=sum(t['W'] for t in block)
        per_arm.append(dict(arm=a,slots=len(block),W=w,main_reused=a!=3,suffix_shared=a==1,
             native_rng_steps_verified=17*180+9*w,inter_active_forces=sum(t['active_steps'] for t in block),
             rejected_trials={k:sum(t[k] for t in block) for k in REJECT},
             no_output=sum(not t['pb_evaluable'] for t in block),
             with_molecule_missing_checks=sum(bool(t['pb_missing']) and t['pb_evaluable'] for t in block),
             complete_molecules=sum(t['pb_evaluable'] for t in block),energy_n={k:sum(t[k] is not None for t in block) for k in ENERGY}))
    return dict(passed=True,slots=len(rows),training_steps=0,reselection=False,canaries=gate['canaries'],
        frozen_changed=0,gate0=sha(R/'GATE0.json'),replayed=counts,replay_all_test_and_energy_differences=dict(diff),
        unique_pocket_world=len(keys),scored_keys_sha256=scores['keys'],external=PROTOCOL|dict(workers=56,cpu_schedule=scores.get('schedule','32 primary + up to 24 keyed backfill')),
        force_maxima=peak,arms=per_arm,bootstrap=dict(pockets=30,seeds_per_pocket=3,repetitions=N,seed=SEED,
        comparisons=PAIRS,method='paired percentile; resample sorted pockets with replacement'),
        bare_regressions_A2_vs_A0=0,protected_native_rescues=sum(t['selection']=='protect_native_W_rescue' for t in rows),
        final_world_geometry=dict(tolerance_A=1.e-5,remaining_added_clash_slots_arms_1_to_3=sum(x['added_conflict'] for x in rows if x['arm'])),
        n_rows={k:len(v) for k,v in tables.items()})

def manifest():
    files=['.gitignore','SLOTS_M33.csv','SUMMARY_M33.csv','PB22_PER_CHECK_M33.csv','PAIRED_CI_M33.csv',
           'GATE0.json','FINAL_CHECKS.json',REPORT]
    for p in sorted((R/'code').iterdir()):
        if p.name=='__pycache__':continue
        check(p.suffix in ('.py','.sh') and not p.is_symlink(),'source file')
        files.append(str(p.relative_to(R)))
    check(all((R/k).is_file() and not (R/k).is_symlink() for k in files),'file set')
    write('ARTIFACTS.sha256',''.join(f'{sha(R/k)}  {k}\n' for k in files))

def main():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and boundary_tests()==6,'CPU')
    data=panels()
    gate=read('GATE0.json')
    inf=read(TMP/'inference.json')
    scores=read(TMP/'scored.json')
    check(inf['complete'] and inf['gate']==sha(R/'GATE0.json') and scores['complete'],'completion')
    check(gate['passed'] and gate['canaries']==6 and gate['frozen_original']==3205 and gate['frozen_changed']==0,'Gate-0')
    fixed(EMA,INTER_SHA)
    fixed(START,W_SHA)
    rows=[flatten(r,a) for a in range(4) for r in data]
    text=csv_text(rows)
    tables=derive(text)
    checks=verify(rows,data,scores,gate,tables)
    write('SLOTS_M33.csv',text)
    for name,table in tables.items():write(name+'.csv',csv_text(table))
    from report33 import render
    write(REPORT,render(tables,checks,rows))
    write('FINAL_CHECKS.json',checks)
    manifest()
    print('VERIFIED',checks['slots'],checks['unique_pocket_world'])
if __name__=='__main__':main()
