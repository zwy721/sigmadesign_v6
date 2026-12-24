"""Recompute selection, artifact boundaries, integrity and statistical denominators."""
import safety as s
from safety import *
import ast,math,csv
from collections import Counter
from blind_data import locked,panels,sealed,readrows
from fit_m2 import assess
from model_m2 import load_model
import torch

def validate():
    dec=locked()
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU verifier')
    net=load_model('cpu',True)
    check(all(torch.isfinite(p).all() for p in net.parameters()),'nonfinite checkpoint')
    check(all(getattr(net,name,None) is not None for name in
          ['backbone','linker_head','bag_head','editor_head','deco_head','pep_bag_head','pep_editor_head']),'missing module')
    settings=read('CONFIG.json')
    a=read('SPLIT_AUDIT.json')
    fixed(R/'SPLIT_AUDIT.json',settings['split'])
    fixed(R/'GATE0_M2.json',settings['gate'])
    g=read('GATE0_M2.json')
    check(not a['official_access'] and a['passed'] and a['train']==sum(a['lengths']) and a['val']==38,'split')
    check(not any(sum(v.values()) for group in [a['after'],a['sm']['overlap']] for v in group.values()),'overlap')
    check(g['max_force']<1e-4 and g['max_head']<1e-5 and len(g['smoke'])==5 and g['full_mask']['equal'],'Gate-0')
    v=[json.loads(l) for l in MONITOR.read_text().splitlines()]
    check([r['step'] for r in v]==[0,4000]+3*list(range(6000,18001,2000)),'step coverage')
    check(len(g['ddp'])==2 and all(r['max_diff']==0 for r in g['ddp']),'DDP')
    check(all(r['physical']==5+j and r['stress']['peak_GiB']+8<=r['free_GiB'] for j,r in enumerate(g['devices'])),'device reserve')
    past=[]
    for r in v:
        cp=dict(r);assess(cp,past)
        check(cp==r,'ratio recompute')
        past.append(r)
    candidates=[x for x in v if x['eligible']]
    check((not candidates)==dec['SM_fallback'],'unreported fallback')
    winner=min(candidates or [x for x in v if x['joint_step'] and x['flip_ok']],key=lambda x:(x['excess'],x['score'],x['step'],x['arm']))
    check(winner==dec['winner'] and winner['sha256']==sha(WEIGHT),'winner')
    for shard in ('shard0','shard1','shard2'):
        d=read(W/(shard+'.device.json'))
        check(not d['tf32'] and d['deterministic'] and not d['amp'],'FP32')
        check(read(W/(shard+'.done'))['checkpoint']==dec['sha256'],'replay hash')
    gen=read('GENERATION_LOCK.json')
    fixed(W/'generation_lock.json',gen['sha256'])
    manifest=read(W/'generation_lock.json')
    for p,h in manifest['files'].items():fixed(W/p,h)
    summary=read('SUMMARY_M2.json')
    check(summary['weight']==dec['sha256'] and summary['chosen_for_cross']==gen['winner'],'selection context')
    counts=Counter(x['panel'] for x in map(json.loads,(R/'SLOTS_M2.jsonl').read_text().splitlines()))
    tests=panels()
    short=21
    check(len(tests['LNR'])==21 and len(tests['CPSea'])==19 and counts==dict(
        zip(['1A','1NN','1A3','2A','2B','3','4'],[90,90,90,(short+19)*3,short,short*12,120])),'slot count')
    check(len(summary['case_files'])==6 and max(r['max_error_A'] for r in summary['case_files'])<1.e-4,'case QA')
    check(all(g['paired_available']>0 and g['slots']==30 for g in summary['cross'].values()),'cross-modal pairs')
    with (R/'PAIRED_CI.csv').open() as fh:
        ci=list(csv.DictReader(fh))
    check(all(int(r['draws'])==2000 and int(r['seed'])==642011 and math.isfinite(float(r['delta'])) and
              (not r['lo95'] if int(r['clusters'])==1 else float(r['lo95'])<=float(r['hi95'])) for r in ci),'bootstrap')
    # Independently reconstruct all pocket decisions from the unscored journals.
    picks=read('BEST3_LOCK.json')['picks']
    check(set(picks)==set(tests['LNR']),'non-oracle coverage')
    stage3=[r for r in readrows(R/'SLOTS_M2.jsonl') if r['panel']=='3']
    staged=Counter()
    for k in tests['LNR']:
        raw=[]
        for sd in PEP_SEEDS:
            raw.extend(read(W/'bench'/k/f'generated_{sd}.json'))
        choices=[r for r in raw if r['pipe']=='II' and r['mode']=='A3Pep']
        check(len(choices)==3 and all(not any(z in r for z in ('Score','Min','coverage','aar','native')) for r in raw),
              'pre-score fields')
        def ranking(r):
            return (-r['blind_pass'],-r['geom'],r['max_risk'],r['E85'],r['cut'],r['seed'])
        check(picks[k]==min(choices,key=ranking)['seed'],'Best3 replay')
        check([a['seed'] for a in stage3 if a['id']==k and a['best3']]==[picks[k]],'Best3 slot')
    for r in stage3:
        physical=r['valid'] and r['connected'] and r['cut']<.20 and not (r['flips'] or r['hard_intra'] or r['hard_prot'])
        check(r['success']==(physical and r['coverage']>=.5) and r['strict']==(r['success'] and not r['pairs75'])
              and r['old_center']==(physical and r['center']<4.) and r['blind_pass']==(physical and r['atom_hit']>=.5),
              'raw criteria')
        staged[r['pipe']+'_'+r['mode']]+=r['success']
    check(dict(staged)==gen['comparison'] and max(staged,key=lambda k:(staged[k],k.startswith('II_'),k.endswith('A3Pep')))==gen['winner'],
          'cross policy')
    score=summary['scoring']
    old_rec=read(sealed(M1_ROOT,'SCORING.json'))['receptor_hashes']
    current_rec=score['receptor_hashes']
    check(len(current_rec)==31 and all(old_rec[k]==h for k,h in current_rec.items()),'M1 receptor hash alignment')
    for k,h in current_rec.items():
        folder=W/'vina_pep'/k
        fixed(folder/'receptor.pdbqt',h)
        original=read(M1_ROOT/'.work/vina_pep'/k/'score_plan.json')
        check(all(original[z]==read(folder/'score_plan.json')[z] for z in ('center','size')),'M1 box alignment')
    past_native={r['id']:(r['NativeScore'],r['NativeMin']) for r in readrows(sealed(M1_ROOT,'SLOTS_M1.jsonl'))
                 if r['panel']=='3' and r['group']=='LNR'}
    check(all((r['NativeScore'],r['NativeMin'])==past_native[r['id']] for r in stage3),'M1 native scores')
    check(not (R/'STOP.json').exists(),'stop latched')
    rec=read('RECOVERY.json') if (R/'RECOVERY.json').exists() else []
    write('RECOVERY.json',rec)
    history=[]
    for i in range(3):
        starts={}
        for line in (R/f'logs/shard{i}.log').read_text().splitlines():
            if not line.startswith('{"stage": '):continue
            row=json.loads(line)
            if row['stage']=='SHARD_START':
                starts[row['pid']]=dict(row,stages=[])
                history.append(starts[row['pid']])
            elif row['pid'] in starts and row['stage'] not in starts[row['pid']]['stages']:
                starts[row['pid']]['stages'].append(row['stage'])
    main_cards=sorted({r['card'] for r in history if 'EVAL_C' in r['stages']})
    write('VALIDATION.json',dict(passed=True,checkpoint=dec['sha256'],strict_reload=True,
        eligible=dec['eligible'],fallback=dec['SM_fallback'],posthoc_reselection=False,blind_after_decision=True,
        split_zero=True,official_access=False,step0=True,SE3=True,full_mask=True,smoke=5,
        worst_micro=g['stress']['micro'],AMP=False,eval_deterministic=True,eval_TF32=False,
        recovery_entries=len(rec),slots=counts,release=True,case_pairs=6,ci_rows=len(ci),verified_generation_files=len(manifest['files']),
        train_gpu=[5,6,7],best3_without_reference=len(picks),raw_decisions=len(stage3),
        aligned_receptors=len(current_rec),aligned_native_scores=len(past_native),
        eval_history=history,eval_gpus=main_cards,final_device_per_shard=[read(W/(name+'.device.json'))['physical'] for name in ['shard0','shard1','shard2']],
        SM_baseline='U1 METRICS.jsonl',peptide_baselines='P5 EVAL_P5.json',score_coverage=summary['scoring']))
    allowed=['.gitignore','CONFIG.json','SPLIT_AUDIT.json','GATE0_M2.json','VAL_CURVES.jsonl','RECOVERY.json',
        'BEST3_LOCK.json','SCORING.json','DECISION_LOCK.json','GENERATION_LOCK.json','SLOTS_M2.jsonl','REPORT_M2_CROSSMODAL_ZH.md',
        'CURVES_M2.svg','PAIRED_CI.csv','SUMMARY_M2.json','VALIDATION.json']
    targets=[R/t for t in allowed]+list((R/'cases').glob('*'))+list((R/'code').glob('*'))
    lines=[]
    for p in sorted(targets):
        check(p.is_file() and not p.is_symlink() and p.stat().st_size<10000000 and
              (p.name in allowed or p.suffix in ('.py','.sh','.sdf','.pdb')),'publication whitelist '+p.name)
        if p.suffix=='.py':ast.parse(p.read_text())
        check(not any(t.rstrip()!=t for t in p.read_text().splitlines()),'trailing space '+p.name)
        lines.append(sha(p)+'  '+str(p.relative_to(R)))
    write('ARTIFACTS.sha256','\n'.join(lines)+'\n')
    status('VERIFIED',count=len(lines),ci_rows=len(ci),largest=max(p.stat().st_size for p in targets))
if __name__=='__main__':guard(validate)
