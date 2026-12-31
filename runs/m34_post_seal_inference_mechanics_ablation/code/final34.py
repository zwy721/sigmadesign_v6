from ledger import *
from baseline import verify
from flat import test
from physics import metal_test
from importlib.metadata import version

def locks():
    h={M:'ffce35ec85c0d0a89356ca7e941c9532f2769cc851b3b9c43fc7cfba0b7901b2',
       C:'ac4440f21e4817a7b786f68f8432d96e17dda1a364adbacce6001aa712c3973e',
       D:'e9a768054355406338a9819a71811ba8a61d17ba003a6c8fea6f0dbc89234ffb',
       M29:'7ca90c9d0c0a15671dbb4f33a51af29691c1e497822ee38a60b73fa101888ae4',
       V6/'runs/m33_zero_train_clash_ablation':'b5eec32be092607e26dafc5ac2d37b997f2270096e0f7335e3f5858c197729ec'}
    for root,val in h.items():fixed(root/'ARTIFACTS.sha256',val)
    for root,n in [(C,'routing'),(C,'mechanisms'),(D,'physics'),(D,'edm'),(M,'network')]:
        fixed(R/'code'/(n+'.py'),sha(manifest(root,'code/'+n+'.py')))
    fixed(START,W_SHA)
    return {k.name:v for k,v in h.items()}

def queues(phase,n):
    job=read(TMP/(phase+'_complete.json'))
    check(len(job['hashes'])==job['tasks']==n,'GPU coverage')
    seconds=0.
    for i,h in enumerate(job['hashes']):
        path=BL/'queue'/phase/f'{i}.json'
        fixed(path,h)
        v=read(path)
        check(v['index']==i and v['landlock'],'GPU isolation')
        seconds+=v['seconds']
        if phase=='pb':
            check(digest([read(pred(k,s,a)/'pred.json') for k,s in v['job'] for a in (['repel'] if s<20 else ['base','repel'])])==v['output'],'batch receipt')
    return seconds
def part_a():
    check(read(EV/'cd_done.json')['rows']==2000,'CPU coverage')
    c=Counter()
    c['worker_seconds']=queues('cd',2000)
    rows=[new_cd(i,c) for i in range(2000)]
    c['new_slots']=len(rows)
    c['remaining_added_clash_slots']=sum(r['added_conflict'] for r in rows)
    c['passed']=c['remaining_added_clash_slots']==0
    check(c['passed'],'added clash')
    rows+=history()
    write('SLOTS_CD100_M34.csv',text(rows))
    for k,table in cd_tables(getrows(text(rows)),TESTS).items():write(k+'.csv',text(table))
    write(EV/'part_a.json',dict(c))
    return dict(c)

def part_b():
    check(read(EV/'redock_done.json')['n']==49120,'PB coverage')
    tests=read(EV/'redock_done.json')['tests']
    checks=Counter()
    checks['worker_seconds']=queues('pb',655)
    archive=archive_pb()
    panel=read(manifest(M,'PB_PANEL.json'))
    comp=read(manifest(M,'PB_VINARDO_COMPAT.json'))['affected']
    sealed=read(BL/'ranking_complete.json')
    rows=[]
    for case in panel:
        k=case['id']
        fixed(SEAL/(k+'.json'),sealed[k])
        case['modified']=int(k in comp)
        rows.extend(pbcase(case,archive,checks,tests))
    check(checks['paired_priors']==12280 and checks['InChIKey_matches']==24560,'pairs')
    check(checks['raw_archive']==6140 and not checks['energy_differences'] and not checks['p5_differences'],'baseline')
    for mode in ['raw','min']:
        check(checks[mode+'_candidates']==24560 and checks[mode+'_top1_missing']==0,'Oracle')
    checks['recovered_top1']+=0
    check(len(rows)==307*30,'methods')
    check(all(sum(x['joint'] for x in rows if x['method']==k and x['mode']==m)==n for m,k,n in
              [('raw','Arm0',189),('archive','B1_G2',189),('archive','Orig_G1',228)]),'joint controls')
    write('PER_COMPLEX_PB308_M34.csv',text(rows))
    for k,table in pb_tables(getrows(text(rows)),tests).items():write(k+'.csv',text(table))
    check(len(read(BL/'replay_scores.json'))==6140 and all(x['match'] for x in read(BL/'replay_scores.json')),'historical scores')
    audit=dict(checks,passed=True,methods_per_track=14,selected_per_track=307*14,
               exact_oracle='symmetry RMSD for all; complete redock for every hit and selected pose; cached B1 raw 0-19 verified',
               wall_seconds_seal_to_last_eval=read(EV/'redock_done.json')['time']-min(p.stat().st_mtime for p in SEAL.glob('*.json')),
               controls=verify(),stationary=read(EV/'priors.json'),seal_digest=digest(sealed))
    write(EV/'part_b.json',audit)
    return audit

def finalize():
    deps=locks()
    gate=read('GATE0.json')
    check(gate['passed'] and gate['landlock_read_file'] and test()==gate['flat'],'gate')
    check(metal_test(gate['intermolecular_distance'])==gate['coordination'],'metal')
    a,b=part_a(),part_b()
    events=[read(p) for p in sorted((BL/'pinv_audit').glob('*.json'))]
    b['fp32_pinv_fallback']=dict(events=events,affected_matrices=sum(len(q['indices']) for q in events))
    b['identity_recovery_audit']=[dict(id=d.parent.parent.name,arm=d.parent.parent.parent.name,seed=int(d.parent.name),
        **read(d)['identity_recovery']) for d in sorted((BL/'rank').glob('*/*/*/blind.json')) if read(d).get('identity_recovery')]
    gate.update(META,baseline_replay=b['controls'],initial_stationary=b['stationary'],pb10_blind_verified=True,
                flat_test_note='weak distortion below 0.05 A fails nonflat, puckered control passes')
    write('GATE0.json',gate)
    devices=read('DEVICES.json')
    devices['extra']=[read(p) for p in sorted((TMP/'extra').glob('*.json'))]
    devices['completed_batches_by_uuid']={phase:dict(Counter(read(p)['uuid'] for p in (BL/'queue'/phase).glob('*.json'))) for phase in ['gate','cd','pb']}
    write('DEVICES.json',devices)
    main=dict(META,passed=True,dependencies=deps,gate=sha(R/'GATE0.json'),devices=sha(R/'DEVICES.json'),part_a=a,part_b=b,
              PB=version('posebusters'),bootstrap=dict(seed=642011,n=2000),elapsed_wall_seconds=time.time()-devices['leases'][0]['start'])
    check(main['PB']=='0.6.5','PB version')
    for tag,rows in derive(R):check(text(rows)==(R/(tag+'.csv')).read_text(),'independent ledger '+tag)
    write('FINAL_CHECKS.json',main)
    from report34 import render
    write('REPORT_M34_POST_SEAL_ABLATION_ZH.md',render(main))
    files=['.gitignore','REPORT_M34_POST_SEAL_ABLATION_ZH.md','GATE0.json','DEVICES.json','FINAL_CHECKS.json']
    files+=sorted(p.name for p in R.glob('*_M34.csv'))
    check(len(files)==13,'output files')
    files+=sorted(str(p.relative_to(R)) for p in (R/'code').iterdir() if p.suffix in ('.sh','.py'))
    write('ARTIFACTS.sha256',''.join(f'{sha(R/f)}  {f}\n' for f in files))
if __name__=='__main__':
    if sys.argv[1:]==['cd']:part_a()
    else:finalize()
