"""Final release manifest. Certifies measurement checks, independently of method performance."""
from probes import *
from collections import defaultdict
def csvfile(name):
    with (R/name).open() as f:return list(csv.DictReader(f))
def hashed(f):return {str(x.relative_to(R)):sha(x) for x in sorted(f)}
def main():
    check(read(B/'RUN_AUDIT.json')['passed'] and read(B/'GENERATION.json')['passed'],'run integrity')
    a=read('task1a/CHECKS.json')
    check(a['passed'] and a['candidates']==600 and a['PB_disagreements']==0 and a['max_delta']<1.e-5,'A')
    p='task1a/PB308_M25_10A_'
    r=csvfile(p+'PER_COMPLEX.csv')
    check(len(r)==600 and {(x['id'],int(x['seed'])) for x in r}==set(itertools.product(a['cases'],range(20))),'sample count')
    for x in r:check(abs(float(x['mixed'])+float(x['vinardo'])*float(x['pb5'])**4)<1.e-9,'PB5')
    summary=csvfile(p+'SUMMARY.csv')
    paired=csvfile(p+'PAIRED.csv')
    check(len(summary)==24 and len(paired)==180,'aggregation')
    for t in summary:
        rows=[x for x in paired if x['selection']==t['selection'] and t['bin'] in ('all',x['bin'])]
        check(len(rows)==int(t['cases']) and sum(int(x['new_joint']) for x in rows)==int(t['joint_n']),'paired count')
    t,=[x for x in summary if x['bin']=='all' and x['selection']=='Vinardo-PB5']
    check(int(t['joint_n'])==17 and int(t['orig_only'])+int(t['both_pass'])==19,'headline')
    slots=csvfile('task1b/SLOTS.csv')
    ci=csvfile('task1b/BOOTSTRAP.csv')
    tests=read(B/'SCORING_PROTOCOL.json')['tests']
    check(len(tests)==22 and len(ci)==2*2*9*23,'analyses')
    panels=load_panels()
    check(len(slots)==1080 and {(x['panel'],int(x['slot']),int(x['arm'])) for x in slots}==
        {(x['panel'],x['slot'],i) for g in panels for x in g for i in range(6)},'complete cells')
    check(all(int(x['draws'])==2000 for x in ci if x['metric'] in ('joint','success','time_s')),'bootstrap')
    for x in slots:
        if int(x['pb_evaluable']):
            check(int(x['pb_pass'])==all(int(x[k]) for k in tests),'PB22')
            for k in ('Score','Min','Dock','QED','SA_norm'):
                if x[k]:check(math.isfinite(float(x[k])),'energy')
                else:check(k in ('Score','Min','Dock') and x['dock_status' if k=='Dock' else 'score_status']!='OK','missing energy')
        check(int(x['joint'])==int(x['success'])*int(x['pb_pass'] or 0),'joint')
    q=read(B/'SCORED.json')
    check(q['complete'] and q['unique']==len({(x['pocket'],x['world_sha']) for x in slots if x['world_sha']}),'throughput')
    z=csvfile('task1b/SUMMARY.csv')
    check(len(z)==24 and len(csvfile('task1b/PB22_FAILURES.csv'))==48,'tables')
    for y in z:
        if y['policy']=='direct':
            rr=[x for x in slots if x['arm']==y['arm'] and x['panel']==y['panel']]
            check(len(rr)==90 and sum(int(x['success']) for x in rr)==int(y['success']) and sum(int(x['joint']) for x in rr)==int(y['pb_e2e']),'summary join')
    par=read(B/'REPLAY.json')
    check(len(par)==90 and all(x['archive_byte_parity'] and x['R1_byte_parity'] and not x['historical_input_equal'] for x in par),'archive scope')
    report=R/'REPORT_STAGE1_PROBES_ZH.md'
    check(report.stat().st_size>2000 and all(v in report.read_text() for v in ['R1','0/90','56.67','63.97','B-1','PB','95%']),'report')
    decision=read('DECISION.json')
    allow=[report,R/'.gitignore',R/'DECISION.json']
    for directory in ['code','task1a','task1b']:
        for f in (R/directory).iterdir():
            if f.is_dir():continue
            check(not f.is_symlink() and f.suffix in {'.py','.sh','.sha256','.csv','.json'} and f.stat().st_size<1000000,'lightweight '+f.name)
            allow.append(f)
    c=dict(passed=True,scope='Protocol, matched inputs, checksums, completeness and reporting. See decision for efficacy.',
         checkpoint_sha256=W_SHA,training_steps=0,TF32=False,deterministic_FP32=True,official100_access=False,
         overlap=read(B/'ASSETS.json')['subset_overlap'],canaries=boundary_tests(),task1a=a,task1b=dict(slots=1080,primary=720,
         diagnostic=360,PB_checks=len(tests),scored=q,bootstrap_seed=642011,draws=2000,units='pocket',
         R1_same_input_independent_replay=90,historical_same_input_replay=90,historical_R1_equal_bags=0,
         direct_R1_historical_parity='not comparable: all 90 input bags differ',preflight=read(B/'PREFLIGHT.json')['passed'],
         max_dT_A=max(float(x['dT_bound_A']) for x in slots),max_dR_rad=max(float(x['dR_bound_rad']) for x in slots)),
         decision=decision,files=hashed(allow))
    write('FINAL_CHECKS.json',c)
    write('ARTIFACTS.sha256',''.join(f'{h}  {f}\n' for f,h in hashed([*allow,R/'FINAL_CHECKS.json']).items()))
    print('FINAL_CHECKS passed',c['passed'])
if __name__=='__main__':main()
