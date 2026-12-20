from guard72 import *
REQUIRED='''CONFIG.json SPLIT_AUDIT.json UNIT_TESTS.json VAL_METRICS.jsonl CALIBRATED_THRESHOLDS.json TASKS.jsonl SCORING.json
PAIRED_CI.csv CASE_INDEX.json FROZEN_AFTER.json STATE.json LIVE_PROGRESS.md REPORT_V7_2_FRAG_EDITOR_ZH.md VALIDATION.svg PAIRED_EFFECTS.svg
best_critic_editor.pt SUMMARY.json LEDGERS.jsonl MINING.json MINING.jsonl DECISION_LOCK.json PANEL_TESTS.json INPUT_LOCK.json POOLS.json
DEVICE.json DONE_0.json DONE_1a.json DONE_1.5.json DONE_1.json DONE_2_gpu.json DONE_2.json DONE_3.json NEXT_CODE.sha256 CPU_CODE.sha256'''.split()
def archive():
    require((R/'DONE_3.json').is_file() and not (R/'STOP.json').exists(),'not ready')
    require(read('UNIT_TESTS.json')['passed'] and read('PANEL_TESTS.json')['regressions']==0,'gates')
    require(read('DECISION_LOCK.json')['tasks']==read('SCORING.json')['decision_sha']==sha(R/'TASKS.jsonl'),'decision archive')
    require(read('CALIBRATED_THRESHOLDS.json')['sha']==sha(R/'best_critic_editor.pt'),'checkpoint archive')
    f=read('FROZEN_AFTER.json')
    require(f['before']==f['after'] and f['assets']==check_inputs(),'frozen final hashes')
    pending=sys.argv[-1]=='pending'
    if pending:state('3','本地归档完整，网络或推送异常，待推送','PENDING_PUSH',remote='zwy721/sigmadesign_v6',branch='main')
    elif read('STATE.json')['status']!='COMPLETED':state('3','实验及复核完成，已封存本轮交付物','COMPLETED',remote='zwy721/sigmadesign_v6',branch='main')
    for listfile in ('NEXT_CODE.sha256','CPU_CODE.sha256'):
        subprocess.run(['sha256sum','--quiet','-c',listfile],cwd=R,check=True)
    names={R/p for p in REQUIRED}
    for mask in ('code/*.py','code/*.sh','cases/slot_*/*.sdf'):names.update(R.glob(mask))
    require(all(p.resolve().is_relative_to(R) and not p.is_symlink() and p.is_file() and p.stat().st_size>0 for p in names),'incomplete archive')
    write('ARTIFACTS.sha256',''.join(f'{sha(p)}  {p.relative_to(R)}\n' for p in sorted(names)))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=R,check=True)
if __name__=='__main__':run(archive)
