"""Read-only reconciliation, report generation and final checksums after GPU exit."""
from verify_run import verify_job
from report_b import build_report,phase1_report
from pocket_ci import paired_gain
from audit import *
import subprocess

def finalize():
    state=read('STATE.json')
    assert state['phase'] in ('gpu_complete','complete')
    r=read('RESULTS_C1B.json')
    post=verify_job(r)
    save('POSTFLIGHT.json',post)
    r['postflight']=post
    r['phase1']=dict(first_arm_reproduced=read('PHASE1_CALIBRATION_32.json')['first_arm_reproduced'],
        source='PHASE1_CALIBRATION_32.json',sha256=post['phase1_sha256'])
    if (job/'POCKET_CI.json').exists():
        ci=read('POCKET_CI.json')
        for filename,h in ci['sha256'].items():assert sha(big/filename)==h
        for name in ('reference_ablation','ablation'):
            for mode,v in ci[name]['0.05'].items():
                for stat,value in v['all'].items():
                    assert abs(r[name]['0.05'][mode]['all'][stat]-value)<1.e-10
        r['pocket_bootstrap']=ci['ci']
    elif 'pocket_bootstrap' not in r:r['pocket_bootstrap']=paired_gain(r)
    phase1_report()
    report=build_report(r)
    save('RESULTS_C1B.json',r)
    save('REPORT_V6_2D_LINKER_ZH.md',report)
    state.update(phase='complete',verified_at=now(),postflight=True,gpu_process_released=True)
    save('STATE.json',state)
    log=(job/'LIVE_PROGRESS.md').read_text()
    if '## 验收完成' not in log:
        save('LIVE_PROGRESS.md',log+f"\n## 验收完成\n\n{now()}　通过逐步日志、验证集和配对轨迹核验，GPU 进程已退出。详见 [中文报告](REPORT_V6_2D_LINKER_ZH.md)。\n")
    paths=sorted(p for p in job.rglob('*') if p.is_file() and (job/'tmp') not in p.parents and p!=job/'ARTIFACTS.sha256')
    assert all(not p.is_symlink() and p.stat().st_size<25000000 for p in paths)
    save('ARTIFACTS.sha256',''.join(f'{sha(p)}  {p.relative_to(job)}\n' for p in paths))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=job,check=True)
    print(f'{now()} verified {len(paths)} files',flush=True)
if __name__=='__main__':finalize()
