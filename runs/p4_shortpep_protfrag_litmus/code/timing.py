"""Compute comparable update windows from program journals. Only called after the decision lock."""
from p3core import *
from datetime import datetime

def journal(root):
    check(safe.PHASE=='blind','timing after lock')
    return [json.loads(r) for r in (root/'logs/gpu.log').read_text().splitlines() if r.startswith('{"stage":')]

def ts(v):
    return datetime.fromisoformat(v['time']).timestamp()

def windows(root):
    events=journal(root)
    validated={v['step']:ts(v) for v in events if v['stage']=='VALIDATED'}
    train={v['step']:ts(v) for v in events if v['stage']=='TRAIN'}
    check(len(validated)==7 and len(train)>=120,'timing rows')
    update=[train[i+1000]-validated[i] for i in range(0,6000,1000)]
    first=next(ts(v) for v in events if v['stage']=='VALIDATING' and not v['step'])
    lock=next(ts(v) for v in events if v['stage']=='LOCKED')
    released=next(ts(v) for v in events if v['stage']=='RELEASED')
    final_blind=max(ts(v) for v in events if v['stage']=='BLIND')
    start=next(ts(v) for v in events if v['stage']=='CPU_GATE_VERIFIED' or v['stage']=='GATE_PASS')
    return dict(windows_s=update,training_s=sum(update),update_ms=sum(update)/6,
                step0_validation_to_lock_s=lock-first,final_replay_s=released-final_blind,
                gate_to_release_elapsed_s=released-start,peak_train_GiB=max(r['peak_GiB'] for r in events if r['stage']=='TRAIN'))
def timing(hist):
    prev,now=windows(P3),windows(R)
    f=read(W/'fit_time.json')
    complete=read(W/'completed.json')
    audit=read('SPLIT_AUDIT.json')
    check(np.isfinite(hist).all() and np.all(hist[:,6]>=hist[:,5]),'nonfinite timing')
    gate=next(e for e in journal(R) if e['stage']=='ACTIVE')
    check(gate['TF32'] and not gate['deterministic'] and gate['trainable']==948,'TF32')
    def stats(x):
        return dict(mean_ms=float(x.mean()*1000),p50_ms=float(np.median(x)*1000),p95_ms=float(np.quantile(x,.95)*1000))
    out=dict(reference='Wall clock between VALIDATED j and TRAIN j+1000. Includes prefetch waits and periodic saves. Does not include the next validation.',
             precision=dict(train='TF32, fixed seeds, deterministic algorithms disabled, no AMP',val_and_eval='strict deterministic FP32'),
             P3=prev,P4=now,speedup=prev['update_ms']/now['update_ms'],
             training_with_validation_speedup=prev['step0_validation_to_lock_s']/now['step0_validation_to_lock_s'],
             update_only=stats(hist[:,6]),data_wait=stats(hist[:,5]),wait_fraction=float(hist[:,5].sum()/hist[:,6].sum()),
             admission_cpu_s=audit['elapsed_seconds'],validation_s=f['validation_seconds'],
             update_target_40min=now['training_s']<=2400,targets_met_1h=(now['gate_to_release_elapsed_s']+audit['elapsed_seconds'])<=3600,
             slots=complete['counts'],P3_caveat='Gate-to-release elapsed includes its recovery gap. Compare only matched update windows and step 0 through selection.',
             telemetry='Wall-clock DataLoader next() including pinning and IPC. This is not a direct GPU utilization measurement.')
    write('TIMING.json',out)
    return out
