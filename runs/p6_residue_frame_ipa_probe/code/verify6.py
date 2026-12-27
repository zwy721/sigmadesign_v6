"""Reopen all locked outputs and verify coverage and decision before publication."""
from report6 import *
import math
import torch
from xml.etree import ElementTree

def main():
    sel=check_selection()
    safe.PHASE='score'
    hook=test_boundary()
    fixed(CKPT,SIGMA_SHA);fixed(P5/'SPLIT_AUDIT.json',P5SHA)
    a=read('SPLIT_AUDIT.json');gate=read('GATE0_P6.json')
    c=read('CONFIG.json')
    fixed(R/'SPLIT_AUDIT.json',c['split_sha'])
    for p,h in [('sets',a['set_digest']),('graphs',a['p5_graph_digest']),('blind/records',a['blind_digest']),('stream',a['sampling']['digest'])]:
        fixed(PW/(p+'.json'),h)
    fixed(W/'graphs.json',a['graph_digest'])
    check(a['passed'] and not a['official_access'] and a['dummy']==a['template_delta']==0 and
          all(not any(r.values()) for r in a['intersections'].values()),'split')
    check(gate['passed'] and len(gate['arms'])==3 and len(c['calibration']['batches'])==8 and
          c['calibration']['weighted_ratio']==.25,'Gate-0')
    check(not any(R.glob('STOP*.json')),'stop latch')
    complete=read(W/'complete.json')
    fixed(LOCK,complete['selection'])
    runs={}
    for arm,info in sel['arms'].items():
        d=work(arm)
        fixed(d/'gate.json',c['arms'][arm]['gate_sha'])
        g=read(d/'gate.json')
        check(g==gate['arms'][arm] and g['all_reachable'] and g['reachable_nonzero']==g['parameters'],'coverage')
        check(len(g['initial'])==len(g['after_disposable_projection_step'])==9 and
              all(max(r['SigmaDock_orig'].values())<=1.e-5 for r in g['initial']) and
              all(max(r['force'],r['scalar'])<1e-4 for r in g['initial']+g['after_disposable_projection_step']),'symmetry')
        devices=[]
        for phase in ('gate','train','replay'):
            o=read(d/f'device_{phase}.json')
            check(o['selftest'] and o['physical'] in GPUS and o['uuid']==UUID[o['physical']]=='GPU-'+o['runtime_uuid'].removeprefix('GPU-'),'physical UUID')
            devices.append(o)
        for step in STEPS:
            poses=read(d/f'val_{step}.json')
            check([r['id'] for r in poses]==a['validation'] and len(poses)==24,'selector coverage')
            v=next(q for q in read(d/'curves.json') if q['step']==step)
            check(v['FP32'] and v['ema']==bool(step) and v['median']==np.median([r['rmsd'] for r in poses]),'validation statistic')
        doc=torch.load(d/'progress.pt',map_location='cpu',weights_only=False)
        hist=np.asarray(doc['history'])
        check(doc['step']==16000 and doc['config']==sel['config'] and hist.shape==(16000,13)
            and np.isfinite(hist).all() and np.array_equal(hist[:,0],np.arange(1,16001)),'training history')
        del doc
        fixed(d/'done.json',complete['arms'][arm])
        files=read(d/'done.json')['files']
        check(len(files)==309*(1+(arm==sel['winner'])),'blind records')
        for name,h in files.items():fixed(W/'replay'/name,h)
        runs[arm]=dict(devices=devices,timing=read(d/'timing.json'),step=info['selected']['step'],selected=info['sha256'],
                     blind=len(files),training_steps=len(hist),progress=sha(d/'progress.pt'))
    check(len(read(work(ARMS[2])/'frozen.json'))==948,'frozen 948')
    dec=read('DECISION_LOCK.json')
    fixed(LOCK,dec['selection_sha'])
    for p,k in [('SUMMARY','summary'),('PAIRED_CI','paired'),('POSES','poses')]:fixed(R/(p+'.csv'),dec[k+'_sha'])
    rows=read(W/'metrics.json')
    check(len(rows)==1545 and len(list(csv.DictReader((R/'POSES.csv').open())))==1545,'metrics')
    summary,ci=summarize(rows,a['panels'],[BASELINE,*ARMS,sel['winner']+'_40'])
    expected=decision(sel['winner'],summary)
    check(all(dec[k]==v for k,v in expected.items()) and dec['winner']==sel['winner'] and
          len(summary)==45 and len(ci)>400 and all(math.isfinite(v['DockQ']) for v in summary),'decision')
    ElementTree.parse(R/'CURVES_P6.svg')
    check(dec['result'] in (R/'REPORT_P6_RESIDUE_FRAME_ZH.md').read_text(),'report')
    check(not any(p.stat().st_size and read(p).get('task')==R.name for p in LOCKS.glob('gpu_*.lock')),'orphan lock')
    write('VALIDATION.json',[json.loads(v) for v in MONITOR.read_text().splitlines()])
    if (W/"cartesian.json").exists():
        q=read(W/"cartesian.json")
        check(all(max(r["force"],r["scalar"])<1e-4 for a in ARMS for r in q[a]["tests"]),"Cartesian residuals")
        write("CARTESIAN.json",q)
    write('FINAL_CHECKS.json',dict(passed=True,decision=sha(R/'DECISION_LOCK.json'),winner=sel['winner'],result=dec['result'],
        arms=runs,train=28211,validation=24,blind_unique=103,poses=len(rows),summary=len(summary),ci=len(ci),
        P5_audit=P5SHA,stream=a['sampling']['digest'],official_access=False,hook_denials=hook,blind_selection=sha(LOCK),
        C_frozen=948,seed=642011,bootstrap=2000,fit_sha=sha(R/'code/FIT.sha256'),blind_sha=sha(R/'code/BLIND.sha256')))
    names=['.gitignore','SPLIT_AUDIT.json','GATE0_P6.json','CONFIG.json','VALIDATION.json','SELECTION_LOCK.json',
           'DECISION_LOCK.json','FINAL_CHECKS.json','RECOVERY.json','SUMMARY.csv','PAIRED_CI.csv','POSES.csv',
           'CURVES_P6.svg','REPORT_P6_RESIDUE_FRAME_ZH.md']
    if (R/"CARTESIAN.json").exists():names.append("CARTESIAN.json")
    names+=['code/'+p.name for p in (R/'code').iterdir() if p.suffix in ('.py','.sh','.sha256')]
    check(all((R/n).is_file() and not (R/n).is_symlink() and (R/n).stat().st_size<1000000 for n in names),'lightweight files')
    write('ARTIFACTS.sha256',''.join(sha(R/n)+'  '+n+'\n' for n in sorted(names)))
    status('VERIFIED',passed=True,result=dec['result'])
if __name__=='__main__':guard(main)
