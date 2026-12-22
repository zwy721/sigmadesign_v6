"""Rebuild numeric tables and the submission from the saved CPU artifacts."""
from stats_p2 import *
from verify_edges import run
from plot_p2 import plot
from export_p2 import save_cases
from xml.etree import ElementTree
import ast,subprocess

def package():
    artifacts=[R/'.gitignore',R/'REPORT_P2_INTERFRAG_ZH.md',R/'CURVES_P2.svg',*R.glob('*.json'),
               *(R/'cases').glob('*.sdf'),*(R/'code').glob('*.py'),*(R/'code').glob('*.sh')]
    records=[]
    for f in sorted(artifacts):
        check(f.is_file() and not f.is_symlink() and f.stat().st_size<1000000,'file size or path '+str(f))
        if f.suffix=='.py':ast.parse(f.read_text(),filename=str(f))
        if f.suffix=='.sh':subprocess.run(['bash','-n',str(f)],check=True)
        if f.suffix=='.json':finite_tree(read(f))
        check(f.read_bytes().endswith(b'\n') and not f.read_bytes().endswith(b'\n\n'),'end of file '+f.name)
        check(all(v==v.rstrip() for v in f.read_text().splitlines()),'trailing blanks '+f.name)
        records.append(f'{sha(f)}  {f.relative_to(R)}')
    (R/'ARTIFACTS.sha256').write_text('\n'.join(records)+'\n')
    subprocess.run(['sha256sum','-c','--quiet','ARTIFACTS.sha256'],check=True)

def main():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU stage')
    for lock in LOCKS.glob('gpu_*.lock'):
        check(R.name not in lock.read_text(),'GPU not released')
    devs=[read(x) for x in R.glob('DEVICE*.json')]
    check(devs and all(v['deterministic'] and v['fp32_check'] and not v['tf32'] and not v['amp']
                and v['uuid'].removeprefix('GPU-')==v['runtime_uuid'].removeprefix('GPU-') for v in devs),'GPU check')
    cfg,data=load_data()
    check(cfg['inputs']==verify_inputs(),'input hash')
    gate=read('INTERFRAG_GATE.json')
    check(gate['passed'] and gate['config_sha']==sha(R/'CONFIG.json'),'gate')
    fixed(R/'CLEAVAGE_BPLUS_AUDIT.json',cfg['cpu_sha'])
    a=read('CLEAVAGE_BPLUS_AUDIT.json')
    check(a['passed'] and len(a['rows'])==30,'audit')
    check(cfg['alpha']==read(I/'CONFIG.json')['calibration']['alpha'] and not cfg['A3'],'P1 schedule')
    for k in ['grid','ids','train','optimizer','clip','ema','seeds','precision','tf32','amp','steps','cosine_steps','batch','lr','wd','loss']:
        check(cfg[k]==read(I/'CONFIG.json')[k],k)
    for r,e in zip(read(O/'DATA_AUDIT.json')['rows'],read(W/'roster.json'),strict=True):
        fixed(Path(e[2]),r['sha256'])
    fixed(T,read(O/'DATA_AUDIT.json')['inventory']['CPSea']['sha256'])
    legal={W/'graphs.pt',*(W/f'pair{h}.pt' for h in range(30))}
    for f in R.rglob('*'):
        if f.suffix in {'.pt','.pth','.safetensors','.ckpt'}:
            table=f.is_relative_to(W/'igso') and f.name in {'cdf_vals.pt','pdf_vals.pt','score_norms.pt'}
            check(f in legal or table,'unexpected weights')
    extra=run()
    ctrl=read('INITIAL_RECHECK.json')
    check([u['id'] for u in ctrl['comparisons']]==TRAIN and ctrl['optimizer_steps']==0,'control roster')
    for u in ctrl['comparisons']:
        fixed(I/'.work'/f"C_initial_0_{u['id']}_0.json",u['archived_sha'])
        check(u['on_vs_off_same_flags']<=1.e-5 and u['frozen_vs_P1']<=1.e-5,'17-step matched control')
    d=compile_all(cfg,data)
    finite_tree(d)
    for k in ARMS:
        v=d['arms'][k]
        check(v['uuid'] in {dev['uuid'] for dev in devs},'unknown device')
        check(v['active10']==(40 if k!=ARMS[0] else 0),'inactive gradient')
    write('OVERFIT_P2.json',d)
    files=save_cases(cfg)
    check({v['id'] for v in files}==set(cfg['cases']) and len(list((R/'cases').iterdir()))==3,'SDF files')
    plot(d)
    ElementTree.parse(R/'CURVES_P2.svg')
    from report_p2 import report
    report(cfg,a,gate,extra,d,files)
    counts={k:{t:len(rows['rows']) for t,rows in v['steps'].items()} for k,v in d['arms'].items()}
    n=sum(sum(counts[k].values()) for k in ARMS)
    base=sum(sum(counts[k].values()) for k in BASE)
    check(n==216 and base==48,'grid')
    write('VALIDATION.json',dict(P0_P1_U1_hashes_verified=True,no_new_weights=True,devices_released=True,
           P1_frozen_statistics_reproduced=True,P1_step_order_matched=True,world_metrics_recomputed=True,
           same_loss_scale=True,gate_passed=True,finite=True,case_files=files,counts=counts,new_trajectories=n,
           controls=base,extra_step0_controls=16,matched_step0=ctrl['max_abs'],
           steps=sum(d['arms'][k]['train_steps'] for k in ARMS),step0=d['step0_checks']))
    package()
    status('VALIDATED',P2=n,P1=base,cases=len(files))
if __name__=='__main__':main()
