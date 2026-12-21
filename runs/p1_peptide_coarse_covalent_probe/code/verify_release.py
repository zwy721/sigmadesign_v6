"""Create a small publish manifest only after all runs, all slots and 3 SDF files match."""
from safety import *
from results import compile_all,finite_tree
from internal_geometry import annotate
from export_p1 import save_cases
from plot_p1 import plot
from report_p1 import report
import ast,subprocess,torch
from xml.etree import ElementTree

def package():
    artifacts=[R/'.gitignore',R/'CURVES_P1.svg',R/'REPORT_P1_PEPTIDE_PROBE_ZH.md',
              *R.glob('*.json'),*(R/'cases').glob('*.sdf'),*(R/'code').glob('*.py'),*(R/'code').glob('*.sh')]
    out=[]
    for f in sorted(artifacts):
        check(f.is_file() and not f.is_symlink() and f.stat().st_size<1_000_000,str(f))
        if f.suffix=='.py':ast.parse(f.read_text(),filename=str(f))
        if f.suffix=='.sh':subprocess.run(['bash','-n',str(f)],check=True)
        if f.suffix=='.json':finite_tree(read(f))
        check(f.suffix in ('.json','.sdf','.py','.sh','.md','.svg') or f.name=='.gitignore','unexpected file')
        out.append(f'{sha(f)}  {f.relative_to(R)}')
    (R/'ARTIFACTS.sha256').write_text('\n'.join(out)+'\n')
    subprocess.run(['sha256sum','-c','--quiet','ARTIFACTS.sha256'],check=True)
def main():
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU-only analysis')
    for lock in LOCKS.glob('gpu_*.lock'):
        check(R.name not in lock.read_text(),'GPU still in use')
    cfg=read('CONFIG.json')
    saved={W/'graphs.pt',*(W/f'pair{i}.pt' for i in range(30))}
    for f in R.rglob('*'):
        if f.suffix in {'.pt','.pth','.safetensors','.ckpt'}:
            table=f.is_relative_to(W/'igso') and f.name in {'cdf_vals.pt','pdf_vals.pt','score_norms.pt'}
            check(f in saved or table, 'unexpected model file '+str(f))
    check(not cfg['A3'] and not cfg['tf32'] and not cfg['amp'] and cfg['precision']=='deterministic FP32','config precision')
    devices=[read(p) for p in R.glob('DEVICE*.json')]
    check(devices and all(d['deterministic'] and d['fp32_check'] and not d['tf32'] and not d['amp']
          and d['uuid'].removeprefix('GPU-')==d['runtime_uuid'].removeprefix('GPU-') for d in devices),'device')
    check(verify()==cfg['p0_sha'],'P0 integrity')
    for r,e in zip(read(O/'DATA_AUDIT.json')['rows'],read(W/'roster.json'),strict=True):
        fixed(Path(e[2]),r['sha256'])
    fixed(T,read(O/'DATA_AUDIT.json')['inventory']['CPSea']['sha256'])
    fixed(W/'graphs.pt',cfg['graph_sha'])
    gate=read('GRADIENT_GATE.json')
    check(gate['passed'] and read('COV_TESTS.json')['n']==60,'tests')
    fixed(R/'CONFIG.json',gate['calibration_sha256'])
    fixed(R/'CLEAVAGE_C_AUDIT.json',gate['audit_sha256'])
    audit=read('CLEAVAGE_C_AUDIT.json')
    check(audit['cpu_pass'] and len(audit['stress'])==30,'stress panel')
    data=torch.load(W/'graphs.pt',map_location='cpu',weights_only=False)
    o=compile_all(data,cfg)
    check(all(v['device'] in {d['uuid'] for d in devices} for v in o['arms'].values()),'training device')
    annotate(o,data)
    finite_tree(o)
    write('OVERFIT_P1.json',o)
    files=save_cases(cfg)
    plot(o)
    ElementTree.parse(R/'CURVES_P1.svg')
    report(cfg,audit,o,files)
    check({x.name for x in (R/'cases').iterdir()}=={k+'.sdf' for k in cfg['cases']},'extra SDF')
    write('VALIDATION.json',dict(gpu_released=True,source_sha256_rechecked=True,
        ema1200_trajectories={k:len(v['rows']) for k,v in o['arms'].items()},
        paired_ema600=sum(len(v['paired_600']) for v in o['arms'].values()),
        step_0=sum(map(len,o['step0'].values())),steps=sum(v['train_steps'] for v in o['arms'].values()),
        same_batches=True,no_external_forces=True,no_weight_files=True,
        rechecked_world_metrics=True,finite=True,cases=files))
    package()
    status('CHECKED',n=len(files))
if __name__=='__main__':main()
