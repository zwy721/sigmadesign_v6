"""Verify all 144 comparisons and eight matched endpoint pairs before publishing the small artifacts."""
from safety import *
import ast,math,subprocess
from xml.etree import ElementTree
from stats_p0 import summarize
from cases import export
from curves import plot
from report import report

def finite(v):
    if isinstance(v,float):check(math.isfinite(v),'nonfinite result')
    if isinstance(v,dict):
        for w in v.values():finite(w)
    if isinstance(v,list):
        for w in v:finite(w)
def main():
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU report only')
    dev=read('DEVICE.json')
    lock=LOCKS/('gpu_%d.lock'%dev['physical'])
    check(not lock.exists() or read(lock).get('task')!=R.name,'still locked')
    check('GPU_RELEASED' in (R/'logs/gpu.log').read_text(),'GPU exit')
    for f,h in HASHES.items():fixed(f,h)
    cfg=read('CONFIG.json')
    for f,h in cfg['audits'].items():fixed(R/f,h)
    d=read('DATA_AUDIT.json')
    g=read('CLEAVAGE_AUDIT.json')
    z=read('ZEROSHOT_DOCK.json')
    o=read('OVERFIT_PROBE.json')
    check(d['passed'] and g['passed'] and not d['invalid'],'preflight')
    for row,entry in zip(d['rows'],read(W/'selection.json')['entries'],strict=True):
        fixed(Path(entry[2]),row['sha256'])
    fixed(T,d['inventory']['CPSea']['sha256'])
    fixed(D/'download_manifest.json',d['inventory']['manifest_sha256'])
    check(len(d['rows'])==30 and sum(r['ncaa_label']>0 for r in d['rows'])==3,'composition')
    expected={(k,arm,s,t,cfg['seeds'][k]) for t,ids in [('cubic17',cfg['ids']),('linear40',cfg['grid6'])]
              for k in ids for arm in ('U1','SigmaDock') for s in 'AB'}
    found=set()
    for r in z['rows']:
        k,arm,s,t=(r[a] for a in ('id','model','strategy','grid'))
        slot=read(W/f"{cfg['graph_sha256'][:12]}-{k}-{s}-{t}-{arm}.json")
        check(slot['row']==r and slot['graph_sha']==cfg['graph_sha256'],'slot provenance')
        found.add((k,arm,s,t,r['seed']))
    check(expected==found and len(z['rows'])==144,'missing zero-shot pairs')
    check([v['id'] for v in o['paired']]==cfg['train'],'8 training pairs')
    check(len(o['monitor'])==7 and o['monitor'][-1]['step']==600,'EMA endpoint')
    for r in read('STRESS.json'):
        check(r['finite'] and not r['unused'] and r['backbone_tensors']==948 and r['aa']==15,'stress')
    summarize(cfg,d,z,o)
    finite(z);finite(o)
    write('ZEROSHOT_DOCK.json',z)
    write('OVERFIT_PROBE.json',o)
    files=export(cfg,o)
    plot(o)
    svg=R/'CURVES_OVERFIT.svg'
    svg.write_text('\n'.join(l.rstrip() for l in svg.read_text().splitlines())+'\n')
    ElementTree.parse(svg)
    report(cfg,d,g,z,o,files)
    write('VALIDATION.json',dict(cpu_passed=True,inputs_rehashed=True,all_scores_finite=True,uuid=dev['uuid'],
        gpu_released=True,graphs=60,slots=len(found),steps=len(o['training']),ema_pairs=len(o['paired']),
        seeded_pairs=True,sdf=files,weights_written=False))
    manifest()
    status('REPORT_VERIFIED',cases=files)
def manifest():
    artifacts=[R/'.gitignore',R/'CURVES_OVERFIT.svg',R/'REPORT_P0_PEPTIDE_PROBE_ZH.md',
               *R.glob('*.json'),*(R/'cases').glob('*.sdf'),*(R/'code').glob('*.py'),*(R/'code').glob('*.sh')]
    out=[]
    for f in sorted(artifacts):
        check(f.is_file() and not f.is_symlink() and f.stat().st_size<1_000_000,str(f))
        if f.suffix=='.py':ast.parse(f.read_text(),filename=str(f))
        if f.suffix=='.sh':subprocess.run(['bash','-n',str(f)],check=True)
        if f.suffix=='.json':finite(read(f))
        check(f.suffix in ('.json','.sdf','.py','.sh','.md','.svg') or f.name=='.gitignore','deny binary')
        out.append(f'{sha(f)}  {f.relative_to(R)}')
    (R/'ARTIFACTS.sha256').write_text('\n'.join(out)+'\n')
    subprocess.run(['sha256sum','-c','--quiet','ARTIFACTS.sha256'],check=True)
if __name__=='__main__':main()
