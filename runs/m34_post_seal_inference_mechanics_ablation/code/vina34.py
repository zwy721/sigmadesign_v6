"""Run inside vina_work. Independent local and docking engines. CPU only."""
import os,json,sys,importlib.util,hashlib
from pathlib import Path
d=Path(sys.argv[1]).resolve()
assert not os.environ['CUDA_VISIBLE_DEVICES'] and d.parent==Path(os.environ['BIG'])/'eval'/'cd'
src=Path(os.environ['A'])/'code/vina_worker4.py'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='840080a70fb40bfe4b8493f4a19ec54b7f9973c2d6c2762ea378861b01351ec8'
spec=importlib.util.spec_from_file_location('v',src)
v=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
assert v.vina.__version__=='1.2.5' and v.meeko.__version__=='0.7.1'
plan=json.loads((d/'plan.json').read_bytes())
def engine():
    w=v.Vina(sf_name='vina',cpu=1,seed=642014,verbosity=0)
    w.set_receptor(str(d/'receptor.pdbqt'))
    w.compute_vina_maps(center=plan['center'],box_size=plan['size'],spacing=.375)
    return w
for name in ['mol.opt.pdbqt','mol.pdbqt']:
    if (d/name).exists() and not (d/'energy.json').exists():
        (d/name).rename(d/(name+'.interrupted.'+str(os.getpid())))
try:r=v.ligand(d,engine(),dict(tag='mol',heavy=plan['heavy']))
except FloatingPointError as e:
    if 'non finite charge' not in str(e):raise
    r=dict(status='SKIPPED',reason='nonfinite Meeko charge')
q=d/'mol.pdbqt'
out=dict(score=r.get('before',[None])[0],min=r.get('after',[None])[0],reason=r.get('reason',''),dock=None)
if q.exists():
    w=engine()
    w.set_ligand_from_string(q.read_text())
    w.dock(exhaustiveness=8,n_poses=9)
    vals=w.energies(n_poses=9)
    v.finite(vals)
    if len(vals):out['dock']=float(vals[0,0])
    else:out['reason']='No poses'
(d/'energy.part').write_text(json.dumps(out,allow_nan=False))
(d/'energy.part').replace(d/'energy.json')
