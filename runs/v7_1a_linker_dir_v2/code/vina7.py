"""One CPU per receptor, one atomic record per unique ligand."""
import sys,os,json,hashlib
from pathlib import Path
assert not os.environ['CUDA_VISIBLE_DEVICES'] and __debug__
folder=Path(sys.argv[1])
plan=json.loads((folder/'plan.json').read_text())
worker=Path(os.environ['E'])/'code/vina_worker4.py'
assert hashlib.sha256(worker.read_bytes()).hexdigest()==plan['worker_sha']
sys.path.insert(0,str(worker.parent))
from vina_worker4 import vina,meeko,Vina,ligand
assert vina.__version__=='1.2.5' and meeko.__version__=='0.7.1'
assert hashlib.sha256((folder/'receptor.pdbqt').read_bytes()).hexdigest()==plan['receptor_sha']
engine=Vina(sf_name='vina',cpu=1,seed=642014,verbosity=0)
engine.set_receptor(str(folder/'receptor.pdbqt'))
engine.compute_vina_maps(center=plan['center'],box_size=plan['size'],spacing=.375)
for job in plan['items']:
    name=job['tag']
    dest=folder/(name+'.json')
    if dest.exists():continue
    assert hashlib.sha256((folder/(name+'.sdf')).read_bytes()).hexdigest()==job['sha']
    if (folder/(name+'.opt.pdbqt')).exists():
        raise RuntimeError('interrupted after optimize, preserve existing output '+name)
    data=ligand(folder,engine,job)
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(data,sha=job['sha'],receptor=plan['receptor_sha']),allow_nan=False))
    tmp.replace(dest)
