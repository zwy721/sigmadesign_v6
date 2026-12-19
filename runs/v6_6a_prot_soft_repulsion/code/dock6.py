"""Isolated vina_work worker, one CPU. Read unoptimized PDBQT only."""
from pathlib import Path
import sys,os,json,math
import numpy as np
import vina,meeko
from vina import Vina

def dock(folder,tag):
    task=folder/'dock'/tag
    task.mkdir(exist_ok=True,parents=True)
    target=task/'best.pdbqt'
    plan=json.loads((folder/'score_plan.json').read_bytes())
    assert vina.__version__=='1.2.5' and meeko.__version__=='0.7.1' and not os.environ['CUDA_VISIBLE_DEVICES']
    v=Vina(sf_name='vina',cpu=1,seed=642014,verbosity=0)
    v.set_receptor(str(folder/'receptor.pdbqt'))
    v.compute_vina_maps(center=plan['center'],box_size=plan['size'],spacing=.375)
    v.set_ligand_from_file(str(folder/(tag+'.pdbqt')))
    v.dock(exhaustiveness=8,n_poses=9)
    vals=v.energies(n_poses=9,energy_range=3.0)
    if not len(vals):
        out=dict(status='SKIPPED',reason='no poses returned by global docking')
    else:
        assert np.isfinite(vals).all()
        v.write_poses(str(target),n_poses=1,overwrite=True)
        assert target.is_file() and target.stat().st_size>0
        out=dict(status='OK',best=float(vals[0,0]),energies=vals.tolist())
    (task/'result.json').write_text(json.dumps(out,allow_nan=False)+'\n')
if __name__=='__main__':dock(Path(sys.argv[1]).resolve(),sys.argv[2])
