"""Read-only quarantine test after all blind inputs have been serialized.
Only a pass/fail and aggregate minimum leave this process. Never resample."""
from safety import *
from rdkit import Chem
import numpy as np
check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
dist=[]
for k in IDS:
    d=loc(k,0)
    fixed(d/'ref.sdf',read(d/'meta.json')['reference'])
    r=Chem.MolFromMolBlock((d/'ref.sdf').read_text(),sanitize=False,removeHs=False)
    for s in range(40):
        obj=Chem.Mol((loc(k,s)/'lig.bin').read_bytes())
        check([a.GetAtomicNum() for a in obj.GetAtoms()]==[a.GetAtomicNum() for a in r.GetAtoms()],'order')
        delta=obj.GetConformer().GetPositions()-r.GetConformer().GetPositions()
        v=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        check(v>.1,'initial RMSD')
        dist.append(v)
write(TMP/'initial.json',dict(checked=len(dist),min_initial_rmsd_A=min(dist),passed=True))
