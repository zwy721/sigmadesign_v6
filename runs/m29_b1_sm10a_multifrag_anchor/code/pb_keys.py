"""Independent PB pocket check. Project protein hashes only and discard all coordinates."""
from safety import *
from rdkit import Chem,RDLogger
from scipy.spatial import cKDTree
import numpy as np
from concurrent.futures import ProcessPoolExecutor
RDLogger.DisableLog('rdApp.*')
AA=set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
def project(d):
    p=d/(d.name+'_protein.pdb')
    m=Chem.SDMolSupplier(str(d/(d.name+'_ligand.sdf')))[0]
    lines=[x for x in p.read_text().split('ENDMDL')[0].splitlines() if x.startswith('ATOM  ') and x[17:20] in AA and x[16] in ' A' and x[76:78].strip() not in ('H','D')]
    coords=np.array([[float(x[i:i+8]) for i in [30,38,46]] for x in lines])
    keep={x[21:27] for x,dis in zip(lines,cKDTree(m.GetConformer().GetPositions()).query(coords)[0]) if dis<=10}
    check(len(keep)>0,'PB receptor')
    pdb='\n'.join([x for x in lines if x[21:27] in keep]+['END',''])
    return sha(p),hashlib.sha256(pdb.encode()).hexdigest()
if __name__=='__main__':
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    with ProcessPoolExecutor(8) as pool:
        keys=list(pool.map(project,sorted(p for p in PB.iterdir() if p.is_dir())))
    check(len(keys)==428,'count')
    d=read(TMP/'rows.json')
    overlap={k:len({r['pocket'] for r in rows}&set(itertools.chain(*keys))) for k,rows in d.items()}
    check(not any(overlap.values()),'PB pocket overlap')
    pin('PB_POCKET_AUDIT.json',dict(passed=True,PB428=len(keys),sha=digest(keys),overlap=overlap,method='SHA256 protein file and 10 A whole-residue crop'))
