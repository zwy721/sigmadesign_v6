"""Independently seed each full ligand and cache the exact ordered SigmaDock cuts."""
from safety import *
from sigmadock.chem import fragmentation as fr
from rdkit import Chem,RDLogger
import numpy as np,random,pickle,zlib,multiprocessing as mp
RDLogger.DisableLog('rdApp.*')
def compute(row):
    raw=(TMP/'full'/row['cache']).read_bytes()
    check(hashlib.sha256(raw).hexdigest()==row['sha'],'cache hash')
    blob,g,pdb=pickle.loads(zlib.decompress(raw))
    check(hashlib.sha256(blob).hexdigest()==row['mol_sha'],'mol hash')
    mol=Chem.Mol(blob)
    fr._frag_torsion_cache.clear()
    seed=int(row['mol_sha'][:8],16)
    random.seed(seed);np.random.seed(seed)
    fm=fr.fragment_molecule(mol,selection='canonical',ignore_conjugated=False)
    cuts=[mol.GetBondBetweenAtoms(*bond['bond']).GetIdx() for bond in fr.get_fragment_map(fm)['torsional_bonds']]
    k=len(Chem.GetMolFrags(fm))
    check(k==1+len(cuts),'not tree')
    test=fr.fragment_on_bonds_with_mapping(mol,cuts,ignore_conjugated=False)
    check(test.ToBinary()==fm.ToBinary() and fr.get_fragment_map(fm)==fr.get_fragment_map(test),'fragment replay')
    return dict(row,k=k,cut_order=cuts)
if __name__=='__main__':
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    orig=read(TMP/'candidates.json')
    rows=[]
    with mp.get_context('fork').Pool(46) as pool:
        for i,r in enumerate(pool.imap_unordered(compute,orig,chunksize=4)):
            rows.append(r)
            if i%4000==0:print(i,flush=True)
    rows.sort(key=lambda x:x['cache'])
    write(TMP/'canonical.json',rows)
    changed=[a['cache'] for a,b in zip(orig,rows,strict=True) if a['k']!=b['k']]
    print('changed',len(changed),changed[:6],flush=True)
    pin('CANONICAL.json',dict(source=sha(TMP/'candidates.json'),canonical=sha(TMP/'canonical.json'),n=len(rows),changed=len(changed),
       method='clear fragment torsion cache per ligand, seed by molecule hash, freeze cut bond indices, require binary replay for every row'))
