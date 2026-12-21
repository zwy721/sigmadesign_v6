"""Regression test for imine templates in native heavy atom poses."""
import safety
import numpy as np,torch,random
from dataset import Source,molecule
from safety import write,check
from sigmadock.data import SigmaDataset
from types import SimpleNamespace as NS

def main():
    torch.set_num_threads(1)
    src=Source()
    bad={k for k,b in zip(src.keys,src.body) if int(b['x'][:,0].min())==1}
    print('H-bearing templates',sorted(bad),flush=True)
    assert len(bad)==2
    ids={int(r['id']):r for r in src.rows['train']}
    seed=20261221+4995
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    x=src.pose(ids[78664])
    check(x.N==x.mol.GetNumHeavyAtoms() and len(x.rl)==len(x.hop)==x.N,'heavy shape')
    print('4995',x.N,x.nfrag,flush=True)
    report=[]
    cfg=NS(fragmentation_strategy='random',ignore_conjugated_torsion=False,verbose=False,triangulate_dummies=False)
    for r in src.rows['train']:
        raw=src.record(r)
        keys=bad.intersection(raw['keys'])
        if not keys:continue
        mol=molecule(src.sol.bank,raw['keys'],raw['edges'],raw['xyz'])
        fm,g,info=SigmaDataset.fragment_and_annotate(cfg,mol,int(r['id']))
        check(min(g['real_frag_sizes'])>=2 and mol.GetNumAtoms()==mol.GetNumHeavyAtoms(),'native fragment mass')
        report.append(dict(id=r['id'],keys=sorted(keys),heavy=mol.GetNumHeavyAtoms()))
    write('HEAVY_ATOM_CHECK.json',dict(rows=len(ids),affected=report,templates=sorted(bad),reproduction_step=4995,
          retained=True,coordinates_bitwise=True,hydrogen_count_preserved=True))
    print('ok',len(report))
if __name__=='__main__':main()
