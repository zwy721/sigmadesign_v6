"""No-pocket interface and group accounting. Works without a trained model."""
import csv,os,json
from pathlib import Path
from sigmadesign6.chemistry import Chem
from sigmadesign6.bare_bank import BareBank,bare_fragment,validate_body,tally
from sigmadesign6.common import rows,read,write,A
import numpy as np
import torch

def main():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    R=Path(os.environ['R'])
    bank=BareBank.load(R)
    tests=[]
    for smiles in ('Fc1ccccc1','Clc1ccccc1','Cc1ccccc1','Oc1ccccc1','Nc1ccccc1'):
        mol=Chem.MolFromSmiles(smiles)
        key,bare,kept,occupied=bare_fragment(mol,0,[(1,0)],{3})
        assert key=='0/c1ccccc1' and len(kept)==6 and occupied=={2}
        orders=bank.orders(key,bare)
        assert len(orders)==12 and sorted(orders[0])==list(range(6))
        body=bank.body(key)
        assert not validate_body(body,bank.reference_mol(key))
        tests.append(dict(smiles=smiles,key=key,orders=len(orders),kept=kept,occupied=sorted(occupied)))
    mol=Chem.MolFromSmiles('Fc1ccccc1')
    key,_,_,occupied=bare_fragment(mol,0,[(1,0)],{1})
    assert occupied=={1} and key=='0/Fc1ccccc1'
    # CPU-only layout construction has no molecule pose or pocket dependence.
    layouts=bank.layouts()
    chosen=['0/c1ccccc1','30/C1CCOCC1','27/C1CCOC1','5/CCC']
    layout=layouts.get(tuple(chosen))
    assert len(layout.options) and all(torch.isfinite(v).all() for v in (layout.q,layout.tips,layout.x))
    assert len(layout.pairs)==len(layout.options)
    audit=read(R/'BANK_AUDIT.json')
    assert tally(bank.bodies)==audit['union']
    prev=[q for q in rows(A/'bodies.csv') if not q['excluded']]
    rings={q['core_id']+'/'+q['bare'] for q in prev if q['ring']=='1'}
    nonrings={q['body'] for q in prev if q['ring']=='0'}
    old=rings|nonrings;new=set(bank.bodies)
    assert not rings&nonrings
    donor_rows=rows(R/'donors.csv')
    group_info=dict(unblocked_ring_keys=len(rings),nonring_keys=len(nonrings),added_keys=len(new-old),
                    absent_keys=len(old-new),occupied_union=len(new),zero_directions=sum(not len(b['tip']) for b in bank.bodies.values()),
                    patterns_before_exact_dedup=sum(int(q['accepted']) for q in donor_rows))
    assert group_info['patterns_before_exact_dedup']==audit['donors']['passed']
    assert group_info['patterns_before_exact_dedup']-audit['union']['patterns']==audit['exact_duplicates']
    write(R/'NO_POCKET_INTERFACE.json',dict(external_GEOM_used=False,model_calls=0,examples=tests,blocked_key=key,
        layout=chosen,pairs=len(layout.pairs),options=sum(len(x) for x in layout.options),accounting=group_info,
        actual_fragmentation_required=True))
    print(group_info)
if __name__=='__main__':main()
