"""CPU-only unit checks on toy topology, choice order, and the inactive residual."""
from safety import M25,sys,os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np
import torch
from rdkit import Chem
sys.path.append(str(M25/'code'))
import mechanisms as m

class TestMechanisms(unittest.TestCase):
    def test_off(self):
        inter=object.__new__(m.Switched)
        inter.n=7
        b=NS(edge_entity=torch.tensor([2,10,1]),edge_attr=torch.tensor([7,8,9]),
             edge_index=torch.tensor([[1,2,3],[3,2,1]]))
        base=object()
        saved=torch.get_rng_state()
        with patch.object(m.inter31,'pairs',side_effect=AssertionError),patch.object(torch.random,'fork_rng',side_effect=AssertionError):
            inter.split(None,(b,))
            self.assertIs(inter.add(None,(),base),base)
        self.assertTrue(torch.equal(saved,torch.get_rng_state()))
        self.assertEqual(inter.n,0)
        self.assertEqual(b.edge_entity.tolist(),[2,1])
        self.assertEqual(b.edge_attr.tolist(),[7,9])
        self.assertEqual(b.edge_index.tolist(),[[1,3],[3,1]])

    def test_topology(self):
        mol=Chem.RWMol(Chem.MolFromSmiles('CCCC.C'))
        def reject(j,dist=2.,protein=10.):
            xyz=np.full((mol.GetNumAtoms(),3),10.,np.float32)
            xyz[j]=[dist,0.,0.]
            fail=[]
            m.gates(mol,0,xyz,np.zeros(3,np.float32),np.array([[protein,0.,0.]],np.float32),
                    np.array([1.70],np.float32),m.vdw([6]),3,fail)
            return fail
        self.assertEqual(reject(0),[])
        self.assertEqual(reject(1),[])
        self.assertEqual(reject(2),['new_intra_hop3_gate'])
        self.assertEqual(reject(2,2.60),[])
        self.assertEqual(reject(3,2.60),['new_intra_hop4_gate'])
        self.assertEqual(reject(4),['new_intra_hop4_gate'])
        self.assertEqual(reject(0,protein=2.60),['new_protein_gate'])
        # A previously attached atom changes the distance matrix of this same RWMol.
        mol.AddBond(1,mol.AddAtom(Chem.Atom(6)),Chem.BondType.SINGLE)
        self.assertEqual(reject(5),['new_intra_hop3_gate'])

    def test_choice(self):
        x=dict(success=1,eligible=1,complete=1)
        y=dict(x,success=0)
        a=dict(clash_pairs=1,E_total=2.)
        b=dict(clash_pairs=0,E_total=3.)
        c=dict(clash_pairs=1,E_total=1.)
        f=m.choose_prot_intra
        self.assertFalse(f(x,y,a,b)[0])
        self.assertTrue(f(y,x,b,a)[0])
        self.assertTrue(f(x,x,a,b)[0])
        self.assertTrue(f(x,x,a,c)[0])
        self.assertFalse(f(x,x,b,c)[0])
        self.assertFalse(f(x,x,a,a)[0])

if __name__=='__main__':
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    unittest.main()
