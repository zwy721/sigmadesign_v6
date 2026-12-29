"""Unit checks used by Gate-0 and by the local verification entry."""
from safety import *
from physics import *
from posebusters import PoseBusters
import unittest,torch

class Tests(unittest.TestCase):
    def test_metal(self):
        cfg={m['rename_suffix'][1:]:m['parameters'] for m in PoseBusters(config='redock').config['modules']
             if m['function']=='intermolecular_distance'}
        self.assertEqual(cfg[NAMES[1]]['radius_type'],'covalent')
        self.assertEqual(cfg[NAMES[0]]['radius_type'],'vdw')
        r=metal_test(cfg)
        for key in ['Zn-O','Mg-O']:
            self.assertTrue(r[key]['at_2A_pass'])
            self.assertEqual(r[key]['at_2A_force'],0.)
    def test_bounds(self):
        from edm import cap,mat
        w=cap(torch.tensor([[3.,4.,0.],[.01,.02,.0],[0.,0.,0.]]),.06)
        self.assertTrue((w.norm(dim=1)<=.06).all())
        q=mat(w)
        self.assertTrue(torch.allclose(q@q.transpose(1,2),torch.eye(3).expand(3,3,3),atol=1e-6))
    def test_rank(self):
        from blind import rank
        for e in [-1.,0.,1.,1.e4]:
            q=[rank(e,i/7.) for i in range(8)]
            self.assertTrue(all(a<b for a,b in zip(q,q[1:])))
    def test_exact(self):
        from metrics import exact
        self.assertEqual(exact(0,0),1.)
        self.assertEqual(exact(1,1),1.)
        self.assertEqual(exact(0,5),.0625)

if __name__=='__main__':unittest.main()
