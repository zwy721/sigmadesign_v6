from routing import *
import unittest
from tables_c import paired,pd,FOCUS,FAIL,ENERGY,CHEM,COUNTS

class Tests(unittest.TestCase):
    def test_routes(self):
        for ok in (0,1):
            for overlap in (0.,.1):
                for rewind in (False,True):
                    raw=dict(success=ok,eligible=True)
                    tag=route(raw,dict(E_total=overlap),rewind,True,0.)
                    expected='native' if not ok else 'split' if rewind or overlap else 'none'
                    self.assertEqual(tag,expected)
        self.assertEqual(route(dict(eligible=False,success=0),{},False,True,0.),'ineligible')
    def test_rollback(self):
        def state(s,hard,e):
            return dict(output=dict(success=s),risk=dict(clash_pairs=hard),
                        geometry=dict(full=dict(E85=e,E75=e,pairs75=hard)))
        old=state(1,2,1.)
        self.assertEqual(rollback_safe(old,state(1,3,.3),.9,.3),(False,'extra_clash_pairs'))
        self.assertEqual(rollback_safe(old,state(1,2,.3),.9,.3),(True,'lower_E85'))
        self.assertEqual(rollback_safe(state(0,1,2.),state(1,3,.8),.9,.3),(True,'rescue'))
        self.assertFalse(rollback_safe(old,state(0,1,.2),.9,.3)[0])
    def test_anchor(self):
        from types import SimpleNamespace as NS
        data=NS(node_entity=torch.arange(4),is_anchor=torch.ones(4))
        module=NS(zero_calls=0)
        zero_anchor(module,[data])
        self.assertTrue(torch.equal(data.is_anchor,torch.zeros_like(data.node_entity)))
        self.assertEqual(module.zero_calls,1)
    def test_cluster(self):
        cols=set(COUNTS+FAIL+ENERGY+CHEM+list(FOCUS)+['success','strict','PB22','joint','strict_joint','added','clash_pairs','k'])
        q=pd.DataFrame({k:np.ones(90) for k in cols})
        q['arm']='C0'
        q['pocket']=np.repeat(np.arange(30),3)
        q['slot']=np.arange(90)
        q['seed']=DEV_SEEDS*30
        u=q.copy()
        u.loc[:2,'joint']=0
        change=next(x for x in paired(q,u) if x['metric']=='e2e_PB22')
        self.assertEqual(change['gain_slots'],3)
        self.assertEqual(change['ci95_low'],0.)
        self.assertAlmostEqual(change['ci95_high'],10.,places=5)
        self.assertTrue(all(row['ci95_low']==row['ci95_high']==row['delta']==0. for row in paired(q,q)))
if __name__=='__main__':
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    unittest.main()
