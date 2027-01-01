"""Generated arithmetic and deterministic protocol fixtures only."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from raf import laws
from raf.reference import Series, precise, reference


class LawTests(unittest.TestCase):
    def test_all_manufactured_laws(self):
        receipts = []
        r = laws.fixture_checks(receipts)
        self.assertEqual((r['checked'], r['positive_quantiles'], r['zero_quantiles']), (56,96,72))
        self.assertEqual([a['fixture'] for a in receipts], ['W%02d' % n for n in range(1,57)])
        for row in receipts:
            self.assertLessEqual(row['reference_bound_h'],1e-8)
            self.assertLessEqual(row['reference_bound_p'],1e-10)
            self.assertLessEqual(row['probability_max'],1e-8)
            self.assertLessEqual(row['crps_max_h'],1e-6)
            self.assertIn('quad_right_h',row['repeat'])
            self.assertLessEqual(row['first']['K'],row['repeat']['K'])
        json.dumps(receipts, allow_nan=False)

    def test_disjoint_reference(self):
        # The quadrature/inversion must still work with the primary functions disabled.
        with patch.object(laws.ncx2,'cdf',side_effect=AssertionError), \
             patch.object(laws.ncx2,'sf',side_effect=AssertionError), \
             patch.object(laws,'i0e',side_effect=AssertionError):
            s, v, r = reference(3., 5., 15., [0.,1.,6.,100.])
            self.assertGreater(v,0.)
            self.assertLessEqual(r['reference_bound_h'],1e-8)
            for q in [.1,.5,.9]:
                l,h=s.inverse(q)
                self.assertLess(h-l, 1e-8)
                self.assertFalse(precise(3.,5.,l,q))
                self.assertTrue(precise(3.,5.,h,q))

    def test_quantile_near_jump(self):
        a = math.log(2.)
        x = [np.nextafter(a,0), a, np.nextafter(a,1)]
        d = laws.issue(x,[1.]*3,2.,dict(T0=0.))
        self.assertEqual(d['q50'][0],0.)
        self.assertEqual(d['q50'][1],0.)
        self.assertGreater(d['q50'][2],0.)
        laws.audit(d,[0.]*3,[0,1,2],dict(T0=0.))

    def test_ties_and_PIT(self):
        tr = [0.,1.,5.,1.,1.]
        y = np.array([0.,.5,1.,5.,10.])
        d = laws.empirical(tr,len(y),dict(T0=1.))
        out = laws.score(d,y,[.25]*len(y))
        np.testing.assert_allclose(out['pit'],[.05,.2,.35,.85,1.])
        np.testing.assert_array_equal(d['q50'],[1.]*5)
        np.testing.assert_array_equal(d['T0'],[.2]*5)
        self.assertEqual(laws.audit(d,y,list(range(len(y))),{'T0':1.})['checked'],5)
        a = laws.empirical([0.,0.,0.],1,dict(T0=0.))
        self.assertEqual(laws.score(a,[0.],[.3])['crps'][0],0.)

    def test_parameters_point_and_positive(self):
        boundary = 65.394183085848
        y = np.asarray([np.nextafter(boundary,0.),boundary,np.nextafter(boundary,100.),0.,15.])
        h = np.array([1.,1.,1.,10.,100.])
        rate = np.r_[y[:3],0.,.1]
        phi = np.array([0.,0.,0.,1.,3.])
        d = laws.issue(h,rate,phi,{'T0':boundary,'Q95':90.})
        np.testing.assert_array_equal(d['T0'][:4],[0.,0.,1.,0.])
        np.testing.assert_array_equal(d['point'],[True,True,True,True,False])
        np.testing.assert_array_equal(d['mu'], h*rate)
        np.testing.assert_array_equal(d['T0'],laws.training_tail(h,rate,phi,boundary))
        u = np.linspace(.01,.99,len(rate))
        out = laws.score(d,y,u)
        np.testing.assert_array_equal(out['pit'][:4],u[:4])
        np.testing.assert_array_equal(out['coverage'][:4],[True]*4)
        np.testing.assert_array_equal(out['crps'][:4],np.zeros(4))
        idx = list(range(5))
        np.testing.assert_allclose(laws.refine_tail(d,boundary,idx),d['T0'],atol=1e-10)
        np.testing.assert_allclose(laws.refine_score(d,y,idx),out['crps'],atol=1e-8)
        laws.audit(d,y,idx,{'T0':boundary,'Q95':90.})

    def test_resolve_interval_boundaries(self):
        d = laws.issue([2.,2.],[1.,1.],1.,dict(T0=1.))
        y = [d['q10_lo'][0],d['q90'][1]]
        out = laws.score(d,y,[.5,.5])
        np.testing.assert_array_equal(out['refined'],[True,True])
        np.testing.assert_array_equal(out['low_miss'],[True,False])
        np.testing.assert_array_equal(out['high_miss'],[False,True])
        self.assertTrue((out['interval_score'] >= out['width']).all())
        self.assertTrue((~out['coverage']).all())

    def test_atom_log_underflow(self):
        d = laws.issue([1000.],[1.],2.,{'T0':0.})
        self.assertEqual(d['p0'][0],0.)
        self.assertEqual(d['log_atom'][0],-1000.)
        self.assertFalse(d['point'][0])

    def test_fail_closed(self):
        for h,r,p in [(0.,1.,1.),(1.,-1.,1.),(1.,1.,-1.),(1.,1.,math.nan),
                      (1.,math.inf,0.),(1e-200,1e-200,1.)]:
            with self.assertRaises(ArithmeticError):
                laws.issue([h],[r],p,{'T0':0.})
        with self.assertRaises(ArithmeticError):
            laws.empirical([],1,{'T0':0.})
        with self.assertRaises(ArithmeticError):
            laws.issue([1.],[1.],1.,{'missing':3.})
        d = laws.issue([5.],[1.],2.,{'T0':1.})
        with self.assertRaises(ArithmeticError):
            laws.score(d,[-1.],[.5])
        with self.assertRaises(ArithmeticError):
            laws.audit(d,[1.],[0,0],{'T0':1.})
        d['T0'][0] = .2
        with self.assertRaises(ArithmeticError):
            laws.audit(d,[1.],[0],{'T0':1.})
        with self.assertRaises(ArithmeticError):
            Series(200000.,1.,10.)

    def test_parameter_selection_ties_and_empties(self):
        def meta(job, **kw):
            return {**dict(scenario='S1',split='F',setting='B',arm='main',model='M1',
                           job=job), **kw}
        d = laws.issue([1.,1.,2.],[1.,1.,2.],1.,{'T0':1.})
        p = laws.issue([1.,1.],[1.,2.],0.,{'T0':1.})
        c = laws.empirical([0.,1.],3,{'T0':1.})
        data = [(meta('b'),'test',d),(meta('a'),'test',d),
                (meta('y',model='C0'),'test',c),(meta('z',model='C0'),'test',c),
                (meta('x',model='M2'),'test',p),
                (meta('d',model='M3',arm='dispersion'),'test',None)]
        empty = []
        picks = laws.select(data,empty)
        self.assertEqual(picks,laws.select(reversed(data)))
        self.assertEqual(picks,[(j,'test',i) for j,i in [('a',0),('a',2),('x',0),('x',1),('y',0)]])
        self.assertIn('S1/test/main/first/M2',empty)
        self.assertIn('S1/test/dispersion/first/M3',empty)
        with self.assertRaises(ArithmeticError):
            laws.select(data + data[:1])

    def test_hydrated_laws(self):
        tau={'T0':2.}
        for d,training in [(laws.issue([2.,3.],[0.,2.],1.,tau),False),
                           (laws.training_law([2.,3.],[0.,2.],1.,2.),True),
                           (laws.empirical([0.,2.,3.],2,tau),False)]:
            mapped=json.loads(json.dumps(d,default=lambda a:a.tolist()))
            laws.validate_batch(mapped,tau,2,training)
            with self.assertRaises(ArithmeticError):
                laws.validate_batch(dict(mapped,Y=[0.,0.]),tau,2,training)
            with self.assertRaises(ArithmeticError):
                damaged=dict(mapped,mu=[1.,1.])
                laws.validate_batch(damaged,tau,2,training)
            with self.assertRaises(ArithmeticError):
                laws.validate_batch(mapped,dict(T0=2.,A100=1.),2,training)

    def test_full_artificial_ledger(self):
        r = laws.full_audit()
        self.assertEqual(r['ledger_rows'],1_031_040)
        self.assertEqual(r['ledger_batches'],14_160)
        self.assertEqual(r['selected_c0'],28)
        self.assertGreater(r['checked'],300)
        self.assertEqual(r['checked'] + r['selected_c0'],r['selected'])


if __name__=='__main__':
    unittest.main()
