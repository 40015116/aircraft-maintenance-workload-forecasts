"""Independent arithmetic and reconciliation checks for the reporting pipeline."""
import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path
import numpy as np

from raf.core import preflight
from raf.inference import (SPEC, Bootstrap, classify, comparison, paired, matrix,
                           registry, wilson)
from raf.manufactured import fit
from raf.report import reconcile, planned, check_cluster


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        preflight('DEV')
        cls.fixture=json.loads((SPEC/'fixtures'/'edge_cases.json').read_text())
        cls.boot=Bootstrap('DEV','S1',20)

    def test_paired_known_answers(self):
        t=self.fixture['pairs']
        k=t['expected']
        ans=[paired((x,y),(0.,0.)) for x,y in zip(t['A'],t['B'])]
        delta,_,_,pct,_,_=np.array(ans).T
        np.testing.assert_allclose(delta,k['absolute'])
        np.testing.assert_allclose(pct,k['relative_pct'])
        self.assertAlmostEqual(delta.mean(),k['mean_diff'])
        self.assertAlmostEqual(pct.mean(),k['mean_relative_pct'])
        self.assertAlmostEqual(delta.std(ddof=1)/np.sqrt(3),k['mcse'])
        self.assertAlmostEqual(delta[t['toy_resample_zero_based']].mean(),t['resampled_mean'])
        cls=[classify(a,b,0.,0.) for a,b in zip(t['A'],t['B'])]
        self.assertEqual([cls.count(y) for y in (1,-1,0)],k['wins_losses_ties'])
        np.testing.assert_allclose(wilson(1,3),k['wilson'])
        self.assertTrue(np.isnan(wilson(0,0)).all())

    def test_bootstrap_complete_roster(self):
        boot=self.boot
        ix=matrix('DEV','S1',20)
        self.assertEqual(boot.digest,hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest())
        x=np.arange(20,dtype=float)**2
        x[[0,1,4,7]]=np.nan
        ref=np.nanmean(x[ix],axis=1)
        np.testing.assert_allclose(boot.draws(x),ref)
        np.testing.assert_allclose(boot.interval(x,family=True)[1:],
                                   np.percentile(ref,[2.5,97.5,.625,99.375]),rtol=1e-13)
        self.assertTrue(np.array_equal(boot.draws(x),boot.draws(x)))
        self.assertRaises(ValueError,matrix,'STUDY','S1',20)
        self.assertRaises(ValueError,matrix,'DEV','S1',21)

    def test_restricted_support(self):
        boot=self.boot
        x=np.full(20,np.nan)
        n=np.zeros(20)
        n[:2]=[1,9]
        x[:2]=[.02,.12]
        a=boot.describe(x,n)
        self.assertEqual((a['n_families'],a['n_empty'],a['n_sparse']),(2,18,2))
        self.assertAlmostEqual(a['estimate'],.07)
        self.assertEqual(a['reason'],'insufficient_bootstrap')
        self.assertLess(a['boot_defined'],9500)
        self.assertTrue(np.isnan(a['lo95']))
        self.assertAlmostEqual(x[:2]@n[:2]/10,self.fixture['grouped_reliability']['expected_weighted'])
        ix=matrix('DEV','S1',20)
        den=n[ix].sum(1)
        ok=den>0
        num=(np.nan_to_num(x)*n)[ix].sum(1)
        np.testing.assert_allclose(boot.draws(x,n)[ok],num[ok]/den[ok])
        self.assertTrue(np.isnan(boot.draws(x,n)[~ok]).all())
        x[0]=np.nan
        self.assertTrue(np.isnan(boot.interval(x)[1]))

    def test_precision_and_denominators(self):
        k=self.fixture['gap_change']
        lo=k['losses_ABCD']
        delta,x,y,pct,u,v=paired(lo,[1.e-6]*4)
        self.assertAlmostEqual(delta,k['difference'])
        self.assertAlmostEqual(pct,k['relative_change_pp'])
        self.assertTrue(x<delta<y and u<pct<v)
        self.assertTrue(np.isnan(paired([1.,0.],[1.e-6,0.])[3]))
        self.assertIsNone(classify(1.,1.,1e-6,1e-6))
        self.assertEqual(classify(1.,1.,0.,0.),0)
        self.assertEqual(classify(0.,1e-8,0.,0.),0)
        self.assertEqual(classify(12.,11.,1e-8,1e-8),-1)
        self.assertIsNone(classify(0.,1.1e-8,2e-9,0.))
        self.assertEqual(classify(0.,1.1e-8,1e-10,1e-10),1)

    def test_ambiguous_ties_and_matching(self):
        c=dict(next(registry('contrasts')),through_id='20',tier='secondary')
        rows=[[dict(n_rows=72,scenario='S1',phase='test',mask='ALL',id=f'{i+1:03d}',
                    status='valid',crps_h=v,eligible=True) for v in (2.,3.)] for i in range(20)]
        rows[0][0]['crps_h']=3.
        rows[1][0]['eligible']=False
        rows[2][1]['crps_h']=0.
        fe,effects,ranges=comparison(c,rows,self.boot)
        t=effects[0]
        self.assertEqual((t['wins'],t['losses'],t['ties'],t['ambiguous']),(17,1,0,1))
        self.assertEqual(t['n_eligible'],19)
        self.assertAlmostEqual(t['win_max'],18/19)
        self.assertAlmostEqual(t['win_min'],17/19)
        self.assertTrue(np.isnan(t['win_fraction']))
        self.assertEqual(fe[2]['reason'],'zero_reference')
        self.assertEqual(effects[1]['n_families'],18)
        self.assertEqual(effects[2]['scale'],'matched_absolute')
        self.assertEqual(effects[2]['n_families'],18)
        self.assertEqual(ranges[0]['direction'],'unresolved')
        rows[0][1]['n_rows']=71
        self.assertRaises(ValueError,comparison,c,rows,self.boot)

    def test_reconciliation(self):
        jobs=planned()['S2','001']
        obj=fit('S2','001',jobs)
        idx=reconcile(obj,jobs)
        self.assertTrue(all(not r['n_rows'] for r in idx.values() if r['mask']=='C4'))
        for change in ('missing','extra','ineligible','falsified','calibrated_crps'):
            other=deepcopy(obj)
            r=other['family_metrics'][0]
            if change=='missing':
                other['family_metrics'].pop()
            elif change=='extra':
                other['family_metrics'].append(r)
            elif change=='ineligible':
                r.update(status='unavailable',reason='stratum')
            elif change=='falsified':
                r.update(c0_brier=-1)
            else:
                iso=next(z for z in other['family_metrics'] if z['status']=='valid' and z['method']!='raw')
                iso.update(crps_h=1.)
            self.assertRaises(ValueError,reconcile,other,jobs)

    def test_recovery(self):
        r=dict(scenario='S4',recovery_ari=None,recovery_reason='no discrete truth')
        check_cluster(r)
        self.assertRaises(ValueError,check_cluster,dict(r,recovery_ari=0))
        self.assertRaises(ValueError,check_cluster,dict(r,scenario='S1'))


if __name__=='__main__':
    unittest.main()
