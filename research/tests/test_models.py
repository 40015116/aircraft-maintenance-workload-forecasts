"""Model boundary, independent fits and perturbations. Only registered DEV families."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import root
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

from raf import models as m, cluster as c
from raf.core import digest, encode, jobs, registry, SPEC
from raf.generate import generate, scoped


def dev(sc, route):
    return next(f for f in registry('DEV') if (f['scenario'], f['route']) == (sc, route))


def model_jobs(f, policy, split='F', settings='B'):
    return [j for j in jobs(f) if j['policy'] == policy and j['split'] == split
            and j['setting'] in settings]


def diagnostics():
    return dict(fit_log=[], cluster_fit=[], medoids=[], stability=[], failed_starts=[])


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(threadpool_limits(limits=1).restore_original_limits)
        cls.f = dev('S1', 'H')
        cls.prefix = int(cls.f['prefix'], 16)
        cls.world = generate(cls.f)
        cls.w = cls.world['x']
        cls.v = scoped(cls.w, 'I2')
        cls.h = cls.w['H'][:288]
        cls.y = cls.world['worlds']['B']['Y'][:288]
        cls.js = model_jobs(cls.f, 'I2')
        cls.pred, cls.d = m.fit(cls.v, cls.h, {'B': cls.y}, cls.js, cls.prefix, False)

    def test_L01_source_and_forbidden_columns(self):
        wide = dict(self.w)
        for k in ['C', 'U', 'latent_id', 'N', 'Y', 'stress', 'event', 'row_index',
                  'model', 'phase', 'policy', 'aircraft', 'post_maintenance', 'seed']:
            wide[k] = np.arange(432)[::-1]
            with self.assertRaises(ValueError):
                m.fit(dict(self.v, **{k: wide[k]}), self.h, {'B': self.y}, self.js, self.prefix, False)
        # Re-key shuffled records, discarding the source index.
        ix = np.arange(432)[::-1]
        wide = {k: a[ix] for k, a in wide.items()}
        by_key = np.lexsort((wide['element'], wide['month']))
        rebuilt = {k: a[by_key] for k, a in wide.items()}
        got, _ = m.fit(scoped(rebuilt, 'I2'), self.h, {'B':self.y}, self.js, self.prefix, False)
        self.assertEqual(digest(got), digest(self.pred))
        wrong = dict(self.js[0], id='009')
        with self.assertRaises(ValueError):
            m.fit(self.v, self.h, {'B':self.y}, [wrong], self.prefix, False)
        with self.assertRaises(ValueError):
            m.fit(self.v, self.h, {'B':self.y}, self.js, 0, False)

    def test_L03_no_contemporaneous_observations(self):
        t = 60*6+2
        changed = {k:a.copy() for k,a in self.w.items()}
        for name, value in [('E', .97), ('H', 18.), ('actual_days', 12.), ('S', 40)]:
            changed[name][t] = value
        changed['mean_sortie_duration'] = changed['H']/changed['S']
        changed['E_lag'][t+6] = changed['E'][t]
        v = scoped(changed, 'I2')
        self.assertEqual(np.flatnonzero(v['E_lag'] != self.v['E_lag']).tolist(), [t+6])
        got, _ = m.fit(v, self.h, {'B':self.y}, self.js, self.prefix, False)
        other = np.arange(432) != t+6
        for key in self.pred:
            for col in ('h', 'rate', 'phi'):
                np.testing.assert_array_equal(got[key][col][other], self.pred[key][col][other])

    def test_L04_prefix_truncation_at_each_boundary(self):
        for split, window, target in [('F','provisional',37), ('A','provisional',31),
                                       ('A','final',43), ('F','final',49), ('F','final',61)]:
            ident = dict(self.d['identity'], split=split)
            owners = [j for j in model_jobs(self.f, 'I2', split) if j['dispersion']=='one']
            n = 6*m._EXP['splits'][split][window][1]
            full = n+72 if window=='provisional' else 432
            cut = 6*target
            def issue(length, mutate):
                v = {k:a[:length].copy() for k,a in self.v.items()}
                if mutate:
                    v['P'][cut:] *= 11
                    v['E_lag'][cut:] = .99
                    v['avg_age'][cut:] += 20
                h, rs = m._window(v, self.h[:n], {'B':self.y[:n]}, owners, self.prefix,
                                  ident, window, False, diagnostics())
                return digest([h[:cut], {k:a[:cut] for k,a in rs.items()}])
            ref = issue(full, False)
            self.assertEqual(ref, issue(cut, False))
            self.assertEqual(ref, issue(full, True))
        x, flags = m._design(self.v, 288, 'I2', 'M2', np.ones(432), 1)
        vp = dict(self.v, P=self.v['P'].copy())
        vp['P'][360] *= 1.5
        xp, _ = m._design(vp, 288, 'I2', 'M2', np.ones(432), 1)
        np.testing.assert_array_equal(np.argwhere(x != xp), [[360, flags['columns'].index('P')]])

    def test_L05_conditional_sorties_inner_and_scenario_scope(self):
        js = model_jobs(self.f, 'I1')
        v = scoped(self.w, 'I1')
        base, d = m.fit(v, None, {'B':self.y}, js, self.prefix, False)
        shifted = v['S'].copy()
        shifted[360:] += 37
        altered, _ = m.fit(dict(v, S=shifted), None, {'B':self.y}, js, self.prefix, False)
        for j in js:
            key = j['job']
            if j['model'].endswith('S'):
                self.assertNotEqual(digest(base[key]), digest(altered[key]))
            else:
                self.assertEqual(digest(base[key]), digest(altered[key]))
            np.testing.assert_array_equal(base[key]['h'], self.w['H'])
        y = self.y.copy()
        y[216:] += 43
        _, new = m.fit(v, None, {'B':y}, js, self.prefix, False)
        self.assertTrue(any(new['inner'][k]['phi'] != d['inner'][k]['phi'] for k in base))
        self.assertTrue(all(new['inner'][k]['digest'] == d['inner'][k]['digest'] for k in base))
        # An intervening fit in a different scenario cannot alter the first fit.
        other = dev('S2','S')
        oy = generate(other)
        m.fit(scoped(oy['x'],'I1'), None, {'B':oy['worlds']['B']['Y'][:288] + 7},
              model_jobs(other,'I1'), int(other['prefix'],16), False)
        after, _ = m.fit(v, None, {'B':self.y}, js, self.prefix, False)
        self.assertEqual(digest(base), digest(after))

    def test_L06_invalid_view(self):
        invalid = [dict(self.v, R=['unknown']*432), dict(self.v, D=[np.nan]*432),
                   dict(self.v, month=np.repeat(1,432)), dict(self.v, P=np.ones(431)),
                   dict(self.v, E_lag=np.zeros(432)), dict(self.v, H=self.w['H'])]
        for v in invalid:
            with self.assertRaises(ValueError):
                m.fit(v, self.h, {'B':self.y}, self.js, self.prefix, False)
        with self.assertRaises(ValueError):
            m.fit(self.v, self.w['H'], {'B':self.y}, self.js, self.prefix, False)
        with self.assertRaises(ValueError):
            m.fit(self.v, self.h, {'B':self.world['worlds']['B']['Y']}, self.js, self.prefix, False)

    def test_L09_independent_scale_mean_and_weights(self):
        n=288
        v = self.v
        onehot = np.eye(6)[v['element']-1]
        def z(x):
            return (x-np.mean(x[:n]))/np.std(x[:n])
        # Solve the augmented least-squares problem instead of normal equations.
        B = np.column_stack([np.ones(432), z(np.log(v['P'])), z(v['nominal_days']), onehot])
        X = np.vstack([B[:n], np.sqrt(.01*n)*np.eye(B.shape[1])[1:]])
        rhs = np.r_[np.log(self.h), np.zeros(B.shape[1]-1)]
        coef = np.linalg.lstsq(X, rhs, rcond=None)[0]
        h = np.clip(np.exp(B @ coef), 16., 520.)
        for j in self.js:
            np.testing.assert_allclose(self.pred[j['job']]['h'], h, rtol=2e-13)
        h0 = h[:n]
        k0 = next(j['job'] for j in self.js if j['model']=='M0')
        np.testing.assert_allclose(self.pred[k0]['rate'], self.y.sum()/h0.sum(), rtol=1e-13)
        self.assertNotAlmostEqual(self.y.sum()/h0.sum(), self.y.sum()/self.h.sum(), places=7)
        # Independently solve the normalised rate score system including every R level.
        inputs = np.column_stack([np.ones(432), *[z(v[k]) for k in
            ('month','nominal_days','avg_age','frac_B')], onehot,
            *[v['R']==r for r in ['routine','distributed','constrained']],
            *[z(v[k]) for k in ('P','E_lag','D','duration')]])
        def equation(b):
            r = np.exp(inputs[:n] @ b)
            return (inputs[:n].T @ ((h0*r-self.y)/np.sqrt(r)))/h0.sum()+.01*np.r_[0.,b[1:]]
        solved = root(equation, np.zeros(inputs.shape[1]), method='lm')
        self.assertTrue(solved.success)
        self.assertLess(abs(equation(solved.x)).max(),1e-10)
        k2 = next(j['job'] for j in self.js if j['model']=='M2')
        np.testing.assert_allclose(self.pred[k2]['rate'], np.exp(inputs @ solved.x), rtol=3e-5)
        y = np.ones(20)
        proxy = np.arange(20,dtype=float)+30.
        x = np.arange(20,dtype=float)[:,None]
        with patch.object(m,'HistGradientBoostingRegressor') as gb:
            gb.return_value.n_iter_=80
            gb.return_value.predict.return_value=np.ones(20)
            for name in ('M5','M6'):
                m._rate(x,y,proxy,name,m._address(self.prefix,'I2','F','final')[1])
                _, call = gb.return_value.fit.call_args
                np.testing.assert_array_equal(gb.return_value.fit.call_args.args[1], y/proxy)
                np.testing.assert_array_equal(call['sample_weight'],proxy/proxy.mean())
            first, second = [c.kwargs.copy() for c in gb.call_args_list]
            state, other = first.pop('random_state'), second.pop('random_state')
            self.assertIsNot(state,other)
            np.testing.assert_array_equal(state.get_state()[1],other.get_state()[1])
            self.assertEqual(first,second)
            self.assertEqual(first,m._EXP['design']['booster'])
        for window in ['provisional','final']:
            rr = {r['model']:r for r in self.d['fit_log'] if r['fit']==window}
            self.assertTrue(all(r['gradient']<=1.e-7 for r in rr.values() if 'gradient' in r))
            self.assertEqual(rr['M2']['fields'][:-4],rr['M3']['fields'][:-1])
            self.assertEqual(rr['M2']['fields'][-4:],['P','E_lag','D','duration'])
            self.assertEqual(rr['M3']['fields'][-2:],['R','K'])
            self.assertEqual(rr['M6']['fields'],rr['M2']['fields'])
            self.assertEqual(rr['M5']['fields'],rr['M1']['fields'])
            self.assertEqual(rr['M0']['fields'],[])

    def test_L10_edge_structure_and_ties(self):
        rng = m._address(self.prefix, 'I2','F','final')[0]
        def start(k,i):
            return rng(0,k,i)
        v = dict(self.v)
        for key in ['P','E_lag','D','duration']:
            v[key] = np.full(432,.5)
        v['P'][360:] = 4.
        v['R'] = np.array(['routine']*360+['constrained']*72)
        p,d = m.fit(v,self.h,{'B':self.y},self.js,self.prefix,False)
        result = {j['model']:p[j['job']] for j in self.js if j['dispersion']=='one'}
        self.assertEqual(digest(result['M1R']),digest(result['M3']))
        self.assertEqual(digest(result['M2']),digest(result['M4']))
        self.assertEqual(d['partition']['k'],1)
        self.assertEqual(d['partition']['keys'],['01-E01'])
        self.assertEqual(d['partition']['constant'].sum(),72)
        final = next(r for r in d['fit_log'] if r['fit']=='final' and r['model']=='M2')
        self.assertEqual(final['flags']['R=constrained']['later_use'],72)
        self.assertEqual(final['flags']['P']['departures'],72)
        x = np.repeat([0.,1.],10)[:,None]*np.ones((1,4))
        keys, records, failed = c.partition(x,start)
        self.assertEqual(keys,(0,10))
        self.assertEqual(records[0]['silhouette'],1.)
        self.assertFalse(failed)
        label, nearest, outside, _ = c.assign(np.array([[.5]*4,[4.]*4]),x,keys)
        np.testing.assert_array_equal(label,[0,1])
        np.testing.assert_array_equal(nearest,[.5,3.])
        np.testing.assert_array_equal(outside,[False, True])
        k, candidates, _ = c.partition(x[1:],start)
        self.assertEqual(len(k),1)
        self.assertFalse(candidates[0]['eligible'])
        with patch.object(c, '_alternate',return_value=(None,100,'iteration limit')):
            with self.assertRaises(ArithmeticError):
                c.partition(x,start)
        tiny = np.array([[0.,0.,1.],[0.,0.,1.],[1.,1.,0.]])
        group = np.array([0,0,1])
        self.assertAlmostEqual(c.silhouette(tiny,group,2),silhouette_score(tiny,group,metric='precomputed'))

    def test_L11_variant_alone_and_job_order(self):
        js = model_jobs(self.f,'I2',settings='BN')
        labels = {'B':self.y,'N':self.world['worlds']['N']['Y'][:288]}
        allpred, _ = m.fit(self.v,self.h,labels,js[::-1],self.prefix,False)
        solo, _ = m.fit(self.v,self.h,{'N':labels['N']},[j for j in js if j['setting']=='N'],
                        self.prefix,False)
        self.assertEqual(digest(allpred),digest({**self.pred,**solo}))

    def test_L12_recovery_sentinel_and_deletions(self):
        f = dev('S4','K')
        w = generate(f)
        js = [j for j in model_jobs(f,'I2') if j['model']=='M3']
        _, d = m.fit(scoped(w['x'],'I2'), w['x']['H'][:288], {'B':w['worlds']['B']['Y'][:288]},
                     js, int(f['prefix'],16), True)
        m.recover(d, ['sentinel']*432)
        self.assertFalse(d['cluster_state'])
        self.assertTrue(all(r['recovery_ari'] is None and r['recovery_reason']=='no discrete truth'
                            for r in d['cluster_phase']))
        self.assertEqual(len(d['stability']),12)
        for i,b in enumerate(d['stability']):
            self.assertEqual((b['first_month'],b['last_month']), (4*i+1,4*i+4))
            self.assertEqual((b['n_retained'],b['n_assigned']),(264,288))
            self.assertTrue(-1 <= b['ari'] <= 1)
        d1 = json.loads(encode(self.d))
        with self.assertRaises(ValueError):
            m.recover(d1,None)
        bad = self.world['truth'].copy()
        bad[25] = 'sentinel'
        with self.assertRaises(ValueError):
            m.recover(d1,bad)
        m.recover(d1, self.world['truth'])
        test = next(r for r in d1['cluster_phase'] if r['phase']=='test')
        self.assertAlmostEqual(test['recovery_ari'],adjusted_rand_score(
            self.world['truth'][360:],d1['partition']['labels'][360:]))
        self.assertEqual(sum(r['count'] for r in d1['cluster_state'] if r['phase']=='test'),72)
        self.assertEqual(c.recovery('S1',['C1','C1'],[1,1])[0],None)
        self.assertEqual(c.ari([1,1],[2,2]),1.)
        edge = json.loads((SPEC/'fixtures/edge_cases.json').read_text())['S4']
        self.assertEqual(c.recovery('S4',edge['true'],edge['assigned']),(None,edge['reason']))
        self.assertEqual(c.ari(edge['assigned'],edge['stability_against']),edge['stability_ARI'])

    def test_strata_zero_laws_and_no_refit(self):
        h,y = np.ones(72),np.zeros(72)
        for n in (14,15):
            rate = np.r_[np.ones(72-n), 2*np.ones(n)]
            a = m._spread(h, rate, y)
            self.assertEqual(a['n_high'],n)
            self.assertEqual(a['low'] is not None,n==15)
        self.assertEqual(m._spread(h,h,h)['phi'],0.)
        self.assertEqual(m._spread(h,y,y)['phi'],0.)
        with self.assertRaises(ArithmeticError):
            m._spread(h,y,h)
        for model in ('M0','M1','M5'):
            pred, log = m._rate(h[:,None], y, h, model, None)
            self.assertTrue(log['zero_training'] and np.all(pred==0))
        for j in self.js:
            if j['dispersion']=='two':
                p, owner = self.pred[j['job']], self.pred[j['mean_pair']]
                self.assertIs(p['rate'],owner['rate'])
                self.assertIs(p['h'],owner['h'])
                inner = self.d['inner'][j['mean_pair']]
                mu = inner['h']*inner['rate']
                d = (self.y[216:]-mu)**2/(inner['h']*inner['rate']**1.5)
                self.assertEqual(inner['cutoff'],np.median(mu))
                self.assertAlmostEqual(inner['phi'],d.mean())
                self.assertAlmostEqual(inner['low'],d[mu<=np.median(mu)].mean())
                self.assertAlmostEqual(inner['high'],d[mu>np.median(mu)].mean())
                self.assertFalse(p['rate'].flags.writeable)
        self.assertEqual(sum(r['model']!='hours' for r in self.d['fit_log']),
                         2*sum(j['dispersion']=='one' for j in self.js))
