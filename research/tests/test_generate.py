"""Independent DEV checks on the generator, coupling and scoped joins."""
import hashlib
import json
import math
from statistics import NormalDist
import unittest

import mpmath as mp
import numpy as np

from raf import generate as g
from raf.core import GEN, SPEC, digest, registry, rows


def dev(scenario):
    return next(f for f in registry('DEV') if f['scenario']==scenario)


def independent_rng(f, role):
    if f not in registry('DEV'):
        raise ValueError('DEV only')
    return np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(int(f[role],16))))


def close(got, expected):
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=1e-11)


def midpoints(words):
    return np.array([((int(w)//4096)*2 + 1) / (2**53) for w in words])


# Explicit row equations, independent of the implementation's reshape/swap.
INDEX = np.array([[72*(8*element+aircraft)+t for aircraft in range(8)]
                  for t in range(72) for element in range(6)])
FIX = SPEC / 'fixtures'
EDGE = json.loads((FIX/'edge_cases.json').read_text())


class FixedState:
    """Observe every distribution passed to choice, forcing one fixed state."""
    def __init__(self, state):
        self.state = state
        self.distributions = []

    def choice(self, n, p):
        if n == 4:
            self.distributions.append(p.copy())
            return self.state
        if n != 3:
            raise ValueError('unexpected category count')
        return 0

    def lognormal(self, **kwargs):
        return 1.

    def beta(self, *args):
        return .5


class TestGenerate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = dev('S1')
        cls.df, cls.x, cls.truth, cls.plan = g.upstream(cls.f)
        cls.world = g.generate(cls.f)

    def test_L06_keys_views_and_aircraft_failures(self):
        ctx = g.cg.generate_contexts(g.CFG,'S1',int(self.f['id']),independent_rng(self.f,'context'))
        ctx = ctx.sort_values(['month','element_id']).reset_index(drop=True)
        g.validate(self.df,self.f,ctx)
        for key,bad in [('aircraft_id','A002'), ('element_id','E03'), ('month',2),
                        ('simulation_id',77), ('scenario_id','S4'),
                        ('environment_severity',.91), ('support_regime','other'),
                        ('nominal_sortie_duration', np.nan)]:
            broken = self.df.copy()
            broken.loc[0,key] = bad
            with self.assertRaises(ValueError):
                g.validate(broken,self.f,ctx)
        with self.assertRaises(ValueError):
            g.validate(self.df.iloc[:-1],self.f,ctx)
        for k in ['issued_through','source_E_month','roster_known_through','element','month','E_lag']:
            broken = self.x[k].copy()
            broken[360] = broken[361] if k in ('element','E_lag') else broken[360] + 1
            with self.assertRaises(ValueError):
                g.scoped({**self.x,k:broken},'I2')
        missing = self.x.copy()
        del missing['E_lag']
        with self.assertRaises((KeyError, ValueError)):
            g.scoped(missing,'I2')
        with self.assertRaises(ValueError):
            g.generate(dict(self.f, count=self.f['severity']))
        for policy in ('I1','I2'):
            v = g.scoped(dict(self.x,C=self.truth,N=np.arange(432),Y=np.ones(432)),policy)
            self.assertFalse({'N','Y','C','simulation_id','issued_through'} & set(v))
            self.assertTrue(all(not a.flags.writeable for a in v.values()))
            self.assertEqual(len(v['month']),432)
            for t in range(1,73):
                np.testing.assert_array_equal(v['element'][v['month']==t], np.arange(1,7))

    def test_L07_calendar_lag_and_all_keyed_aggregates(self):
        for scenario in ['S1','S2','S3','S4']:
            f = dev(scenario)
            df, x, truth, _ = g.upstream(f)
            self.assertEqual(truth is None,scenario=='S4')
            r = independent_rng(f,'roster')
            effects = r.normal(0,.10,6)
            assigned = np.arange(48) < 24
            r.shuffle(assigned)
            chosen = np.arange(48) < 36
            r.shuffle(chosen)
            upgrade = np.full(48,73)
            upgrade[chosen] = r.integers(37,53,36)
            roster = np.array([(r.uniform(60.,180.),r.normal(0,.20),r.normal(0,.15),
                                r.lognormal(0,.10),r.integers(1,13)) for i in range(48)])
            age,un,ul,mult,phase = roster.T
            t = np.arange(1,73)
            due = (t[None,:]-phase[:,None]) % 12 == 0
            conf = t[None,:] >= upgrade[:,None] if scenario=='S3' else np.tile(assigned[:,None],(1,72))
            self.assertEqual(conf[:,0].sum(),0 if scenario=='S3' else 24)
            self.assertEqual(conf[:,51].sum(),36 if scenario=='S3' else 24)
            self.assertTrue((due.sum(1)==6).all())
            np.testing.assert_array_equal(df.configuration_block=='B',conf.ravel())
            np.testing.assert_array_equal(df.scheduled_maintenance_days>0,due.ravel())
            np.testing.assert_array_equal(df.post_scheduled_maintenance.values.reshape(48,72)[:,0],0)
            np.testing.assert_array_equal(df.post_scheduled_maintenance.values.reshape(48,72)[:,1:],due[:,:-1])
            ages = (age[:,None]+(t-1)).ravel()
            close(df.aircraft_age_months, ages)
            close(df.aircraft_random_effect_count,np.repeat(un,72))
            close(df.aircraft_random_effect_labour,np.repeat(ul,72))
            close(df.element_random_effect_count,np.repeat(effects,8*72))
            close(df.aircraft_utilisation_multiplier,np.repeat(mult,72))
            close(x['frac_B'],conf.ravel()[INDEX].mean(1))
            close(x['avg_age'],ages[INDEX].mean(1))
            close(x['nominal_days'],7*due.ravel()[INDEX].mean(1))
            ru = independent_rng(f,'utilisation')
            actual = np.zeros(3456, int)
            actual[due.ravel()] = 4+ru.poisson(3,size=288)
            np.testing.assert_array_equal(df.scheduled_maintenance_days,actual)
            close(x['actual_days'],actual[INDEX].mean(1))
            center = 22*df.planned_tempo_index.to_numpy()*np.repeat(mult,72)
            H = np.clip(center*np.exp(-.09*actual+.18*ru.standard_normal(3456)),2,65)
            close(df.flying_hours,H)
            S = np.maximum(1,ru.poisson(np.maximum(H/df.nominal_sortie_duration.to_numpy(),1e-9)))
            np.testing.assert_array_equal(df.sorties,S)
            close(x['H'],H[INDEX].sum(1))
            np.testing.assert_array_equal(x['S'],S[INDEX].sum(1))
            self.assertNotEqual(x['E'][354],x['E'][355])
            for element in range(6):
                np.testing.assert_array_equal(x['E_lag'][element::6],np.r_[.5,x['E'][element::6][:-1]])
            for name, col in g.FIELDS.items():
                np.testing.assert_array_equal(df[col].to_numpy()[INDEX],np.repeat(x[name][:,None],8,axis=1))

    def test_L08_entry_month_and_all_transition_rows(self):
        for s in ('S1','S2','S3'):
            config = GEN['scenario_markov'][s]
            base = config if s=='S1' else config['early']
            self.assertAlmostEqual(sum(base['initial_probs']),1.)
            for state in range(4):
                driver = FixedState(state)
                ctx = g.cg.generate_contexts(g.CFG,s,1,driver)
                self.assertTrue((ctx.true_context_state=='C'+str(state+1)).all())
                p = np.array(driver.distributions).reshape(6,72,4)
                self.assertTrue((p>=0).all())
                close(p.sum(axis=2),1.)
                expected = [base['initial_probs']]
                for destination in range(2,73):
                    law = base
                    if s=='S2' and destination >= 61:
                        law = config['test']
                    if s=='S3' and destination >= 37:
                        law = config['late']
                    expected.append(law['transition'][state])
                for element in range(6):
                    np.testing.assert_array_equal(p[element],expected)

    def test_fixture_interventions_and_uniform_endpoints(self):
        inp = EDGE['intervention_inputs']
        self.assertEqual((inp['t']-36.5)/36,inp['T_star'])
        for r in rows(FIX/'interventions.csv'):
            s = r['setting']
            par = g.parameters(s,*[inp[k] for k in ('E','D','P','R','H_aircraft','A_months','t','B')])
            for key,value in par.items():
                close(value,float(r[key]))
            for a,b in [('lambda_direct','lambda'),('kappa','kappa'),('sigma','sigma'),
                        ('log_location_shift','shift')]:
                close(GEN['settings'][s][a],float(r[b]))
        raw = [int(w,16) for w in EDGE['uniform_words_hex']]
        u = g.uniform(raw)
        np.testing.assert_array_equal(u,EDGE['uniform_expected'])
        np.testing.assert_array_equal(u,midpoints(raw))
        # Include equality at a rational NB jump, along with extreme quantiles.
        us = np.r_[u,.25,np.nextafter(.25,1.),np.nextafter(.25,0.)]
        ns = g.inverse(np.full(len(us),2.),2.,us)
        with mp.workdps(70):
            for n,p in zip(ns,us):
                cdf = lambda j: 1-(int(j)+3)*mp.power(2,-int(j)-2)
                self.assertTrue(cdf(n-1)<mp.mpf(float(p))<=cdf(n))
        np.testing.assert_array_equal(ns[2:],[0,1,0])

    def test_moments_counts_and_event_prefixes(self):
        # Recompute the intervention laws from raw aircraft columns and aggregate
        # analytically. The count inversion check uses the NB probability recurrence.
        f, d, worlds = self.f, self.df, self.world['worlds']
        e = d.environment_severity.to_numpy()-.3
        delta = d.support_dispersion.to_numpy()-.3
        q = np.clip(d.planned_tempo_index.to_numpy()-1,0,None)
        stress = (d.support_regime=='constrained').to_numpy().astype(float)
        age = (d.aircraft_age_months.to_numpy()-120)/60
        cfg = (d.configuration_block=='B').to_numpy().astype(float)
        cn = e*(.55+.30*delta) + .50*delta + .20*q + .18*stress
        cl = .45*e + .60*delta + .30*stress
        mean0 = (d.flying_hours.to_numpy()/40 *
                 np.exp(d.aircraft_random_effect_count.to_numpy()+d.element_random_effect_count.to_numpy()) *
                 np.exp(.18*age-.20*cfg-(d.month.to_numpy()-36.5)/600))
        median0 = 8*np.exp(d.aircraft_random_effect_labour.to_numpy()+.1*age-.08*cfg)
        cu = independent_rng(f,'count').bit_generator.random_raw(3456)
        self.assertEqual(hashlib.sha256(cu.tobytes()).hexdigest(),self.world['receipt']['count'])
        u = midpoints(cu)
        nmax = max(int(w['an'].max()) for w in worlds.values())
        raw = independent_rng(f,'severity').bit_generator.random_raw(3456*nmax)
        normal = NormalDist().inv_cdf
        z = np.fromiter(map(normal,midpoints(raw)),float).reshape(nmax,3456)
        linked = {}
        for s,w in worlds.items():
            strength = {'N':0., 'W':.25}.get(s,1.)
            k = 1.25 if s=='C' else 2.5
            sigma = .90 if s=='L' else .60
            m = mean0*np.exp(strength*cn)
            med = median0*np.exp(strength*cl)*math.exp(-.225 if s=='L' else 0)
            event_mean = med*math.exp(sigma**2/2)
            event_var = med**2*math.exp(sigma**2)*math.expm1(sigma**2)
            variance = event_var*m+(m+m*m/k)*event_mean**2
            zero = (k/(k+m))**k
            close(w['M'],(m*event_mean)[INDEX].sum(1))
            close(w['V'],variance[INDEX].sum(1))
            close(w['zero'],zero[INDEX].prod(1))
            close(w['log_direct'],strength*(cn+cl)[INDEX[:,0]])
            counts = np.empty(3456,dtype=int)
            counts[INDEX] = w['an']
            mass, cdf = zero, zero.copy()
            below = np.zeros(3456)
            for j in range(1,int(counts.max())+1):
                active = counts >= j
                below[active] = cdf[active]
                mass = mass*(1+(k-1)/j)*m/(m+k)
                cdf[active] += mass[active]
            self.assertTrue(((below<u)&(u<=cdf)).all())
            y = np.zeros(3456)
            events = []
            for j in range(int(counts.max())):
                active = counts > j
                v = med*np.exp(sigma*z[j])
                y[active] += v[active]
                events.append(v)
                block = raw[j*3456:(j+1)*3456].tobytes()
                self.assertEqual(w['words'][j],hashlib.sha256(block).hexdigest())
            self.assertEqual(w['severity_end'],3456*len(events)-1)
            close(w['ay'],y[INDEX])
            close(w['Y'],y[INDEX].sum(1))
            np.testing.assert_array_equal(w['N'],counts[INDEX].sum(1))
            linked[s] = (m,med,counts,events)
        for i in [0,2]:
            np.testing.assert_array_equal(linked['B'][i],linked['L'][i])
        for j,(b,c) in enumerate(zip(linked['B'][3],linked['C'][3])):
            shared = np.minimum(linked['B'][2],linked['C'][2])>j
            np.testing.assert_array_equal(b[shared],c[shared])
        for s in 'CL':
            close(worlds[s]['M'],worlds['B']['M'])
            self.assertTrue((worlds[s]['V']>worlds['B']['V']).all())
        close(worlds['L']['zero'],worlds['B']['zero'])
        self.assertTrue((worlds['C']['zero']>worlds['B']['zero']).all())
        close(linked['N'][0],mean0)
        close(linked['N'][1],median0)
        for i in [0,1]:
            close(np.log(linked['W'][i]/linked['N'][i]),.25*np.log(linked['B'][i]/linked['N'][i]))

    def test_L11_independent_setting_order_and_pit(self):
        rev = g.generate(self.f,'LCWNB')
        solo = g.generate(self.f,'C')
        self.assertEqual(digest(self.world),digest(rev))
        for k in ['x','truth','pit','receipt']:
            self.assertEqual(digest(self.world[k]),digest(solo[k]))
        self.assertEqual(digest(self.world['worlds']['C']),digest(solo['worlds']['C']))
        self.assertEqual(self.plan,solo['receipt']['plan'])
        raw = independent_rng(self.f,'pit').bit_generator.random_raw(432)
        self.assertEqual(hashlib.sha256(raw.tobytes()).hexdigest(),solo['receipt']['pit'])
        index = 72*(self.x['element']-1) + self.x['month']-1
        np.testing.assert_array_equal(solo['pit'],midpoints(raw)[index])
