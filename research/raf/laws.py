"""Frozen compound-Poisson, point and empirical forecasts (RIE27-P1-v1).

The row index is always the position within a canonical issued batch. A
point law uses finite zero placeholders for the unused a, b and log_atom.
The empirical law is identifiable by its sorted training support "train".
Only a scoring or audit call takes an evaluation label.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import i0e, i1e
from scipy.stats import ncx2

from .reference import Series, at_atom, precise, reference, require

ROOT = Path(__file__).resolve().parents[1] / 'protocol'
QUANTILES = (0.1, 0.5, 0.9)
QCOLS = ('q10', 'q50', 'q90')
TAILS = ('T0', 'Q80', 'Q95', 'A100', 'A120')


def _vec(x, n=None, *, positive=False):
    x = np.asarray(x, dtype=float)
    require(x.ndim == 1 and len(x) > 0 and (n is None or len(x) == n),
            'invalid vector length')
    require(np.isfinite(x).all() and np.all(x > 0 if positive else x >= 0),
            'invalid input value')
    return x


def _prob(*args):
    for x in args:
        require(np.all((0 <= x) & (x <= 1)), 'invalid probability')


def _thresholds(thresholds):
    require(thresholds and set(thresholds) <= set(TAILS), 'unknown threshold')
    _vec(list(thresholds.values()))
    return sorted(thresholds, key=thresholds.get)


def _law(h, rate, phi):
    h = _vec(h, positive=True)
    r = _vec(rate, len(h))
    p = _vec(np.broadcast_to(phi, h.shape), len(h))
    point = (r == 0) | (p == 0)
    mu, a, b = h * r, np.zeros_like(r), np.zeros_like(r)
    require(np.all(np.isfinite(mu)) and np.all((mu > 0) | (r == 0)), 'mean underflow')
    m = ~point
    a[m] = 2*h[m]*np.sqrt(r[m])/p[m]
    b[m] = p[m]*np.sqrt(r[m])/2
    for left, right in ((a[m]*b[m], mu[m]),
                        (2*a[m]*b[m]**2, p[m]*h[m]*r[m]**1.5)):
        require(np.all((left > 0) & (right > 0) & np.isfinite(left) & np.isfinite(right)
                       & (abs(left-right) <= 1e-12 + 1e-11*abs(right))), 'law identity')
    return dict(h=h, rate=r, phi=p, point=point, mu=mu, a=a, b=b,
                p0=np.where(point, mu == 0, np.exp(-a)), log_atom=-a)


def _tails(a, b, x):
    """Evaluate both tails directly, including at zero. No 1 - CDF route."""
    f = np.exp(-a)
    s = -np.expm1(-a)
    x = np.broadcast_to(x, a.shape)
    m = x > 0
    if m.any():
        f[m] = ncx2.sf(2*a[m], 2, 2*x[m]/b[m])
        s[m] = ncx2.cdf(2*a[m], 2, 2*x[m]/b[m])
    for i in np.flatnonzero((f < 0) | (s < 0) | (f > 1) | (s > 1) |
                            (abs(f + s - 1) > 2e-10) | ~np.isfinite(f + s)):
        ff, ss = precise(a[i], b[i], x[i])
        require(abs(ff-f[i]) <= 1e-8 and abs(ss-s[i]) <= 1e-8, 'tail disagreement')
        f[i], s[i] = ff, ss
    _prob(f, s)
    require(np.all(abs(f+s-1) <= 2e-10), 'tail complement')
    return f, s


def _tail(d, tau):
    m = ~d['point']
    s = (d['mu'] > tau).astype(float)
    f, s[m] = _tails(d['a'][m], d['b'][m], tau)
    require(np.all(f + 2e-10 >= d['p0'][m]), 'CDF monotonicity')
    return s


def training_law(h, rate, phi, tau):
    """Final-training calibration only. Excludes any outcome labels."""
    d = _law(h, rate, phi)
    require(tau >= 0 and math.isfinite(tau), 'bad threshold')
    d['T0'] = _tail(d, tau)
    return d


def training_tail(h, rate, phi, tau):
    return training_law(h, rate, phi, tau)['T0']


def _brackets(a, b, q):
    """Vector bisection, independent comparison for a near equality."""
    atom = -a >= np.log(q)
    for i in np.flatnonzero(abs(a + np.log(q)) <= 1e-13):
        atom[i] = at_atom(a[i], q[i])
    lo = np.zeros_like(a)
    hi = np.where(atom, 0., b * (a + 12*np.sqrt(2*a) + 12))
    active = np.flatnonzero(~atom)

    def probe(i, x):
        f = ncx2.sf(2*a[i], 2, 2*x/b[i])
        _prob(f)
        top = f >= q[i]
        for j in np.flatnonzero(abs(f - q[i]) <= 1e-14):
            top[j] = precise(a[i[j]], b[i[j]], x[j], q[i[j]])
        return top, f

    if len(active):
        remaining = active
        for doublings in range(65):
            ok, _ = probe(remaining, hi[remaining])
            remaining = remaining[~ok]
            if not len(remaining):
                break
            require(doublings < 64, 'cannot enclose quantile')
            hi[remaining] *= 2
    for _ in range(160):
        if not len(active):
            break
        mid = lo[active] + (hi[active] - lo[active])/2
        stuck = (lo[active] == mid) | (hi[active] == mid)
        if stuck.any():
            for i in active[stuck]:
                lo[i], hi[i] = Series(a[i], b[i], 0., tight=True).inverse(q[i])
            active = active[~stuck]
            mid = mid[~stuck]
            if not len(active):
                break
        top, f = probe(active, mid)
        hi[active[top]] = mid[top]
        lo[active[~top]] = mid[~top]
        # Use a tighter width than required, to minimise ambiguous coverage.
        done = (hi[active] - lo[active] <= 4e-9) & top & (abs(f-q[active]) <= 1e-6)
        active = active[~done]
    require(not len(active), 'bisection limit')
    idx = np.flatnonzero(~atom)
    if len(idx):
        went_high, residual = probe(idx, hi[idx])
        low_pos = idx[lo[idx] > 0]
        require(went_high.all() and (abs(residual - q[idx]) <= 1e-6).all()
                and not (len(low_pos) and probe(low_pos, lo[low_pos])[0].any())
                and np.all(hi[idx] > lo[idx])
                and np.all(hi[idx]-lo[idx] <= 1e-6 + 1e-8*hi[idx]), 'quantile bracket')
    return lo, hi


def issue(h, rate, phi, thresholds):
    d = _law(h, rate, phi)
    m = ~d['point']
    ii = np.flatnonzero(m)
    lower, upper = _brackets(np.tile(d['a'][m], 3), np.tile(d['b'][m], 3),
                             np.repeat(QUANTILES, len(ii)))
    for j, col in enumerate(QCOLS):
        lo, hi = d['mu'].copy(), d['mu'].copy()
        lo[ii] = lower.reshape(3,-1)[j]
        hi[ii] = upper.reshape(3,-1)[j]
        d[col + '_lo'], d[col] = lo, hi
    require(np.all((d['q10'] <= d['q50']) & (d['q50'] <= d['q90'])), 'unordered quantiles')
    prev = np.ones(len(m))
    for k in _thresholds(thresholds):
        d[k] = _tail(d, thresholds[k])
        require(np.all(d[k] <= prev + 2e-10), 'unordered tails')
        prev = d[k]
    return d


def empirical(train, n, thresholds):
    x = np.sort(_vec(train))
    require(isinstance(n, (int, np.integer)) and n > 0, 'empirical batch size')
    def constant(v):
        return np.full(n, v, dtype=float)
    d = dict(train=x, mu=constant(x.mean()), p0=constant(np.mean(x == 0)))
    for q, col in zip(QUANTILES, QCOLS):
        v = x[math.ceil(len(x)*q) - 1]
        require(np.mean(x < v) < q <= np.mean(x <= v), 'empirical inverse')
        d[col] = d[col + '_lo'] = constant(v)
    for k in _thresholds(thresholds):
        d[k] = constant(np.mean(x > thresholds[k]))
    return d


def _c0_score(x, y):
    n = len(x)
    gini = np.dot(2*np.arange(1, n+1) - n-1, x) / n**2
    loss = np.mean(abs(x[None, :] - y[:,None]), axis=1) - gini
    for i in np.flatnonzero(loss < 0):
        direct = _c0_pair(x, y[i])
        require(abs(direct - loss[i]) < 1e-6, 'empirical cancellation')
        loss[i] = direct
    return loss


def _c0_pair(x, y):
    return float(np.mean(abs(x-y)) - np.mean(abs(x[:,None] - x[None,:]))/2)


def _observed(d, y):
    """Direct observation joins including left limits for every atom."""
    if 'train' in d:
        x = d['train']
        f = np.searchsorted(x, y, 'right') / len(x)
        left = np.searchsorted(x, y, 'left') / len(x)
        return _c0_score(x, y), f, left, 1-f, np.zeros_like(y)

    m = ~d['point']
    a, b, z, mu = d['a'][m], d['b'][m], y[m], d['mu'][m]
    f = (y >= d['mu']).astype(float)
    s = (y < d['mu']).astype(float)
    left = (y > d['mu']).astype(float)
    t = np.zeros_like(y)
    loss = abs(d['mu'] - y)
    if m.any():
        ff, ss = _tails(a, b, z)
        tt = ncx2.cdf(2*z/b, 4, 2*a)
        for j in np.flatnonzero((tt < 0) | (tt > 1) | ~np.isfinite(tt)):
            v = Series(a[j], b[j], z[j], tight=True).moment(z[j])
            require(abs(v-tt[j]) <= 1e-8, 'moment disagreement')
            tt[j] = v
        _prob(tt)
        f[m], s[m], t[m] = ff, ss, tt
        left[m] = np.where(z == 0., 0., ff)
        loss[m] = z*(2*ff-1) + mu*(1-2*tt-(i0e(a)+i1e(a)))
        # An unexpectedly negative or roundoff-sized result must be resolved
        # independently, without truncating to zero.
        for i in np.flatnonzero(m & (loss <= 64*np.finfo(float).eps*(y + d['mu']))):
            _, ref, _ = reference(d['a'][i], d['b'][i], y[i])
            require(abs(ref - loss[i]) <= 1e-6, 'score cancellation')
            loss[i] = ref
    return loss, f, left, s, t


def score(issued, y, u):
    d = issued
    y, u = _vec(y, len(d['mu'])), _vec(u, len(d['mu']))
    _prob(u)
    loss, f, left, s, t = _observed(d, y)
    pit = left + u*(f-left)
    _prob(f, left, pit, s)
    require(np.all((f >= left) & (f + 2e-10 >= d['p0'])), 'CDF order')
    l, h = d['q10'], d['q90']
    low, high = y < l, y > h
    refined = np.zeros_like(low)
    if 'train' not in d:
        for q, col in zip(QUANTILES, QCOLS):
            touched = (~d['point']) & (d[col] > 0) & (y >= d[col+'_lo']) & (y <= d[col])
            for i in np.flatnonzero(touched):
                above = precise(d['a'][i], d['b'][i], y[i], q)
                refined[i] = True
                if q == .1:
                    low[i] = not above
                if q == .9:
                    high[i] = above
    width = h-l
    interval_score = width + 10*(np.maximum(l-y,0) + np.maximum(y-h,0))
    require(np.all((loss >= 0) & (width >= 0) & (interval_score >= 0)
                   & np.isfinite(interval_score + loss)), 'invalid score')
    return dict(crps=loss, pit=pit, cdf=f, left=left, tail=s, moment=t,
                low_miss=low, high_miss=high, coverage=~(low | high),
                width=width, interval_score=interval_score, refined=refined)


def refine_tail(issued, tau, offsets):
    d = issued
    if 'train' in d:
        return np.full(len(offsets), np.mean(d['train'] > tau))
    return np.array([float(d['mu'][i] > tau) if d['point'][i]
                     else precise(d['a'][i], d['b'][i], tau)[1] for i in offsets])


def refine_score(issued, y, offsets):
    d = issued
    if 'train' in d:
        return np.array([_c0_pair(d['train'], y[i]) for i in offsets])
    return np.array([abs(d['mu'][i] - y[i]) if d['point'][i]
                     else reference(d['a'][i], d['b'][i], y[i])[1] for i in offsets])


def select(records, empty=None):
    """Stream a ledger containing only parameters, never evaluation outcomes.

    For each job the offset 0 is the first (month, element) in that phase.
    A missing spread diagnostic can be represented by issued=None. Log its
    empty stratum unless another family supplies that stratum. Every point
    law is audited. Identical keys selected in multiple ways count once.
    """
    winners, strata, points, batches = {}, set(), set(), set()

    def keep(label, value, off):
        key = job, phase, int(off)
        candidate = float(value), key
        if label not in winners or candidate < winners[label]:
            winners[label] = candidate

    for meta, phase, d in records:
        job = meta.get('job') or meta['c0']
        scenario, split, setting = meta['scenario'], meta['split'], meta['setting']
        require(phase in ('validation', 'test') and (job, phase) not in batches,
                'duplicate or invalid ledger batch')
        batches.add((job, phase))
        if meta.get('model', 'C0') == 'C0':
            require(d is not None and len(d['mu']), 'missing empirical law')
            keep((scenario, phase, 'C0', split, setting), 0., 0)
            continue
        group = scenario, phase, meta['arm']
        first = group + ('first', meta['model'])
        strata.add(first)
        for col in ('a','b','mu','phi'):
            strata.update([group + (col,'min'), group + (col,'max')])
        for col in QCOLS:
            strata.add((scenario,phase,'atom',col))
        if setting != 'B':
            strata.add((scenario,phase,'variant',setting))
        if d is None:
            require(meta['arm'] == 'dispersion', 'unexpected absent issued batch')
            continue
        point = np.asarray(d['point'], dtype=bool)
        require(len(point) > 0, 'empty batch')
        for j in np.flatnonzero(point):
            points.add((job, phase, int(j)))
        if setting != 'B':
            keep((scenario,phase,'variant',setting), 0., 0)
        pos = np.flatnonzero(~point)
        if not len(pos):
            continue
        keep(first, 0., pos[0])
        for col in ('a','b','mu','phi'):
            v = _vec(d[col], len(point))[pos]
            require(np.all(v > 0), 'invalid positive law in ledger')
            for suffix, sign, idx in [('min',1,np.argmin(v)),('max',-1,np.argmax(v))]:
                keep(group + (col,suffix), sign*v[idx], pos[idx])
        for col, q in zip(QCOLS, QUANTILES):
            delta = abs(np.asarray(d['p0'])[pos] - q)
            j = np.argmin(delta)
            keep((scenario,phase,'atom',col), delta[j], pos[j])
    if empty is not None:
        empty.extend('/'.join(k) for k in sorted(strata - winners.keys()))
    return sorted({v[1] for v in winners.values()} | points)


def _validate_atomic(d, i, y, loss, f, left, s, thresholds):
    support = d['train'] if 'train' in d else np.asarray([d['mu'][i]])
    alternate = _c0_pair(support, y)
    delta = abs(alternate - loss)
    require(delta <= 1e-6, 'atomic score disagreement')
    require(f == np.mean(support <= y) and left == np.mean(support < y)
            and abs(s - np.mean(support > y)) < 1e-12
            and d['p0'][i] == np.mean(support == 0), 'atomic probabilities')
    for k, t in thresholds.items():
        require(d[k][i] == np.mean(support > t), 'atomic threshold')
    for col, q in zip(QCOLS, QUANTILES):
        v = d[col][i]
        require(np.mean(support < v) < q <= np.mean(support <= v),
                'atomic quantile inequality')
    return dict(offset=i, kind='empirical' if 'train' in d else 'point',
                probability_max=0., quantile_max_h=0., crps_max_h=float(delta),
                reference_bound_h=0., reference_bound_p=0.)


def audit(issued, y, offsets, thresholds):
    """Check only preselected cases. Retain the complete numerical receipt."""
    d = issued
    y = _vec(y, len(d['mu']))
    offsets = [int(i) for i in offsets]
    require(len(set(offsets)) == len(offsets) and all(0 <= i < len(y) for i in offsets),
            'invalid reference indices')
    _thresholds(thresholds)
    receipt = []
    if offsets:
        l, f, left, s, t = _observed(d, y)
    for i in offsets:
        x = float(y[i])
        if 'train' in d or d['point'][i]:
            receipt.append(_validate_atomic(d, i, x, l[i], f[i], left[i], s[i], thresholds))
            continue
        a, b = float(d['a'][i]), float(d['b'][i])
        probes = [d[col+suffix][i] for col in QCOLS for suffix in ('_lo', '')]
        ref, crps, row = reference(a, b, x, [*probes, *thresholds.values()])
        probdif = [abs(d['p0'][i]-ref.w[0]),
                   *(abs(v-r) for v,r in zip((f[i],s[i],t[i]),ref.probs(x)))]
        for k, tau in thresholds.items():
            ff, ss = _tails(np.array([a]), np.array([b]), tau)
            probdif.extend([abs(ff[0] - ref.cdf(tau)), abs(ss[0] - ref.sf(tau)),
                            abs(d[k][i] - ref.sf(tau))])
        quantiles, qdiff = {}, []
        for col, q in zip(QCOLS, QUANTILES):
            lo, hi = float(d[col+'_lo'][i]), float(d[col][i])
            rlo, rhi = ref.inverse(q)
            if rhi == 0:
                require(hi == lo == 0, 'incorrect zero quantile')
            else:
                require(0 <= lo < hi and hi-lo <= 1e-6 + 1e-8*hi,
                        'invalid quantile width')
                require(not ref.reaches(lo,q) and ref.reaches(hi,q)
                        and abs(ref.cdf(hi)-q) <= 1e-6,
                        'independent quantile bracket')
            ff, ss = _tails(np.full(2,a), np.full(2,b), np.array([lo,hi]))
            for j, z in enumerate([lo,hi]):
                probdif.extend([abs(ff[j]-ref.cdf(z)), abs(ss[j]-ref.sf(z))])
            qdiff.append(abs(hi-rhi))
            quantiles[col] = dict(lo=lo, hi=hi, ref_lo=rlo, ref_hi=rhi)
        require(max(probdif) <= 1e-8 and abs(l[i]-crps) <= 1e-6,
                'independent score or probability disagreement')
        row.update(offset=i, kind='positive', brackets=quantiles,
                   probability_max=float(max(probdif)), quantile_max_h=max(qdiff),
                   crps_max_h=float(abs(l[i]-crps)))
        receipt.append(row)
    maxima = {key: max((r[key] for r in receipt), default=0.) for key in
              ('probability_max','crps_max_h','quantile_max_h',
               'reference_bound_h','reference_bound_p')}
    return dict(checked=len(receipt), **maxima, details=receipt)


def _fixture(name):
    with (ROOT/'fixtures'/name).open(encoding='utf8') as fp:
        return list(csv.DictReader(fp))


def fixture_checks(details=None):
    """Re-evaluate all 56 cases, jump equality, point and empirical boundaries."""
    cases = _fixture('laws.csv')
    def col(k):
        return np.array([float(row[k]) for row in cases])
    a, b, y = col('a'), col('b_h'), col('y_h')
    tau = {'T0':65.394183085848}
    d = issue(a*b, np.ones_like(a), 2*b, tau)
    out = score(d, y, np.full(len(y), .25))
    for v, k in ((d['p0'],'p_zero'), (out['cdf'],'cdf'), (out['tail'],'tail_gt'),
                 (out['moment'],'partial_mean_ratio'),(out['crps'],'crps_h'),
                 *((d[q],q+'_h') for q in QCOLS)):
        require(np.max(abs(v-col(k))) <= (1e-8 if k.endswith('_h') else 1e-10),
                'law fixture ' + k)
    overall = audit(d,y,range(len(y)),tau)
    receipts = overall.pop('details')
    if details is not None:
        details.extend(dict(row, fixture=case['fixture']) for row,case in zip(receipts,cases))
    zero = sum(int(np.sum(d[k] == 0)) for k in QCOLS)
    require(len(cases)==56 and zero==72, 'fixture multiplicity')
    edges = json.loads((ROOT/'fixtures/edge_cases.json').read_text())
    # Decimal compare on the binary64 log(2) lies on the side of the exact
    # atom consistent with the symbolic identity exp(-log(2)) = 1/2.
    eq = edges['jump_equality']
    v = issue([eq['b']*math.log(2.)], [1.], [2*eq['b']], tau)
    require(eq['a_symbolic'] == 'log(2)' and at_atom(math.log(2), eq['q'])
            and v['q50'][0] == eq['Q'], 'jump equality')
    for row in edges['point_laws']:
        c = row['c']
        point = issue([1.], [c], 0., {'T0': c})
        result = score(point, [row['y']], [.25])
        require(result['crps'][0] == row['crps'] and result['cdf'][0] == row['cdf']
                and point['T0'][0] == 0. and [point[k][0] for k in QCOLS] == row['q'],
                'point fixture')
        audit(point, [row['y']], [0], {'T0': c})
    row = edges['empirical']
    c0 = empirical(row['train'],1,{'T0': row['y']})
    z = score(c0,[row['y']],[row['pit_u']])
    require(z['left'][0] == row['F_left'] and z['cdf'][0] == row['cdf']
            and z['pit'][0] == row['pit'] and z['crps'][0] == row['crps']
            and [c0[k][0] for k in QCOLS] == row['q'] and c0['T0'][0] == row['tail_gt_2'],
            'empirical fixture')
    audit(c0,[row['y']],[0],{'T0':row['y']})
    return dict(overall, zero_quantiles=zero, positive_quantiles=len(cases)*3-zero)


def full_audit(details=None):
    """Price full-size *manufactured* selection and integration.

    No random stream or real outcomes. Use the design files solely to enumerate
    array sizes and strata. SHA256 commits the chosen keys before generating
    the deterministic observation probes. This returns private diagnostics.
    """
    fixture_checks(details)
    jobs = []
    for filename in ('jobs.csv','climatology.csv'):
        with (ROOT/'design'/filename).open(encoding='utf8') as fp:
            jobs.extend(csv.DictReader(fp))
    nrows = nbatches = 0
    lookup = {}

    def fake(batch, idx):
        # Desynchronise extrema; include near-atom, large and tiny laws.
        v = np.asarray(idx) + 197*batch
        a = .002 * np.exp((v*17 % 251)/250 * math.log(125000))
        b = .1 * np.exp((v*83 % 269)/268 * math.log(50))
        r = .5 + (v*59 % 157)/157
        phi = 2*b/np.sqrt(r)
        point = (v % 37_001) == 0
        phi = np.where(point,0.,phi)
        h = a*b/r
        return _law(h,r,phi)

    def ledger():
        nonlocal nbatches,nrows
        for meta in jobs:
            key = 'DEV-MOCK/' + (meta.get('job') or meta['c0'])
            label = dict(meta, job=key)
            for phase in ('validation','test'):
                n = int(meta[phase+'_rows'])
                lookup[key,phase] = (nbatches,meta)
                d = fake(nbatches,np.arange(n)) if 'job' in meta else {'mu':np.ones(n)}
                nrows += n
                nbatches += 1
                yield label, phase, d

    empty = []
    keys = select(ledger(),empty)
    require(nrows==1_031_040 and nbatches==14_160 and not empty, 'artificial grid')
    digest = hashlib.sha256(json.dumps(keys,separators=(',',':')).encode()).hexdigest()
    thresholds = dict(T0=65.394183085848,Q80=48.,Q95=84.,A100=59.,A120=72.)
    selected, c0, batch, idx = [], [], [], []
    for job,phase,i in keys:
        j,meta = lookup[job,phase]
        if 'job' in meta:
            selected.append((job,phase,i))
            batch.append(j)
            idx.append(i)
        else:
            c0.append((job,phase,i))
    raw = fake(np.asarray(batch), np.asarray(idx))
    d = issue(raw['h'], raw['rate'], raw['phi'], thresholds)
    y = d['mu'] * np.take([0.,.5,1.,3.], np.arange(len(selected)) % 4)
    out = audit(d,y,range(len(selected)),thresholds)
    rows = out.pop('details')
    if details is not None:
        details.extend(dict(row,key=k) for row,k in zip(rows,selected))
    for job,phase,i in c0:
        j,meta = lookup[job,phase]
        x = (np.arange(288 if meta['split']=='F' else 252) + j) % 89
        res = audit(empirical(x,1,thresholds),[25.],[0],thresholds)
        if details is not None:
            details.append(dict(res['details'][0],key=(job,phase,i)))
    require(len(c0) == 28 and len(selected) > 0, 'artificial selection strata')
    return dict(ledger_rows=nrows, ledger_batches=nbatches, selected=len(keys),
                selected_c0=len(c0), selection_digest=digest, **out)


def validate_batch(d, thresholds, n, training=False):
    """Structural and algebraic checks after reopening, without labels.

    Metadata and expected empirical support length are checked separately by
    the owner of the job and date keys. Positive rows have already been
    qualified at issue, including endpoint and independent complement tests.
    """
    order = _thresholds(thresholds)
    base = {'mu','p0',*thresholds}
    is_c0 = 'train' in d
    if is_c0:
        require(not training, 'empirical calibration')
        base.add('train')
    else:
        base.update(('h','rate','phi','a','b','point','log_atom'))
    if not training:
        base.update(QCOLS)
        base.update(k + '_lo' for k in QCOLS)
    else:
        require(order == ['T0'], 'training tail scope')
    require(set(d) == base, 'law field mismatch')
    a = {k:np.asarray(v) for k,v in d.items()}
    for k,v in a.items():
        require(v.ndim == 1 and len(v) and (k == 'train' or len(v) == n)
                and v.dtype.kind in ('b' if k == 'point' else 'fiu')
                and np.isfinite(v).all(), 'law type or shape')
    if is_c0:
        check = empirical(a['train'], n, thresholds)
    else:
        check = _law(a['h'], a['rate'], a['phi'])
    for key,value in check.items():
        require(np.array_equal(a[key], value), 'law parameter mismatch ' + key)
    previous = np.ones(n)
    for k in order:
        _prob(a[k])
        require(np.all(a[k] <= previous + 2e-10), 'tail order')
        if not is_c0:
            m = a['point']
            require(np.array_equal(a[k][m], a['mu'][m] > thresholds[k]), 'point tail')
        previous = a[k]
    if training or is_c0:
        return
    m = a['point']
    previous = np.zeros(n)
    for q,col in zip(QUANTILES,QCOLS):
        lo, hi = a[col+'_lo'], a[col]
        require(np.all((lo >= 0) & (hi >= lo) & (hi >= previous)
                       & (hi-lo <= 1e-6 + 1e-8*hi)), 'stored quantile order')
        require(np.all((hi[m] == a['mu'][m]) & (hi[m] == lo[m])), 'point quantile')
        pos = ~m & (hi > 0)
        require(np.all(hi[pos] > lo[pos]), 'empty quantile bracket')
        atom = -a['a'] >= math.log(q)
        for i in np.flatnonzero(~m & (abs(a['a'] + math.log(q)) <= 1e-13)):
            atom[i] = at_atom(a['a'][i], q)
        require(np.array_equal(hi[~m] == 0, atom[~m]), 'atom quantile')
        previous = hi
