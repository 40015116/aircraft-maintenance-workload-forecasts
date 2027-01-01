"""Scoped two-window rate fitting and post-seal cluster diagnostics (RIE27-P1-v1)."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from . import cluster
from .core import preflight, domain_check

_DESIGN = Path(__file__).resolve().parents[1] / 'protocol' / 'design'
_EXP = json.loads((_DESIGN / 'experiment.json').read_text())
_VIEWS = json.loads((_DESIGN / 'views.json').read_text())
_R = tuple(_VIEWS['bounds']['R'])
with (_DESIGN / 'families.csv').open() as _f:
    _FAMILIES = {int(r['prefix'], 16): (r['scenario'], r['id'], r['route'])
                 for r in csv.DictReader(_f) if r['domain'] in ('DEV', 'STUDY')}


def _freeze(a):
    a = np.array(a, copy=True, order='C')
    a.setflags(write=False)
    return a


def _digest(*arrays):
    d = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a, dtype='<f8', order='C')
        d.update(repr(a.shape).encode('ascii'))
        d.update(a.tobytes())
    return d.hexdigest()


def _vector(a, n, lo=None, hi=None, integer=False):
    a = np.asarray(a)
    if (a.shape != (n,) or a.dtype.kind not in ('iu' if integer else 'iuf')
            or not np.isfinite(a).all() or (lo is not None and a.min() < lo)
            or (hi is not None and a.max() > hi)):
        raise ValueError('invalid numeric input, shape or domain')
    return _freeze(a.astype(np.int64 if integer else np.float64, copy=False))


def _admit(view, policy):
    """Accept only policy-specific fields with canonical complete monthly keys."""
    allow = set(_VIEWS['views'][policy]['payload']) | {'month', 'element'}
    if policy == 'I1':
        allow.add('S')
    if set(view) != allow or len(view) != len(allow):
        raise ValueError('policy projection fields')
    bounds = _VIEWS['bounds']
    cols = {}
    for name in sorted(allow):
        if name == 'R':
            a = np.asarray(view[name])
            if a.shape != (432,) or not np.isin(a, _R).all():
                raise ValueError('posture')
            cols[name] = _freeze(a)
        else:
            lo, hi = bounds.get(name, (8 if name == 'S' else 0, None))
            a = _vector(view[name], 432, lo, hi, name in ('month', 'element', 'S'))
            if name in ('P', 'duration', 'avg_age') and a.min() <= 0:
                raise ValueError('nonpositive input')
            cols[name] = a
    if (not np.array_equal(cols['month'], np.repeat(np.arange(1, 73), 6))
            or not np.array_equal(cols['element'], np.tile(np.arange(1, 7), 72))):
        raise ValueError('uncanonical keys')
    if policy == 'I2' and not np.all(cols['E_lag'][:6] == .5):
        raise ValueError('invalid initial lag')
    return cols


def _scope(prefix, policy, split, stability=False):
    if prefix not in _FAMILIES:
        raise ValueError('unregistered family')
    domain = {1: 'DEV', 3: 'STUDY'}[(prefix >> 72) & 255]
    domain_check(domain)
    preflight(domain)
    scenario, ident_id, route = _FAMILIES[prefix]
    if ((policy, split) not in [('I2', 'F'), ('I1', 'F'), ('I2', 'A')]
            or (policy == 'I1' and scenario not in ('S1', 'S2'))
            or (split == 'A' and route not in ('H', 'V'))
            or (stability and (route not in ('H', 'K') or (policy, split) != ('I2', 'F')))):
        raise ValueError('unsupported fit scope')
    return scenario, ident_id, route


def _address(prefix, policy, split, window):
    _, _, route = _scope(prefix, policy, split)
    role = [int(policy[-1]), {'F': 1, 'A': 2}[split],
            {'provisional': 1, 'final': 2}[window]]
    def medoid(block, k, start):
        if not (2 <= k <= 6 and 1 <= start <= 20 and 0 <= block <= 12):
            raise ValueError('unregistered medoid start')
        if block and (role != [2, 1, 2] or route not in ('H', 'K')):
            raise ValueError('unregistered deletion')
        seed = prefix | int.from_bytes(bytes([7, *role, block, k, start]), 'big')
        return np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(seed)))

    def tree():
        if (policy, split) != ('I2', 'F'):
            raise ValueError('no tree key')
        seed = prefix | int.from_bytes(bytes([8, *role, 0, 0, 0]), 'big')
        return np.random.RandomState(np.random.MT19937(np.random.SeedSequence(seed)))
    return medoid, tree


def _matrix(inputs, names, n, categories):
    """Unweighted population standardisation on [0,n), full declared dummies."""
    if set(inputs) != set(names) or len(names) != len(inputs):
        raise ValueError('rate design mismatch')
    values, columns, flags = [], [], {}
    for name in names:
        v = inputs[name]
        if name in categories:
            if not np.isin(v, categories[name]).all():
                raise ValueError('unknown category')
            for cat in categories[name]:
                key = f'{name}={cat}'
                z = (v == cat)
                if not z[:n].any():
                    flags[key] = dict(unseen=True, later_use=int(z[n:].sum()))
                values.append(z.astype(float))
                columns.append(key)
            continue
        if v[:n].min() == v[:n].max():
            flags[name] = dict(constant=True, departures=int((v[n:] != v[0]).sum()))
            continue
        sd, mean = v[:n].std(ddof=0), v[:n].mean()
        if not sd > 0:
            raise ArithmeticError('nonpositive scale')
        values.append((v - mean) / sd)
        columns.append(name)
    x = np.column_stack(values) if values else np.empty((len(next(iter(inputs.values()))), 0))
    if x.shape[1] != len(columns) or not np.isfinite(x).all():
        raise ArithmeticError('input matrix')
    return _freeze(x), dict(fields=list(names), columns=columns, flags=flags)


def _linear(x, b):
    # Rowwise reductions keep projection on a prefix independent of batch size.
    return np.sum(x * b[None, :], axis=1)


def _check_gradient(g):
    err = float(np.max(np.abs(g)))
    if not np.isfinite(err) or err > 1e-7:
        raise ArithmeticError('stationarity')
    return err


def _hours(P, days, element, actual):
    n = len(actual)
    names = ['log_P', 'nominal_days', 'element']
    x, info = _matrix(dict(zip(names, [np.log(P), days, element])), names, n,
                      dict(element=range(1, 7)))
    y = np.log(actual)
    xc = x[:n] - x[:n].mean(0)
    b = np.linalg.solve(xc.T @ xc + .01*n*np.eye(x.shape[1]), xc.T @ (y-y.mean()))
    intercept = y.mean() - x[:n].mean(0) @ b
    pred = intercept + _linear(x, b)
    residual = pred[:n] - y
    g = np.r_[residual.mean(), x[:n].T @ residual/n + .01*b]
    info.update(gradient=_check_gradient(g), training_digest=_digest(x[:n], y))
    low, high = np.log([16., 520.])
    clip = (pred < low) | (pred > high)
    h = np.exp(np.clip(pred, low, high))
    h[pred <= low], h[pred >= high] = 16., 520.
    return _freeze(h), _freeze(clip), info


def _tweedie(x, y, h):
    """Damped Newton on the weighted average half-deviance (7)."""
    n = len(y)
    a = np.column_stack([np.ones(n), x[:n]])
    penalty = np.r_[0., np.full(x.shape[1], .01)]
    w, W = h/h.sum(), y/h
    coeff = np.r_[np.log(y.sum()/h.sum()), np.zeros(x.shape[1])]

    def loss(b):
        root = np.exp(.5*(a @ b))
        if not np.all(root > 0):
            raise FloatingPointError('trial step scale')
        return w @ (2*(root-np.sqrt(W))**2/root) + .5*(penalty*b) @ b

    with np.errstate(over='raise', invalid='raise', divide='raise', under='raise'):
        for iteration in range(3001):
            s = np.exp(.5*(a @ coeff))
            grad = a.T @ (w*(s-W/s)) + penalty*coeff
            if np.abs(grad).max() <= 1.e-7:
                break
            if iteration == 3000:
                raise ArithmeticError('Newton iteration limit')
            hess = a.T @ (a * (.5*w*(s+W/s))[:, None]) + np.diag(penalty)
            step = np.linalg.solve(hess, -grad)
            slope, value = grad @ step, loss(coeff)
            if not slope < 0 or not np.isfinite(value):
                raise ArithmeticError('non-descent')
            for halves in range(61):
                factor = 2.**(-halves)
                tentative = coeff + factor*step
                try:
                    new_loss = loss(tentative)
                except FloatingPointError:
                    continue
                if np.isfinite(new_loss) and new_loss <= value + 1e-4*factor*slope:
                    coeff = tentative
                    break
            else:
                raise ArithmeticError('Armijo line search')
        result = np.exp(coeff[0] + _linear(x, coeff[1:]))
        s = np.sqrt(result[:n])
        check = (a.T @ (h*s-y/s))/h.sum() + penalty*coeff
        return result, dict(iterations=iteration, gradient=_check_gradient(check))


def _rate(x, y, h, model, tree_rng):
    """Consume only a verified model matrix, fitting labels and fitting scales."""
    if not np.any(y):
        return _freeze(np.zeros(len(x))), {'zero_training': True}
    if model == 'M0':
        rate = np.full(len(x), y.sum()/h.sum())
        log = dict(gradient=_check_gradient((h*np.sqrt(rate[0])-y/np.sqrt(rate[0])).sum()/h.sum()))
    elif model in ('M5', 'M6'):
        params = _EXP['design']['booster']
        tree = HistGradientBoostingRegressor(**params, random_state=tree_rng())
        tree.fit(x[:len(y)], y/h, sample_weight=h/h.mean())
        rate = tree.predict(x)
        if tree.n_iter_ != params['max_iter']:
            raise ArithmeticError('unexpected tree iterations')
        log = dict(booster=params)
    else:
        rate, log = _tweedie(x, y, h)
    if not np.isfinite(rate).all() or np.any(rate <= 0):
        raise ArithmeticError('invalid positive rate')
    return _freeze(rate), log


def _design(v, n, policy, model, K, k):
    if model == 'M0':
        return np.empty((len(K), 0)), dict(fields=[], columns=[], flags={})
    if model.endswith('S') and policy != 'I1':
        raise ValueError('sorties outside I1')
    names, cols = [], {}
    groups = _EXP['models'][model]
    for group in groups:
        if group in ('Z', 'X'):
            for name in _VIEWS['derived'][f'{group}_{policy}']:
                cols[name] = v[name]
                names.append(name)
        elif group == 'K':
            if k > 1:
                cols['K'] = K
                names.append('K')
        elif group in ('S', 'R'):
            cols[group] = v[group]
            names.append(group)
        else:
            raise ValueError('unknown group')
    return _matrix(cols, names, n, dict(element=range(1, 7), R=_R, K=range(1, k+1)))


def _key(i):
    return f'{i // 6 + 1:02d}-E{i % 6 + 1:02d}'


def _clusters(v, n, ident, window, medoid_rng, stability, diag):
    names = _VIEWS['derived']['X_' + ident['policy']]
    X = np.column_stack([v[name] for name in names])
    if len(names) != 4 or 'R' in names:
        raise ValueError('cluster projection')

    def run(block, kept, project):
        fit_key = dict(**ident, fit=window, omitted_block=block)
        train = X[kept]
        indices, candidates, failures = cluster.partition(
            train, lambda k, start: medoid_rng(block, k, start))
        for c in candidates:
            c['medoid_keys'] = '|'.join(_key(kept[i]) for i in c.pop('indices'))
            diag['cluster_fit'].append(dict(**fit_key, **c))
        for f in failures:
            diag['failed_starts'].append(dict(**fit_key, **f))
        labels, nearest, outside, constant = cluster.assign(X[:project], train, indices)
        labels = labels + 1
        # R profiles are a separate descriptive readout after assignment.
        for label, i in enumerate(indices, 1):
            j = int(kept[i])
            profile = v['R'][kept[labels[kept] == label]]
            diag['medoids'].append(dict(**fit_key, local_label=label, month=j//6+1,
                element=j%6+1, P=X[j, 0], E_available=X[j, 1], D=X[j, 2], duration=X[j, 3],
                **{f'R_profile_count_{r}': int((profile == r).sum()) for r in _R}))
        return dict(labels=labels, nearest=nearest, outside=outside, constant=constant,
                    k=len(indices), keys=[_key(kept[i]) for i in indices])

    full = run(0, np.arange(n), len(X))
    if stability:
        for block in range(1, 13):
            first = 4*block-3
            kept = np.flatnonzero((v['month'][:n] < first) | (v['month'][:n] > first+3))
            if n != 288 or len(kept) != 264:
                raise ValueError('deletion keys')
            reduced = run(block, kept, n)
            diag['stability'].append(dict(scenario=ident['scenario'], id=ident['id'],
                omitted_block=block, first_month=first, last_month=first+3,
                n_retained=len(kept), n_assigned=n, k_original=full['k'], k_deleted=reduced['k'],
                ari=cluster.ari(full['labels'][:n], reduced['labels']), status='valid', reason=''))
    return full


def _window(v, hours, train_y, owners, prefix, ident, window, stability, diag):
    """One fit scope. Inner responses cannot enter the provisional invocation."""
    policy, split = ident['policy'], ident['split']
    n = 6*_EXP['splits'][split][window][1]
    nr = len(v['month'])
    if (any(len(y) != n for y in train_y.values())
            or (policy == 'I2' and len(hours) != n)
            or nr < n or (window == 'provisional' and nr > n+72)):
        raise ValueError('fit scope')
    medoid_rng, tree_rng = _address(prefix, policy, split, window)
    if policy == 'I2':
        h, clipped, info = _hours(v['P'], v['nominal_days'], v['element'], hours)
        diag['fit_log'].append(dict(**ident, fit=window, n=n, model='hours', **info))
    else:
        h, clipped = v['H'], np.zeros(nr, dtype=bool)
    parts = _clusters(v, n, ident, window, medoid_rng, stability, diag)
    if window == 'final':
        diag['partition'], diag['clip'] = parts, clipped
    rates, designs = {}, {}
    for job in owners:
        model, key = job['model'], job['job']
        y = train_y[job['setting']]
        if model not in designs:
            designs[model] = _design(v, n, policy, model, parts['labels'], parts['k'])
        x, info = designs[model]
        rates[key], log = _rate(x, y, h[:n], model, tree_rng)
        diag['fit_log'].append(dict(**ident, fit=window, n=n, model=model, job=key,
            training_digest=_digest(x[:n], y, h[:n]), **info, **log))
    return h, rates


def _spread(h, rate, y):
    if len(h) != 72 or len(rate) != 72 or len(y) != 72:
        raise ValueError('inner scope')
    mu = h*rate
    if (rate == 0).all() and not y.any():
        d = np.zeros(72)
    elif not np.all(rate > 0):
        raise ArithmeticError('undefined Pearson residual')
    else:
        with np.errstate(over='raise', under='raise', invalid='raise', divide='raise'):
            d = (y-mu)**2/(h*rate**1.5)
    if not np.isfinite(d).all():
        raise ArithmeticError('invalid dispersion')
    cutoff = float(np.median(mu))
    low = mu <= cutoff
    ok = 15 <= int(low.sum()) <= 57
    return dict(phi=float(d.mean()), cutoff=cutoff, n_low=int(low.sum()), n_high=int((~low).sum()),
                low=float(d[low].mean()) if ok else None, high=float(d[~low].mean()) if ok else None)


def fit(view, hours, labels, jobs, prefix, stability):
    """Fit a single family, split and information policy. No evaluation labels."""
    if not jobs:
        raise ValueError('empty job scope')
    policy, split = jobs[0]['policy'], jobs[0]['split']
    scenario, ident_id, route = _scope(prefix, policy, split, stability)
    ident = dict(scenario=scenario, id=ident_id, split=split, policy=policy)
    owners = sorted((j for j in jobs if j['dispersion'] == 'one'), key=lambda j: j['job'])
    by_id = {j['job']: j for j in owners}
    if len({j['job'] for j in jobs}) != len(jobs) or set(labels) != {j['setting'] for j in owners}:
        raise ValueError('duplicate jobs or training scope')
    for j in jobs:
        owner = by_id.get(j['mean_pair'])
        name = '/'.join((scenario+'-'+ident_id,j['setting'],split,policy,j['dispersion'],j['model']))
        if (any(j[k] != val for k, val in ident.items()) or owner is None
                or j['job'] != name or j['route'] != route
                or j['dispersion'] not in ('one', 'two')
                or j['model'] != owner['model'] or j['setting'] != owner['setting']
                or (j['dispersion'] == 'one' and j['mean_pair'] != j['job'])
                or (j['dispersion'] == 'two' and ((j['setting'], policy, split) != ('B', 'I2', 'F')
                                                 or j['model'] not in ('M1', 'M2', 'M3')))):
            raise ValueError('unmatched job or mean owner')
    v = _admit(view, policy)
    pre, final = (6*_EXP['splits'][split][w][1] for w in ('provisional', 'final'))
    if policy == 'I2':
        hours = _vector(hours, final, 16, 520)
    elif hours is not None:
        raise ValueError('unexpected hours label')
    if any(np.shape(a) != (final,) for a in labels.values()):
        raise ValueError('burden label scope')
    diag = dict(identity=ident, fit_log=[], inner={}, partition={}, cluster_fit=[], medoids=[],
                failed_starts=[], stability=[], cluster_phase=[], cluster_state=[])
    pre_h, raw = _window({k: _freeze(a[:final]) for k, a in v.items()},
                         None if hours is None else _freeze(hours[:pre]),
                         {k: _vector(a[:pre], pre, 0) for k, a in labels.items()},
                         owners, prefix, ident, 'provisional', False, diag)
    for key, a in raw.items():
        h, r = _freeze(pre_h[pre:]), _freeze(a[pre:])
        diag['inner'][key] = dict(h=h, rate=r, digest=_digest(h, r))
    # Only after every provisional mean has been frozen may dispersion use Y.
    for key, inner in diag['inner'].items():
        y = _vector(labels[by_id[key]['setting']][pre:], 72, 0)
        if _digest(inner['h'], inner['rate']) != inner['digest']:
            raise ArithmeticError('changed provisional prediction')
        inner.update(_spread(inner['h'], inner['rate'], y))
    h, rates = _window(v, hours, {k: _vector(a, final, 0) for k, a in labels.items()},
                       owners, prefix, ident, 'final', stability, diag)
    predictions = {}
    for j in jobs:
        key, owner = j['job'], j['mean_pair']
        inner, rate = diag['inner'][owner], rates[owner]
        if j['dispersion'] == 'one':
            phi = np.full(len(h), inner['phi'])
        elif inner['low'] is None:
            predictions[key] = dict(reason='fewer than 15 in either inner group')
            continue
        else:
            phi = np.where(h*rate <= inner['cutoff'], inner['low'], inner['high'])
        predictions[key] = dict(h=h, rate=rate, phi=_freeze(phi), reason='')
    return predictions, diag


def recover(diagnostics, truth):
    """Evaluator only. Each state fraction is count/state_total, purity is count/assigned_total."""
    d = diagnostics
    ident = d['identity']
    p = d['partition']
    labels = np.asarray(p['labels'])
    if labels.shape != (432,) or not np.isin(labels, range(1, p['k']+1)).all():
        raise ValueError('partition keys')
    scenario = ident['scenario']
    if scenario == 'S4':
        truth = None     # Discard even sentinel labels before making any cross-tab.
    elif np.shape(truth) != (432,) or not np.isin(truth, ['C1', 'C2', 'C3', 'C4']).all():
        raise ValueError('missing structured truth')
    else:
        truth = np.asarray(truth)
    rows, counts = [], []
    n = 6*_EXP['splits'][ident['split']]['final'][1]
    for phase, a, b in [('train', 0, n), ('validation', n, 360), ('test', 360, 432),
                        ('early', 360, 396), ('late', 396, 432)]:
        nearest = np.asarray(p['nearest'])[a:b]
        local = labels[a:b]
        states = None if truth is None else truth[a:b]
        score, why = cluster.recovery(scenario, states, local)
        blocks = d['stability'] if phase == 'train' else []
        ari = [e['ari'] for e in blocks]
        if ari and len(ari) != 12:
            raise ValueError('incomplete perturbation set')
        rows.append(dict(**ident, phase=phase, k=p['k'], n_rows=len(local),
            nearest_mean=float(nearest.mean()), nearest_p90=float(np.quantile(nearest, .9)),
            outside_rate=float(np.mean(p['outside'][a:b])),
            constant_departures=int(np.sum(p['constant'][a:b])),
            recovery_ari=score, recovery_reason=why,
            stability_ari_mean=float(np.mean(ari)) if ari else None,
            stability_ari_min=min(ari) if ari else None, stability_ari_max=max(ari) if ari else None,
            k_reselected_count=sum(e['k_deleted'] == p['k'] for e in blocks) if ari else None))
        if states is None:
            continue
        for label, key in enumerate(p['keys'], 1):
            assigned = local == label
            den = int(assigned.sum())
            for state in ['C1', 'C2', 'C3', 'C4']:
                total = int((states == state).sum())
                count = int((assigned & (states == state)).sum())
                counts.append(dict(**ident, phase=phase, local_label=label, medoid_key=key,
                    state=state, count=count, assigned_total=den, state_total=total,
                    state_fraction_in_label=count/total if total else None,
                    label_purity=count/den if den else None))
    d['cluster_phase'], d['cluster_state'] = rows, counts
    return d
