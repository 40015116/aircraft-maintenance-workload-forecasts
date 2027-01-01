"""Local, training-only alternating medoids. Arrays are in (month, element) order."""
import numpy as np


def _sums(a):
    # Prefix sums specify an actual left-to-right FP order, even on a tied cost.
    return np.add.accumulate(a, axis=-1)[..., -1]


def distance(x, y, spans):
    """Mean of the active L1 coordinates. Test values are never clipped."""
    d = np.zeros((len(x), len(y)), dtype=np.float64)
    active = np.flatnonzero(spans)
    for j in active:
        d += np.abs(x[:, None, j] - y[None, :, j]) / spans[j]
    return d / max(1, len(active))


def silhouette(d, labels, k):
    counts = np.bincount(labels, minlength=k)
    if k < 2 or min(counts) == 0:
        raise ValueError('silhouette needs at least two nonempty groups')
    totals = np.column_stack([_sums(d[:, labels == j]) for j in range(k)])
    own = np.arange(len(labels)), labels
    enough = counts[labels] > 1
    a = totals[own] / np.maximum(counts[labels] - 1, 1)
    totals[own] = np.inf
    b = np.min(totals / counts, axis=1)
    denom = np.maximum(a, b)
    s = np.divide(b-a, denom, out=np.zeros_like(a), where=enough & (denom > 0))
    return float(_sums(s) / len(s))


def _update(d, labels, k):
    new = []
    for j in range(k):
        ix = np.flatnonzero(labels == j)
        if not len(ix):
            return None
        sums = _sums(d[ix[:, None], ix])
        new.append(int(ix[sums.argmin()]))
    return tuple(sorted(new))


def _alternate(d, keys, cache):
    # The next medoids are deterministic for a given ordered set. Reaching a
    # set visited by an earlier start still counts as one update per iteration.
    for iteration in range(1, 101):
        if keys not in cache:
            cache[keys] = _update(d, d[:, keys].argmin(1), len(keys))
        nxt = cache[keys]
        if nxt is None:
            return None, iteration, 'empty membership'
        if nxt == keys:  # with fixed tie rule this implies identical labels
            return keys, iteration, ''
        keys = nxt
    return None, 100, 'iteration limit'


def partition(x, rng):
    """Return selected local indices and all candidates. rng(k,start) is scoped."""
    if x.ndim != 2 or x.shape[1] != 4 or not len(x) or not np.isfinite(x).all():
        raise ValueError('invalid cluster matrix')
    representatives = np.sort(np.unique(x, axis=0, return_index=True)[1])
    d = distance(x, x, np.ptp(x, axis=0))
    candidates, failures, eligible = [], [], []
    for k in range(2, 7):
        info = dict(k=k, candidate_cost=None, min_size=None, eligible=False,
                    silhouette=None, converged_starts=0, chosen=False, fallback=False,
                    indices=(), status='unavailable', reason='fewer distinct vectors than k')
        candidates.append(info)
        if k > len(representatives):
            continue
        cache, costs, starts = {}, {}, []
        for start in range(1, 21):
            indices = rng(k, start).choice(representatives, k, replace=False, shuffle=True)
            keys, it, reason = _alternate(d, tuple(sorted(map(int, indices))), cache)
            if keys is None:
                failures.append(dict(k=k, start=start, iterations=it, reason=reason))
                continue
            if keys not in costs:
                costs[keys] = float(_sums(np.min(d[:, keys], axis=1)))
            starts.append((costs[keys], keys, start))
        if not starts:
            raise ArithmeticError(f'clustering failure, k={k}, starts={failures!r}')
        cost, keys, _ = min(starts)
        labels = d[:, keys].argmin(1)
        size = int(np.bincount(labels, minlength=k).min())
        score = silhouette(d, labels, k)
        info.update(converged_starts=len(starts), candidate_cost=cost, indices=keys,
                    min_size=size, eligible=size >= 10, silhouette=score, status='valid',
                    reason='' if size >= 10 else 'minimum membership below 10')
        if size >= 10:
            eligible.append((score, size, -k, info))
    if eligible:
        selected = max(eligible)[-1]
        selected['chosen'] = True
    else:
        sums = _sums(d)
        idx = int(sums.argmin())
        selected = dict(k=1, candidate_cost=float(sums[idx]), min_size=len(x),
                        eligible=True, silhouette=None, converged_starts=0,
                        chosen=True, fallback=True, indices=(idx,), status='valid',
                        reason='no eligible k among 2 to 6')
        candidates.append(selected)
    return selected['indices'], candidates, failures


def assign(x, train, indices):
    """All coordinates used in comparison come only from training rows."""
    lo, hi = train.min(0), train.max(0)
    outside = (x < lo) | (x > hi)
    d = distance(x, train[list(indices)], hi-lo)
    return (d.argmin(1), d.min(1), np.any(outside, axis=1),
            np.any(outside & (hi == lo), axis=1))


def ari(a, b):
    """The integer contingency formula avoids cancellation at exact agreement."""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError('invalid ARI rows')
    _, i, r = np.unique(a, return_inverse=True, return_counts=True)
    _, j, c = np.unique(b, return_inverse=True, return_counts=True)
    pairs = lambda x: int(np.dot(x, x-1)) // 2
    A = pairs(np.bincount(i * len(c) + j))
    B, C, D = pairs(r), pairs(c), len(a) * (len(a)-1) // 2
    den = (B+C)*D - 2*B*C
    return (2*A*D - 2*B*C)/den if den else 1.


def recovery(scenario, truth, labels):
    if scenario == 'S4':
        return None, 'no discrete truth'
    if scenario not in ('S1', 'S2', 'S3') or truth is None or len(truth) != len(labels):
        raise ValueError('absent structured truth')
    if not np.isin(truth, ['C1', 'C2', 'C3', 'C4']).all():
        raise ValueError('invalid hidden state')
    if len(labels) < 2 or len(np.unique(truth)) < 2:
        return None, 'fewer than two rows or true states'
    return ari(truth, labels), ''
