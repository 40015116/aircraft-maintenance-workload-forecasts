"""Independent finite Poisson/gamma inversion and integrated CRPS.

This module has no dependencies on the closed noncentral/Bessel calculations.
Use the analytic survival bound even when the numerical upper integrand is
zero. All units in this file are labour hours, except probabilities and counts.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
import math
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.special import gammainc, gammaincc

MAX_K = 100000


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def at_atom(a, q):
    """Compare with the actual float parameters and the decimal target q."""
    d = -float(a) - math.log(q)
    if abs(d) > 1e-13:
        return d > 0
    with localcontext() as ctx:
        ctx.prec = 70
        return -Decimal(float(a)) >= Decimal(str(q)).ln()


def precise(a, b, x, q=None):
    """Decimal gamma-series comparison for ambiguous endpoints.

    The integer gamma survival at j is the Poisson(x/b) prefix through j-1.
    Add terms with the independent Poisson(a) weights. Bound the omitted mass
    by a geometric series once j exceeds the mode. Never infer exact equality
    from a rounded CDF. If q is omitted, return the two tails as floats.
    """
    if x < 0:
        return False if q is not None else (0.0, 1.0)
    if x == 0 and q is not None:
        return at_atom(a, q)
    for digits in (64, 110):
        with localcontext() as ctx:
            ctx.prec = digits
            aa = Decimal(float(a))
            v = Decimal(float(x)) / Decimal(float(b))
            w = (-aa).exp()
            atom = w
            e = (-v).exp()
            prefix = s = Decimal(0)
            f = w
            budget = Decimal(10) ** (10 - digits)
            for j in range(1, MAX_K + 1):
                prefix += e
                w *= aa / j
                e *= v / j
                s += prefix * w
                f += (1 - prefix) * w
                if j > aa and w * aa / (j + 1 - aa) < budget:
                    break
            else:
                raise ArithmeticError('reference work limit')
            require(abs(f + s - 1) <= 2 * budget and atom > 0, 'decimal mass')
            if q is None:
                return float(f), float(s)
            diff = f - Decimal(str(q))
            if abs(diff) > 3 * budget:
                return diff > 0
    raise ArithmeticError('undecidable probability endpoint')


class Series:
    """Finite Poisson mixture with separate mass and first-moment budgets."""

    def __init__(self, a, b, y, tight=False):
        self.a, self.b, self.y = a, b, y = tuple(map(float, (a, b, y)))
        mu = self.mu = a * b
        require(a > 0 and b > 0 and y >= 0 and mu > 0 and
                math.isfinite(a + b + y + mu), 'invalid reference law')
        self.tight = tight
        budget = 2e-19 if tight else 1e-16
        k = max(20, int(a + (13 if tight else 10) * math.sqrt(a) + 12))
        while k <= MAX_K:
            rho = float(gammainc(k+1, a))
            frac = float(gammainc(k, a))
            if max(rho, frac, 2*(y*rho + mu*frac)) < budget:
                break
            k += max(1, int(math.sqrt(a)))
        else:
            raise ArithmeticError('reference work limit')
        self.k, self.rho, self.omit_frac, self.omit_h = k, rho, frac, mu * frac
        # Stable recurrence about mode, retaining the mass 1 - rho.
        m = int(a)
        w = np.empty(k + 1, dtype=np.longdouble)
        w[m] = 1
        for j in range(m, 0, -1):
            w[j-1] = w[j] * j / a
        for j in range(m, k):
            w[j+1] = w[j] * a / (j+1)
        self.w = w = np.asarray(w * ((1-rho) / w.sum()), dtype=float)
        self.j = np.arange(1, k+1, dtype=float)
        self.wt = self.j / a * w[1:]
        self.mass_error = max(abs(math.fsum(w) + rho - 1),
                              abs(math.fsum(self.wt) + frac - 1),
                              abs(w[0] - math.exp(-a)))
        require(self.mass_error < 5e-13, 'reference mass or moment')
        self.upper = max(y, 2*b*(a + max(5.0, math.log(mu) +
                                  math.log(4 / (1e-15 if tight else 1e-12)))))
        self.trunc = 2*(y*rho + mu*frac)
        self.upper_error = math.exp(math.log(mu) + math.log(4.) + a - self.upper/(2*b))

    def cdf(self, x):
        return self.w[0] + self.w[1:] @ gammainc(self.j, x / self.b)

    def sf(self, x):
        return self.w[1:] @ gammaincc(self.j, x / self.b)

    def moment(self, x):
        return self.wt @ gammainc(self.j+1, x / self.b)

    def probs(self, x):
        return tuple(float(v) for v in (self.cdf(x), self.sf(x), self.moment(x)))

    def reaches(self, x, q):
        # Strict separation using finite-series lower and upper enclosures,
        # plus a margin for float summation and the gamma evaluations.
        f = self.cdf(x)
        margin = 3e-14 + 2*self.mass_error
        if f > q + margin:
            return True
        if f + self.rho < q - margin:
            return False
        return precise(self.a, self.b, x, q)

    def inverse(self, q):
        if self.reaches(0, q):
            return 0., 0.
        lo = 0.
        hi = self.b * (self.a + 6*math.sqrt(self.a) + 1)
        for _ in range(65):
            if self.reaches(hi, q):
                break
            hi *= 2
        else:
            raise ArithmeticError('reference upper bound')
        for _ in range(160):
            mid = (lo+hi)/2
            require(lo < mid < hi, 'reference quantile stagnation')
            if self.reaches(mid, q):
                hi = mid
            else:
                lo = mid
            if hi-lo <= 1e-10 and abs(self.cdf(hi)-q) <= 1e-10:
                return lo, hi
        raise ArithmeticError('reference quantile work limit')

    def integrate(self):
        sd = math.sqrt(2*self.a) * self.b
        locations = [-10,-5,-2,0,2,5,10] if self.tight else [-8,-3,0,3,8]
        breaks = [self.mu + sd*t for t in locations]
        # For very small intensity add breakpoints at the jump-law scale.
        breaks += [self.b*t for t in ([.5,3,9,24] if self.tight else [1,7,20])]

        def piece(f, l, h):
            if l == h:
                return 0., 0.
            pts = sorted({t for t in breaks if l < t < h})
            with warnings.catch_warnings():
                warnings.simplefilter('error', IntegrationWarning)
                return quad(lambda z: f(z)**2, l, h, points=pts, limit=300,
                            epsabs=1e-12 if self.tight else 1e-10,
                            epsrel=5e-14 if self.tight else 5e-13)

        left, e1 = piece(self.cdf, 0., self.y)
        right, e2 = piece(self.sf, self.y, self.upper)
        return left + right, dict(K=self.k, omitted_mass=self.rho,
            omitted_moment_h=self.omit_h, omitted_fraction=self.omit_frac,
            mass_error=float(self.mass_error), upper_h=self.upper,
            upper_bound_h=self.upper_error, truncation_h=self.trunc,
            quad_left_h=e1, quad_right_h=e2)


def reference(a, b, y, points=()):
    """Two independent truncations and partitions, including all probe points."""
    first = Series(a, b, y)
    again = Series(a, b, y, tight=True)
    s1, d1 = first.integrate()
    s2, d2 = again.integrate()
    delta = abs(s1-s2)
    uncertainty = delta + sum(d[k] for d in (d1, d2) for k in
                    ('truncation_h','upper_bound_h','quad_left_h','quad_right_h'))
    require(s1 >= 0 and s2 >= 0 and uncertainty <= 1e-8, 'CRPS reference precision')
    pdev = 0.
    for x in (0., y, *points):
        v, v2 = first.probs(x), again.probs(x)
        pdev = max(pdev, abs(v[0]+v[1]-1), abs(v2[0]+v2[1]-1),
                   *(abs(p-r) for p,r in zip(v,v2)))
    pbound = pdev + sum(d['mass_error'] + d['omitted_fraction'] for d in (d1,d2))
    # Nonzero floor for the comparison margin even on binary-identical repeats.
    pbound += 3e-14
    require(pbound <= 1e-10, 'probability reference precision')
    return again, s2, dict(first=d1, repeat=d2, difference_h=delta,
                           reference_bound_h=uncertainty, reference_bound_p=pbound)
