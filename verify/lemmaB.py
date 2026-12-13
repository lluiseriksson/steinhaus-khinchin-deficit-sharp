"""Lemma B (quadratic majorant in sigma = r^2) box certificates.

Phi(sigma) = E|a + sqrt(sigma) xi|^p, a^2 = x1 in [1/2,1], b^2 = 1 - x1, m = p/2.
Claim: R(s) := (Phi(b^2+s) - Phi(b^2) - Phi'(b^2) s)/s^2 <= kappa * c  for all s >= -b^2.
Normalised by (m-1):  Phi''/(m-1) has the closed forms below, R = int_0^1 (1-t) Phi''(b^2+t s) dt.
"""
import sys, os
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E
from flint import arb

A, ball = E.A, E.ball


def F21(a, b, c, z):
    return z.hypgeom_2f1(a, b, c)


def mono_hull(fun, zlo, zhi):
    """Hull of an increasing function on [zlo, zhi] (arb endpoints)."""
    return fun(zlo).union(fun(zhi))


KMAX = 600


def pos_series(M, v, kind):
    """Rigorous enclosure of the positive-coefficient series at a thin point v in [0,1]:
      kind 'g': sum_{k>=2} gamma_k(m) v^k,
          gamma_k = m^2 (m-1) prod_{j=2}^{k-1} (j-m)^2 (k-m)(k+1-m) / (k!)^2,
          gamma_{k+1}/gamma_k = (k-m)(k+2-m)/(k+1)^2 <= (k-1)/(k+1);
      kind 'f': sum_{k>=0} t_k z^k = 2F1(2-m,2-m;3;z),  t_k = ((2-m)_k)^2/((3)_k k!),
          t_{k+1}/t_k = (k+2-m)^2/((k+3)(k+1)) <= (k+1)/(k+3).
    Tails: geometric (guarded) when v <= 9/10, telescoping otherwise."""
    v = Fr(v)
    assert 0 <= v <= 1
    V = A(v)
    if kind == 'g':
        t = M * M * (M - 1) * (2 - M) * (3 - M) / 4         # gamma_2
        k = 2
    else:
        t = arb(1)
        k = 0
    tot = arb(0)
    pw = V ** k
    while True:
        tot += t * pw
        if k >= KMAX or (v <= Fr(9, 10) and k >= 60):
            break
        if kind == 'g':
            t = t * (k - M) * (k + 2 - M) / ((k + 1) ** 2)
        else:
            t = t * (k + 2 - M) ** 2 / ((k + 3) * (k + 1))
        pw = pw * V
        k += 1
    # tail sum_{j>k} t_j v^j with t_j <= t_k * telescoping factor
    tk = E.frac_upper(abs(t).upper())
    if v <= Fr(9, 10):
        # ratio <= v for both kinds (ratios <= 1)
        tail = tk * v ** (k + 1) * E.geometric_tail(v, 0)
    elif kind == 'g':
        tail = tk * (k - 1)
    else:
        tail = tk * (k + 1)
    return tot + E.err_arb(tail)


def bracket_hull(M, vlo, vhi):
    """bracket(v) = m - m^2(2-m) v + sum_{k>=2} gamma_k v^k on [vlo, vhi] (Fractions)."""
    lo = M - M * M * (2 - M) * A(vhi) + pos_series(M, vlo, 'g')
    hi = M - M * M * (2 - M) * A(vlo) + pos_series(M, vhi, 'g')
    return lo.union(hi)


def phipp_n(slo, shi, a2lo, a2hi, M):
    """Enclosure of Phi''(sigma)/(m-1) for sigma in [slo,shi], a^2 in [a2lo,a2hi], m in M."""
    parts = []
    a2 = ball(a2lo, a2hi)
    if slo < a2hi:                    # sigma <= a^2 branch: z = sigma/a^2 in [zlo, zhi] cap 1
        s_hi = min(shi, a2hi)
        zlo = Fr(slo) / Fr(a2hi) if slo > 0 else Fr(0)
        zhi = min(Fr(s_hi) / Fr(a2lo), Fr(1))
        F = pos_series(M, zlo, 'f').union(pos_series(M, zhi, 'f'))
        parts.append(a2 ** (M - 2) * M * M * (M - 1) / 2 * F)
    if shi > a2lo:                    # sigma >= a^2 branch: v = a^2/sigma in [vlo, vhi] cap 1
        s_lo = max(slo, a2lo)
        vlo = Fr(a2lo) / Fr(shi)
        vhi = min(Fr(a2hi) / Fr(s_lo), Fr(1))
        S = ball(s_lo, shi)
        parts.append(S ** (M - 2) * bracket_hull(M, vlo, vhi))
    out = parts[0]
    for q in parts[1:]:
        out = out.union(q)
    return out


def R_upper(s_lo, s_hi, x1lo, x1hi, M, ntau=16):
    """Upper bound (arb) of R(s)/(m-1) over s in [s_lo,s_hi], x1 in box, m in M."""
    b2lo, b2hi = 1 - x1hi, 1 - x1lo
    tot = arb(0)
    for i in range(ntau):
        t0, t1 = Fr(i, ntau), Fr(i + 1, ntau)
        w = (t1 - t0) - (t1 * t1 - t0 * t0) / 2
        # sigma = b^2 + t s over the cell
        cands = [b + t * s for b in (b2lo, b2hi) for t in (t0, t1) for s in (s_lo, s_hi)]
        slo = max(Fr(0), min(cands))
        shi = max(cands)
        v = phipp_n(slo, shi, x1lo, x1hi, M)
        tot += A(w) * v.upper()
    return tot


def int_abs_phipp(s_from, s_to, x1lo, x1hi, M, cuts):
    """Upper bound of int_{s_from}^{s_to} |Phi''|/(m-1) dsigma using the given cut points."""
    tot = arb(0)
    pts = [s_from] + [c for c in cuts if s_from < c < s_to] + [s_to]
    for i in range(len(pts) - 1):
        v = phipp_n(pts[i], pts[i + 1], x1lo, x1hi, M)
        tot += A(pts[i + 1] - pts[i]) * abs(v).upper()
    return tot


def sup_tail_phipp(sig0, x1lo, x1hi, M):
    """sup_{sigma >= sig0} |Phi''|/(m-1) <= sig0^{m-2} * sup_v |bracket(v)|, v <= a^2/sig0."""
    vhi = min(Fr(x1hi) / Fr(sig0), Fr(1))
    br = bracket_hull(M, Fr(0), vhi)
    # sigma^{m-2} decreasing in sigma for m < 2
    return A(sig0) ** (M - 2) * abs(br).upper()
