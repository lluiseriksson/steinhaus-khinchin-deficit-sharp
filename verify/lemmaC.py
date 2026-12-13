"""Lemma C (two-term inequality) via physical closed forms, normalised by (m-1).

  Ft(x1,m) := D2(x1,m) - ct * (x1^2 + kappa (1-x1)^2),  D2 = (Gamma(1+m) - E|a xi1 + b xi2|^{2m})/(m-1),
  ct = G/(m-1) = m Gamma(1+m)/4  (region C2, x1 in [3/5,1])  or  ct = B/(m-1) (strip, kappa = 1).
  E|..|^{2m} = x1^m H(z), z = (1-x1)/x1, H = 1 + m^2 z + (m-1)^2 sum_{k>=2} hh_k z^k.
"""
import sys, os
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E
import physical as Ph
from flint import arb, arb_series, ctx

A, ball = E.A, E.ball


def ser(c0):
    """Series c0 + h (cap 3)."""
    return arb_series([c0, arb(1)])


def coef(s, k):
    cs = s.coeffs()
    return cs[k] if k < len(cs) else arb(0)


def add_err_all(v, r):
    if isinstance(v, arb_series):
        cs = list(v.coeffs())
        while len(cs) < ctx.cap:
            cs.append(arb(0))
        return arb_series([c + E.err_arb(r) for c in cs])
    return v + E.err_arb(r)


def hh_sum_geo(M, z, zsup, K=80):
    """sum_{k>=2} hh_k z^k for zsup <= 2/3, M arb or arb_series (z arb or arb_series, not both
    series).  Tail bound valid for all coefficients of order <= 2 in either variable:
      hh_k <= hh_K for k >= K; |d^j hh_k/dm^j| <= hh_k Lam_k^j, Lam_k = 2/m + 2 sum_{j=2}^{k-1} 1/(j-m)
      <= 10 k  (m in [1, 13/8]);  |coef_j z^k| <= 16 k^2 zsup^{k-2} for x1 >= 1/2 (j <= 2).
    Hence tail <= 1600 hh_K sum_{k>K} k^4 zsup^{k-2}  (bounded geometrically, ratio
    r = zsup ((K+2)/(K+1))^4)."""
    assert zsup <= Fr(2, 3)
    hs = []
    h = M * M / 4
    for k in range(2, K + 1):
        hs.append(h)
        h = h * (k - M) ** 2 / ((k + 1) ** 2)
    acc = 0 * z
    for c in reversed(hs):
        acc = acc * z + c
    acc = acc * z * z
    if isinstance(hs[-1], arb_series):
        hK = max(E.frac_upper(abs(c).upper()) for c in hs[-1].coeffs()) * 4   # crude: hh_K over ball
        hK = E.frac_upper(abs(coef(hs[-1], 0)).upper()) * 2 + hK
    else:
        hK = E.frac_upper(abs(hs[-1]).upper())
    r = zsup * Fr(K + 2, K + 1) ** 4
    tail = 1600 * hK * Fr((K + 1) ** 4) * zsup ** (K - 1) * E.geometric_tail(r, 0)
    return add_err_all(acc, tail)


def core(X, M, zsup):
    """D2 - (Gamma(1+m)-1)/(m-1)."""
    one = 0 * X + 0 * M + 1
    L = X.log()
    w = (M - 1) * L
    e1, e1err = Ph.E1(w)
    e1 = add_err_all(e1, e1err)
    z = (one - X) / X
    S = hh_sum_geo(M, z, zsup) if zsup <= Fr(2, 3) else Ph.hh_sum(M, z, zsup)
    Xm = (M * L).exp()
    return -X * L * e1 - (one - X) * ((M + 1) * w.exp() + L * e1) - (M - 1) * Xm * S


def gamma_dd_series_thin(m0):
    """Series in eps of (Gamma(1+m0+eps)-1)/(m0-1+eps), thin m0 > 1."""
    Ms = ser(A(m0))
    return ((1 + Ms).gamma() - 1) / (Ms - 1)


def _psis(x):
    """(Gamma, psi, psi_1, psi_2) at a thin point x (Fraction)."""
    old = ctx.cap
    ctx.cap = 4
    try:
        lg = arb_series([A(x), arb(1)]).lgamma()
    finally:
        ctx.cap = old
    return A(x).gamma(), coef(lg, 1), 2 * coef(lg, 2), 6 * coef(lg, 3)


def gamma_hull(lo, hi):
    """Enclosures of Gamma and its first three derivatives on [lo, hi], 2 <= lo <= hi <= 3, using
    monotonicity on [2, 3]: Gamma and psi increase, psi_1 > 0 decreases, psi_2 < 0 increases."""
    assert 2 <= lo <= hi <= 3
    g0, p0, q0, r0 = _psis(lo)
    g1, p1, q1, r1 = _psis(hi)
    G = g0.union(g1)
    ps = p0.union(p1)
    q = q0.union(q1)
    r = r0.union(r1)
    return G, G * ps, G * (ps * ps + q), G * (ps ** 3 + 3 * ps * q + r)


def gamma_dd_c2_ball(mlo, mhi):
    """(1/2) d^2/dm^2 (Gamma(1+m)-1)/(m-1) on [mlo,mhi] (mlo >= 1)
    = (1/2) int_0^1 tau^2 Gamma3(2 + tau (m-1)) dtau, inside (1/6) hull of Gamma3 on [2, 1+mhi]."""
    g3 = gamma_hull(Fr(2), 1 + Fr(mhi))[3]
    return g3 / 6


def Gt_c2_ball(mlo, mhi):
    """(1/2) d^2/dm^2 [m Gamma(1+m)/4] = (2 Gamma1(1+m) + m Gamma2(1+m))/8 on [mlo, mhi]."""
    hh = gamma_hull(1 + Fr(mlo), 1 + Fr(mhi))
    return (2 * hh[1] + ball(mlo, mhi) * hh[2]) / 8


def Gt(M):
    return M * (1 + M).gamma() / 4


def taylorC2(xlo, xhi, plo, phi, kappa):
    """Lower bound (Fraction) of Ft on the box, W = G."""
    ctx.cap = 3
    x0, m0 = (xlo + xhi) / 2, (plo + phi) / 4
    hx, hm = (xhi - xlo) / 2, (phi - plo) / 4
    mlo, mhi = plo / 2, phi / 2
    zsup = (1 - xlo) / xlo
    Xa, Ma = A(x0), A(m0)
    Mb = ball(mlo, mhi)
    Xb = ball(xlo, xhi)
    k = A(kappa)
    # m-series at thin centre: value and F_m
    Ms = ser(Ma)
    Fm = gamma_dd_series_thin(m0) + core(Xa, Ms, zsup) - Gt(Ms) * (Xa * Xa + k * (1 - Xa) ** 2)
    v00, Fm1 = coef(Fm, 0), coef(Fm, 1)
    # m-series at ball centre (x thin): F_mm/2
    Mbs = ser(Mb)
    c2m = coef(core(Xa, Mbs, zsup), 2) + gamma_dd_c2_ball(mlo, mhi) \
        - Gt_c2_ball(mlo, mhi) * (Xa * Xa + k * (1 - Xa) ** 2)
    # x-series with ball M: F_x(x0, M) and F_xx(X, M)/2
    Xs = ser(Xa)
    Fx = core(Xs, Mb, zsup) - Gt(Mb) * (Xs * Xs + k * (1 - Xs) ** 2)
    Fx1 = coef(Fx, 1)
    Xbs = ser(Xb)
    Fxx = core(Xbs, Mb, zsup) - Gt(Mb) * (Xbs * Xbs + k * (1 - Xbs) ** 2)
    c2x = coef(Fxx, 2)
    lo = E.frac_lower(v00) - hm * E.frac_upper(abs(Fm1).upper()) + hm * hm * min(Fr(0), E.frac_lower(c2m))
    lo += -hx * E.frac_upper(abs(Fx1).upper()) + hx * hx * min(Fr(0), E.frac_lower(c2x))
    return lo, dict(v=v00, Fm=Fm1, c2m=c2m, Fx=Fx1, c2x=c2x)
