"""Physical-space closed forms for the two-term deficit, normalised by (m-1), m = p/2.

  D2(x1, m) := [Gamma(1+m) - E|sqrt(x1) xi1 + sqrt(1-x1) xi2|^{2m}] / (m-1),   1/2 <= x1 <= 1,
  E|a xi1 + b xi2|^{2m} = x1^m H(z),  z = (1-x1)/x1 in [0,1],  H(z) = 2F1(-m,-m;1;z)
                        = 1 + m^2 z + (m-1)^2 sum_{k>=2} hh_k z^k,
  hh_k = m^2 prod_{j=2}^{k-1} (j-m)^2 / (k!)^2 >= 0.
  Using x1 + (1-x1) = 1:
  D2 = (Gamma(1+m)-1)/(m-1) - x1 L E1((m-1)L) - (1-x1)[(m+1) e^{(m-1)L} + L E1((m-1)L)]
       - (m-1) x1^m sum_{k>=2} hh_k z^k,     L = log x1,  E1(w) = (e^w-1)/w.
  Btil = B/(m-1) = 2 D2(1/2, m),  Gtil = G/(m-1) = m Gamma(1+m)/4.
All functions accept arb or arb_series arguments for x1 (Taylor models in x1).
"""
import sys, os
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E
from flint import arb, arb_series, ctx

A = E.A
KH = 400


def E1_tail(w, N):
    """Rigorous bounds for the tail T(w) = sum_{n>=N} w^n/(n+1)!.

    arb input: returns one Fraction t with |T(w)| <= t.
    arb_series input w = sum_j w_j h^j (truncated at ctx.cap): returns a list [t_0, ..., t_{cap-1}]
    with |[h^j] T(w(h))| <= t_j, computed coefficient by coefficient from a Cauchy majorant
    (YM-282 review UMO-2; no a-priori assumption on w is used):
      W(h) = sum_j |w_j|^up h^j has nonnegative coefficients and majorises w, so
      |[h^j] w^n| <= [h^j] W^n <= W(rho)^n / rho^j for every rho > 0, hence with R = W(rho)
      |[h^j] T| <= rho^{-j} sum_{n>=N} R^n/(n+1)! <= rho^{-j} R^N/(N+1)! * 1/(1 - R/(N+2)).
    Only the coefficients w_0..w_j enter [h^j] w^n, so the truncation of w at ctx.cap is harmless."""
    if isinstance(w, arb_series):
        cs = list(w.coeffs())
        while len(cs) < ctx.cap:
            cs.append(arb(0))
        ab = [E.frac_upper(abs(c).upper()) for c in cs[:ctx.cap]]
        rho = E1_RHO
        R = _round_up(sum(a * rho ** j for j, a in enumerate(ab)))
        base = _round_up(R ** N / E.FACT[N + 1] * E.geometric_tail(R / (N + 2), 0))
        return [base / rho ** j for j in range(ctx.cap)]
    R = _round_up(E.frac_upper(abs(w).upper()))
    return _round_up(R ** N / E.FACT[N + 1] * E.geometric_tail(R / (N + 2), 0))


def _round_up(q, bits=64):
    """Smallest Fraction n/2^k >= q with about `bits` significant bits (q >= 0)."""
    q = Fr(q)
    if q == 0:
        return q
    k = bits - (q.numerator.bit_length() - q.denominator.bit_length())
    n = -((-q.numerator * 2 ** k) // q.denominator) if k >= 0 else -((-q.numerator) // (q.denominator * 2 ** (-k)))
    return Fr(n, 2 ** k) if k >= 0 else Fr(n * 2 ** (-k))


E1_RHO = Fr(1, 4)


def E1(w, N=40):
    """(e^w - 1)/w = sum_{n>=0} w^n/(n+1)!  (arb or arb_series w), returned as a rigorous
    enclosure: partial sum to n < N plus the coefficient-wise tail bound of E1_tail."""
    term = 0 * w + 1
    tot = 0 * w
    for n in range(N):
        tot = tot + term / E.FACT[n + 1]
        term = term * w
    t = E1_tail(w, N)
    if isinstance(w, arb_series):
        cs = list(tot.coeffs())
        while len(cs) < ctx.cap:
            cs.append(arb(0))
        return arb_series([c + E.err_arb(r) for c, r in zip(cs[:ctx.cap], t)])
    return tot + E.err_arb(t)


def gamma_dd(M, K=12):
    if M.lower() >= 1 + arb(1) / 20:
        return ((1 + M).gamma() - 1) / (M - 1)
    return gamma_dd_taylor(M, K)


def gamma_dd_taylor(M, K=12):
    """(Gamma(1+m) - 1)/(m-1) for m in the arb ball M (m >= 1), by Taylor expansion of Gamma at 2
    with Lagrange remainder from a ball-centred Taylor series."""
    ctx.cap = K + 2
    try:
        g = arb_series([arb(2), 1]).gamma()           # coefficients Gamma^{(k)}(2)/k!
        lo = arb(2)
        Mi = M
        hull = arb(2).union(1 + M)
        gb = arb_series([hull, 1]).gamma()            # coefficients over the hull
        eps = M - 1
        tot = arb(0)
        for k in range(1, K + 1):
            tot += g.coeffs()[k] * eps ** (k - 1)
        tot += gb.coeffs()[K + 1] * eps ** K
    finally:
        ctx.cap = 8
    return tot


def add_err(v, r):
    """Add a symmetric error r (Fraction) to every coefficient of a series, or to an arb."""
    if isinstance(v, arb_series):
        cs = [c + E.err_arb(r) for c in v.coeffs()]
        while len(cs) < ctx.cap:
            cs.append(E.err_arb(r))
        return arb_series(cs)
    return v + E.err_arb(r)


def hh_sum(M, z, zsup):
    """sum_{k>=2} hh_k z^k (z arb or arb_series in h = x1 - x1_0), zsup = Fraction >= sup z, <= 1.
    Tails (hh_{k+1}/hh_k = (k-m)^2/(k+1)^2 <= (k-1)/(k+1), and for t'_k = k^2 hh_k the ratio is
    (k-m)^2/k^2 <= ((k-1)/k)^2):  value coefficient <= hh_K (K-1) (telescoping, or geometric if
    zsup <= 9/10); first/second h-coefficients <= 16 sum_{k>K} k^2 hh_k zsup^{k-2} <= 16 t'_K (K-1),
    using |z'| = 1/x1^2 <= 4 and |z''|/2 = 1/x1^3 <= 8 for x1 >= 1/2."""
    K = 2000 if zsup > Fr(9, 10) else 80
    hs = []
    h = M * M / 4                                    # hh_2
    for k in range(2, K + 1):
        hs.append(h)
        h = h * (k - M) ** 2 / ((k + 1) ** 2)
    acc = 0 * z
    for c in reversed(hs):
        acc = acc * z + c
    acc = acc * z * z
    hK = E.frac_upper(abs(hs[-1]).upper())
    tK = hK * K * K
    if zsup <= Fr(9, 10):
        t0 = hK * zsup ** (K + 1) * E.geometric_tail(zsup, 0)
        t12 = 16 * tK * zsup ** (K - 1) * E.geometric_tail(zsup, 0)
    else:
        t0 = hK * (K - 1)
        t12 = 16 * tK * (K - 1)
    if isinstance(acc, arb_series):
        cs = list(acc.coeffs())
        while len(cs) < ctx.cap:
            cs.append(arb(0))
        cs = [cs[0] + E.err_arb(t0)] + [c + E.err_arb(t12) for c in cs[1:]]
        return arb_series(cs)
    return acc + E.err_arb(t0)


def D2(X, M, zsup=None):
    """Two-term normalised deficit; X arb or arb_series (x1), M arb ball for m."""
    one = 0 * X + 1
    L = X.log()
    w = (M - 1) * L
    e1 = E1(w)
    z = (one - X) / X
    if zsup is None:
        zsup = Fr(1)
    S = hh_sum(M, z, zsup)
    Xm = (M * L).exp()
    return gamma_dd(M) - X * L * e1 - (one - X) * ((M + 1) * w.exp() + L * e1) - (M - 1) * Xm * S


def Btil(M):
    return 2 * D2(A(Fr(1, 2)), M, Fr(1))


def Gtil(M):
    return M * (1 + M).gamma() / 4


def ctil(M):
    """c/(m-1) with c = min(B, G)."""
    b, g = Btil(M), Gtil(M)
    lo = b.lower() if b.lower() < g.lower() else g.lower()
    hi = b.upper() if b.upper() < g.upper() else g.upper()
    return lo.union(hi)
