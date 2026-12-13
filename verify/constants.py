"""Certified scalar facts: Bessel constants, the small-x lemma, the threshold p*."""
import sys, os
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E
import lemmaA as LA
from flint import arb

A, ball = E.A, E.ball


def j0_positive(U=Fr(12, 5), n=480):
    """J0 > 0 on [0, U]: interval subdivision with mean-value balls (|J0'| = |J1| <= 1)."""
    for i in range(n):
        a, b = U * i / n, U * (i + 1) / n
        v = E.J0b(E.cball(a, b)).real
        if not (v > 0):
            return False
    return True


def j0_beta(beta=E.BETA, lo=Fr(12, 5), hi=Fr(39, 10), n=3000):
    """|J0| <= beta on [lo, hi] and J0(hi)^2 + J1(hi)^2 <= beta^2; since (J0^2+J1^2)' = -2 J1^2/u <= 0
    this gives |J0(u)| <= beta for all u >= lo."""
    for i in range(n):
        a, b = lo + (hi - lo) * i / n, lo + (hi - lo) * (i + 1) / n
        v = E.J0b(E.cball(a, b))
        if not (v.abs_upper() < A(beta)):
            return False
    h = A(hi)
    return bool(h.bessel_j(0) ** 2 + h.bessel_j(1) ** 2 < A(beta) ** 2)


def Mn(n, P):
    """int_0^inf t^{2n-p-1} e^{-t^2/4} dt = 2^{2n-p-1} Gamma(n - p/2)."""
    return ((2 * n - P - 1) * arb(2).log()).exp() * (n - P / 2).gamma()


def small_x_margin(plo, phi, xs=Fr(1, 10)):
    """Lower bound (Fraction) over p in [plo, phi] of the small-x margin (paper, Lemma 5.2):
      m(x,p) = P3/576 - P4/8192 - x P5/36864 - x^2 P6 (1/663552 + 3/262144) - x^3 3 P7/2359296
               - x^4 9 P8/33554432 - (4/x+4) e^{-1/x}/288 - e^{-1/x}/(32 x) - beta^{1/x}/(2 j^2 x),
    P_n = 2^{2n-p-1} Gamma(n-p/2), j^2 = 144/25.  Each subtracted term is nondecreasing in
    x in (0, 1/10], so I(x,p)/x >= m(x,p) >= m(xs,p)."""
    assert Fr(0) < xs <= Fr(1, 10)
    P = ball(plo, phi)
    X = A(xs)
    main = Mn(3, P) / 576 - Mn(4, P) / 8192 - X * Mn(5, P) / 36864 \
        - X ** 2 * Mn(6, P) * (A(Fr(1, 663552)) + A(Fr(3, 262144))) \
        - X ** 3 * 3 * Mn(7, P) / 2359296 - X ** 4 * 9 * Mn(8, P) / 33554432
    ea = (-1 / X).exp()
    tails = (4 / X + 4) * ea / 288 + ea / (32 * X) + (A(E.BETA).log() / X).exp() / (2 * A(E.J1SQ_LO) * X)
    return E.frac_lower(main - tails)


def small_x_cert():
    """Small-x lemma on p in [2, 4] in 16 subintervals."""
    grid = [Fr(2) + Fr(i, 8) for i in range(17)]
    return [(a, b, small_x_margin(a, b)) for a, b in zip(grid, grid[1:])]


def Bc(p):
    P = A(p)
    g = (1 + P / 2).gamma()
    return 2 * (g - (-P / 2 * arb(2).log()).exp() * (1 + P).gamma() / (g * g))


def Gc(p):
    P = A(p)
    return (1 + P / 2).gamma() * P * (P - 2) / 16


def D_deriv_over(plo, phi):
    """Enclosure of D'(p) = 2^{-p/2} (J_p(2,p) - (log 2/2) J(2,p)) over [plo, phi]."""
    p0, hp = (plo + phi) / 2, (phi - plo) / 2
    Jp = LA.ballJ(Fr(2), Fr(2), plo, phi, 0, 1)
    Jpp = LA.ballJ(Fr(2), Fr(2), plo, phi, 0, 2)
    J = LA.thin(Fr(2), p0, 0, 0) + E.err_arb(hp) * Jp
    Jpc = LA.thin(Fr(2), p0, 0, 1) + E.err_arb(hp) * Jpp
    return (-ball(plo, phi) / 2 * arb(2).log()).exp() * (Jpc - arb(2).log() / 2 * J)


P_LO = Fr(2446792113, 1000000000)      # bracket of p*: B < G at P_LO, B > G at P_HI
P_HI = Fr(2446792114, 1000000000)


def threshold_cert():
    """Returns a list of (kind, plo, phi, bound) certifying: D < 0 on [2, 12/5], D' > 0 on
    [12/5, 5/2], D > 0 on [5/2, 4]; and B - G changes sign on [P_LO, P_HI]."""
    out = []
    grid = [Fr(2) + Fr(i, 40) for i in range(17)]          # [2, 12/5]
    for a, b in zip(grid, grid[1:]):
        d = LA.D_over(a, b)
        out.append(('Dneg', a, b, E.frac_upper(d)))
    grid = [Fr(12, 5) + Fr(i, 80) for i in range(9)]       # [12/5, 5/2]
    for a, b in zip(grid, grid[1:]):
        d = D_deriv_over(a, b)
        out.append(('Dprime', a, b, E.frac_lower(d)))
    grid = [Fr(5, 2) + Fr(i, 20) for i in range(31)]       # [5/2, 4]
    for a, b in zip(grid, grid[1:]):
        d = LA.D_over(a, b)
        out.append(('Dpos', a, b, E.frac_lower(d)))
    out.append(('BGlo', P_LO, P_LO, E.frac_upper(Bc(P_LO) - Gc(P_LO))))
    out.append(('BGhi', P_HI, P_HI, E.frac_lower(Bc(P_HI) - Gc(P_HI))))
    return out


def threshold_ok(out):
    ok = True
    for (k, a, b, v) in out:
        if k == 'Dneg' or k == 'BGlo':
            ok = ok and v < 0
        else:
            ok = ok and v > 0
    return ok
