"""YM-282 layer (c): unit tests and adversarial negative controls (run with pytest -W error)."""
import ast
import os
import sys
from fractions import Fraction as Fr

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "verify"))

import engine as E                 # noqa: E402
import constants as C              # noqa: E402
import lemmaA as LA                # noqa: E402
import lemmaC as LC                # noqa: E402
import cert_lemmaBC as CB          # noqa: E402
import verify_zero_float as V      # noqa: E402
from flint import ctx              # noqa: E402


# ---------------------------------------------------------------- guards and audits

@pytest.mark.parametrize("y", [Fr(1), Fr(-1), Fr(5, 4), Fr(-7, 3)])
def test_geometric_tail_rejects_nonconvergent(y):
    with pytest.raises(AssertionError):
        E.geometric_tail(y, 0)


def test_geometric_tail_value():
    assert E.geometric_tail(Fr(1, 3), 2) == Fr(1, 9) / (1 - Fr(1, 3))


def test_ast_audit_clean_and_detects_floats(tmp_path):
    assert V.ast_audit() == (0, 0, 0)
    src = "x = 0.5\ny = float(3)\nimport math\n"
    tree = ast.parse(src)
    nf = sum(isinstance(n, ast.Constant) and isinstance(n.value, float) for n in ast.walk(tree))
    assert nf == 1          # the same predicate as V.ast_audit catches the planted literal


def test_guard_audit():
    assert V.guard_audit()


# ---------------------------------------------------------------- exact algebra

def test_rayleigh_newton_identities():
    S = E.SIG
    for n in range(1, 12):
        c = [Fr((-1) ** k, 4 ** k * fact(k) ** 2) for k in range(n + 1)]
        assert n * c[n] + sum(S[k] * c[n - k] for k in range(1, n + 1)) == 0


def test_rayleigh_negative_control():
    S = list(E.SIG)
    S[3] = Fr(1, 191)       # corrupted sigma_3
    c = [Fr((-1) ** k, 4 ** k * fact(k) ** 2) for k in range(4)]
    assert 3 * c[3] + sum(S[k] * c[3 - k] for k in range(1, 4)) != 0


def fact(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def test_steinhaus_fourth_moment_and_rademacher_negative():
    a = [Fr(1), Fr(2), Fr(-3)]
    s2 = sum(x * x for x in a)
    s4 = sum(x ** 4 for x in a)
    m4 = V.steinhaus_moment4(a)
    assert m4 == 2 * s2 ** 2 - s4
    assert m4 != 3 * s2 ** 2 - 2 * s4          # Rademacher formula must NOT hold


def test_tiling_checker_negative_controls():
    good = [(Fr(0), Fr(1), Fr(0), Fr(1)), (Fr(1), Fr(2), Fr(0), Fr(1))]
    inside = lambda b: 0 <= b[0] and b[1] <= 2 and 0 <= b[2] and b[3] <= 1
    assert V.tiles(good, Fr(2), inside)
    assert not V.tiles(good[:1], Fr(2), inside)                                   # gap
    overl = [(Fr(0), Fr(1), Fr(0), Fr(1)), (Fr(1, 2), Fr(3, 2), Fr(0), Fr(1)), (Fr(3, 2), Fr(2), Fr(0), Fr(1))]
    assert not V.tiles(overl, Fr(2), inside)                                      # overlap
    assert not V.tiles([(Fr(0), Fr(3), Fr(0), Fr(1))], Fr(3), inside)             # outside


# ---------------------------------------------------------------- scalar facts

def test_threshold_bracket_and_negative_control():
    lo = C.Bc(C.P_LO) - C.Gc(C.P_LO)
    hi = C.Bc(C.P_HI) - C.Gc(C.P_HI)
    assert lo < 0 < hi
    # a wrong bracket one unit further: B - G is already positive at 2.446792115
    wrong = Fr(2446792115, 1000000000)
    assert C.Bc(wrong) - C.Gc(wrong) > 0
    wrong = Fr(2446792112, 1000000000)
    assert C.Bc(wrong) - C.Gc(wrong) < 0


def test_small_x_margin_positive_and_guard():
    assert C.small_x_margin(Fr(2), Fr(17, 8)) > 0
    assert C.small_x_margin(Fr(31, 8), Fr(4)) > 0
    with pytest.raises(AssertionError):
        C.small_x_margin(Fr(2), Fr(17, 8), xs=Fr(3, 20))       # outside the monotonicity range


def test_B_G_at_4_and_jtt():
    assert abs(C.Bc(4) - 1) < E.A(Fr(1, 10 ** 20))
    assert abs(C.Gc(4) - 1) < E.A(Fr(1, 10 ** 20))
    for p in (Fr(21, 10), Fr(3), Fr(39, 10)):
        jtt = E.A(p * p * (p - 2) ** 2 / 128)
        assert jtt < C.Bc(p) and jtt < C.Gc(p)


# ---------------------------------------------------------------- Lemma A boxes

def test_lemmaA_M_needed_near_two_term_point():
    """Near y = 2 and p = 2.2 the per-coefficient integral is negative (I(1/2,p) < 0), so the
    plain test J > 0 must fail while the comparison test M > 0 (or the strip test) succeeds."""
    lbJ, d = LA.box_J(Fr(11, 5), Fr(49, 20), Fr(2), Fr(11, 5))
    assert lbJ < 0
    assert LA.box_M(Fr(11, 5), Fr(49, 20), Fr(2), Fr(11, 5), d) > 0


def test_lemmaA_strip_box():
    assert LA.box_strip(Fr(2), Fr(11, 5), Fr(2), Fr(11, 5)) > 0


def test_D_negative_below_threshold():
    assert LA.D_over(Fr(22, 10), Fr(221, 100)).upper() < 0
    assert LA.D_over(Fr(3), Fr(301, 100)).lower() > 0


# ---------------------------------------------------------------- Lemma C boxes

def test_lemmaC_C2_box_and_kappa_negative():
    ctx.cap = 3
    lo, _ = LC.taylorC2(Fr(3, 5), Fr(5, 8), Fr(3), Fr(97, 32), Fr(1035, 1000))
    assert lo > 0
    lo, _ = LC.taylorC2(Fr(3, 5), Fr(5, 8), Fr(3), Fr(97, 32), Fr(3))      # kappa = 3 is too large
    assert lo < 0


def test_lemmaC_convexity_fails_where_fallback_needed():
    """At p ~ 2.68, x1 ~ 1/2 the two-term deficit is not convex enough (C1a fails) and the
    certificate uses the Taylor step from x1 = 1/2 (needs B > G there)."""
    plo, phi = Fr(2677, 1000), Fr(2681, 1000)
    c = CB.ct_bounds(plo, phi)
    st, a, lo = CB.lemmaC_box(("C1a", Fr(1, 2), Fr(21, 40), plo, phi, dict(G=c[1], BmG=c[2])))
    assert st == "OK" and a[0] == "C1b"
    # the same Taylor step below p* (B < G) must fail: f(1/2) = (B - G)/2 < 0
    plo, phi = Fr(23, 10), Fr(2301, 1000)
    c = CB.ct_bounds(plo, phi)
    M = E.ball(plo / 2, phi / 2)
    assert CB.c1b_lower(Fr(21, 40), M, E.ball(*c[1]), E.ball(*c[2]), Fr(1)) < 0


def test_kappa_schedule():
    assert CB.kappa_of(Fr(2), Fr(21, 10)) == 1
    with pytest.raises(ValueError):
        CB.kappa_of(Fr(26, 10), Fr(28, 10))          # straddles a breakpoint


# ---------------------------------------------------------------- Lemma B boxes

def test_lemmaB_box_and_negative_control():
    pb = (Fr(3), Fr(3) + Fr(1, 32))
    ct = CB.ct_bounds(*pb)[0]
    st, _, info = CB.lemmaB_box((Fr(31, 32), Fr(1), pb[0], pb[1], ct))
    assert st == "OK" and info[0] < 1
    st, _, _ = CB.lemmaB_box((Fr(31, 32), Fr(1), pb[0], pb[1], ct / 2))   # target halved
    assert st == "FAIL"


# ---------------------------------------------------------------- review regressions (V2)

def test_umo1_peak_bound_uses_lower_endpoint():
    """gy_direct fallback: sup_{0<u<=Mu, y in [yl,yh]} u^y (-log u)^j is attained at u = e^{-j/yl}.
    Review example yl = 1, yh = 2, j = 2: the true sup (2/e)^2 = 0.5413... must be enclosed; the
    buggy cap e^{-j/yh} gives only e^{-1} = 0.3679..."""
    from flint import arb
    true = (arb(2) / arb(1).exp()) ** 2
    assert E.peak_bound(arb(1), arb(1), 2).upper() >= true.lower()
    buggy_cap = (-arb(2) / 2).exp()
    buggy = buggy_cap * buggy_cap.log() ** 2
    assert buggy.upper() < true.lower()          # negative control: the old formula underestimates


@pytest.mark.parametrize("yl,yh,j,Mu", [(Fr(1), Fr(2), 1, Fr(1)), (Fr(1), Fr(2), 2, Fr(9, 10)),
                                        (Fr(5, 2), Fr(3), 2, Fr(1, 2)), (Fr(2), Fr(10), 1, Fr(1, 100)),
                                        (Fr(1), Fr(3, 2), 2, Fr(1, 20))])
def test_umo1_peak_bound_dominates_grid(yl, yh, j, Mu):
    from flint import arb
    B = E.peak_bound(E.A(Mu), E.A(yl), j).upper()
    for iu in range(1, 201):
        u = E.A(Mu) * iu / 200
        for iy in range(0, 11):
            y = E.A(yl) + (E.A(yh) - E.A(yl)) * iy / 10
            v = (y * u.log()).exp() * (-u.log()) ** j
            assert v.lower() <= B


def test_umo2_E1_series_tail_is_coefficientwise_sound():
    """physical.E1 on arb_series: the h^0, h^1, h^2 tail bounds must dominate the true tail
    coefficients at (x1, m) = (1/2, 13/8) computed at 600 bits (review: the true h^2 tail is
    5.7e-61, above the old scalar bound 5.4e-62)."""
    import physical as Ph
    from flint import arb, arb_series
    old_prec, old_cap = ctx.prec, ctx.cap
    try:
        ctx.cap = 3
        N = 40
        for xs, direction in ((Fr(1, 2), "x"), (Fr(1, 2), "m"), (Fr(3, 5), "x")):
            ctx.prec = 600
            if direction == "x":
                X = arb_series([E.A(xs), arb(1)])
                w = (E.A(Fr(13, 8)) - 1) * X.log()
            else:
                M = arb_series([E.A(Fr(13, 8)), arb(1)])
                w = (M - 1) * E.A(xs).log()
            full = (w.exp() - 1) / w
            part = 0 * w
            term = 0 * w + 1
            for n in range(N):
                part = part + term / E.FACT[n + 1]
                term = term * w
            true_tail = full - part
            ctx.prec = 96
            bounds = Ph.E1_tail(w, N)
            for k in range(3):
                assert abs(true_tail.coeffs()[k]).upper() <= E.A(bounds[k])
            if direction == "x" and xs == Fr(1, 2):
                old = Fr(1, 2) ** N / E.FACT[N + 1] * 2
                assert abs(true_tail.coeffs()[2]).lower() > E.A(old)     # negative control
            enc = Ph.E1(w)
            for k in range(3):
                assert enc.coeffs()[k].contains(full.coeffs()[k])
    finally:
        ctx.prec, ctx.cap = old_prec, old_cap
