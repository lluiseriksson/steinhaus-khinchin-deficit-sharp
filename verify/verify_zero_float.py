"""YM-282 layer (a): zero-float verification with exact Fractions and Arb (python-flint) balls.

Re-proves every computational ingredient of the paper (numbers refer to paper/main.tex):

  (Z1) Rayleigh sums sigma_m = sum_k j_{0,k}^{-2m} as exact rationals from the power series
       of J0; sigma_1..sigma_4 and the ratio bound sigma_{m+1} <= sigma_m * 25/144     (Sec. 3)
  (Z2) exact constants of the small-x lemma                                           (Lemma 5.2)
  (Z3) J0 > 0 on [0, 12/5] (so j_{0,1}^2 > 144/25) and |J0(u)| <= 81/200 for u >= 12/5  (Lemma 3.1)
  (Z4) small-x lemma: margin m(1/10, p) > 0 on 16 p-intervals covering [2, 4]       (Lemma 5.2)
  (Z5) threshold: D < 0 on [2, 12/5], D' > 0 on [12/5, 5/2], D > 0 on [5/2, 4],
       and B - G < 0 at P_LO, > 0 at P_HI (so p* in [P_LO, P_HI], unique)            (Thm 1.2 (c))
  (Z6) Lemma A: every box of certs/lemmaA.json re-verified; boxes tile the region      (Theorem 5.1)
  (Z7) Lemma C: every box of certs/lemmaBC.json re-verified; boxes tile [1/2,1]x[2,13/4] (Lemma 6.2)
  (Z8) Lemma B: every box re-verified (incl. the s >= S_MAX tail); tiling              (Lemma 6.1)
  (Z9) kappa schedule: kappa >= 1, tiles [2, 13/4]
  (Z10) exact algebra: Steinhaus fourth moment E|S|^4 = 2 (sum a^2)^2 - sum a^4 (exact, via
       fourth roots of unity), two-term even moments, B(4) = G(4) = 1, JTT constant at p = 4
  (Z11) Corollary 1.3: certified c*_p/c_{p,2} at p* and on a p-grid; psi(3) < 1 (monotone on [p*,4])
  AST audit: no float literal, no float() call, no math/numpy/mpmath import in the rigorous
  modules -> prints "AST (0, 0, 0)".

Every geometric tail goes through engine.geometric_tail, which asserts |y| < 1 and uses
r = max(Fraction(1), ...) * |y|.

Usage: python verify/verify_zero_float.py [--nproc N] [--sample K]
  --sample K re-verifies only every K-th box of the box certificates (coverage is always
  checked in full); the default K = 1 re-verifies everything.
"""
import ast
import itertools
import json
import os
import sys
from fractions import Fraction as Fr
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import engine as E          # noqa: E402
import constants as C       # noqa: E402
import lemmaA as LA         # noqa: E402
import cert_lemmaA as CA    # noqa: E402
import cert_lemmaBC as CB   # noqa: E402
import lemmaC as LC         # noqa: E402

RESULTS = []
RIGOROUS = ["engine.py", "constants.py", "lemmaA.py", "lemmaB.py", "lemmaC.py", "physical.py",
            "cert_lemmaA.py", "cert_lemmaBC.py", "verify_zero_float.py"]


def check(name, ok):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name, flush=True)
    if not ok:
        raise SystemExit("FAILED: " + name)


def dec(x, digits=8):
    """Exact Fraction -> truncated decimal string (no floating point)."""
    x = Fr(x)
    sign = "-" if x < 0 else ""
    x = abs(x)
    ip = x.numerator // x.denominator
    y = (x - ip) * 10 ** digits
    return "%s%d.%0*d" % (sign, ip, digits, y.numerator // y.denominator)


# ------------------------------------------------------------------ geometry of certificates

def tiles(boxes, region_area, inside):
    """boxes: list of (xlo, xhi, plo, phi) Fractions.  True iff every box lies in the region
    (predicate `inside`), the interiors are pairwise disjoint (sweep over p) and the total area
    equals the region area; then the closed boxes cover the closed region."""
    if not all(b[0] < b[1] and b[2] < b[3] and inside(b) for b in boxes):
        return False
    area = sum((b[1] - b[0]) * (b[3] - b[2]) for b in boxes)
    if area != region_area:
        return False
    order = sorted(boxes, key=lambda b: (b[2], b[0]))
    active = []
    for b in order:
        active = [a for a in active if a[3] > b[2]]
        for a in active:
            if a[0] < b[1] and b[0] < a[1]:
                return False
        active.append(b)
    return True


# ------------------------------------------------------------------ (Z1)-(Z2)

def Z1():
    S = E.SIG
    check("Z1 sigma_1 = 1/4, sigma_2 = 1/32, sigma_3 = 1/192, sigma_4 = 11/12288",
          S[1] == Fr(1, 4) and S[2] == Fr(1, 32) and S[3] == Fr(1, 192) and S[4] == Fr(11, 12288))
    check("Z1 sigma_{m+1} <= (25/144) sigma_m for m < %d (consistent with j01^2 > 144/25)" % E.MR,
          all(0 < S[m + 1] <= S[m] * Fr(25, 144) for m in range(1, E.MR)))


def Z2():
    s4 = E.SIG[4] / 4
    check("Z2 sigma_4/4 = 11/49152 and (11/49152)/(1 - 4*25/144) = 3/4096 (Delta H <= 3u^2/4096)",
          s4 == Fr(11, 49152) and s4 / (1 - 4 * Fr(25, 144)) == Fr(3, 4096))
    check("Z2 moment denominators 576 = 3/sigma_3, 8192 = 2*64^2, 36864 = 64*576, 663552 = 2*576^2,"
          " 262144 = 64*4096, 2359296 = 576*4096, 33554432 = 2*4096^2",
          Fr(1, 576) == E.SIG[3] / 3 and 8192 == 2 * 64 ** 2 and 36864 == 64 * 576
          and 663552 == 2 * 576 ** 2 and 262144 == 64 * 4096 and 2359296 == 576 * 4096
          and 33554432 == 2 * 4096 ** 2)
    # (a+b+d)^2/2 with a = t^4/64, b = x t^6/576, d = 3 x^2 t^8/4096: coefficient check
    a, b, d = Fr(1, 64), Fr(1, 576), Fr(3, 4096)
    coeffs = {(8, 0): a * a / 2, (10, 1): a * b, (12, 2): b * b / 2 + a * d, (14, 3): b * d, (16, 4): d * d / 2}
    check("Z2 expansion of (a+b+d)^2/2: 1/8192, 1/36864, 1/663552 + 3/262144, 3/2359296, 9/33554432",
          coeffs == {(8, 0): Fr(1, 8192), (10, 1): Fr(1, 36864), (12, 2): Fr(1, 663552) + Fr(3, 262144),
                     (14, 3): Fr(3, 2359296), (16, 4): Fr(9, 33554432)})
    j2 = E.J1SQ_LO
    check("Z2 u^2 <= 4 < 144/25 (cut T_a = 2/sqrt(x) lies below T_1 = (12/5)/sqrt(x)); T_a >= 1",
          4 < j2 and 4 / Fr(1, 10) >= 1)


# ------------------------------------------------------------------ (Z3)-(Z5)

def Z3():
    check("Z3 J0 > 0 on [0, 12/5] (480 mean-value balls) => j_{0,1}^2 > 144/25", C.j0_positive())
    check("Z3 |J0| <= 81/200 on [12/5, 39/10] (3000 balls) and J0^2 + J1^2 <= (81/200)^2 at 39/10",
          C.j0_beta())


def Z4():
    r = C.small_x_cert()
    cover = r[0][0] == 2 and r[-1][1] == 4 and all(r[i][1] == r[i + 1][0] for i in range(len(r) - 1))
    mn = min(m for (_, _, m) in r)
    check("Z4 small-x lemma: m(1/10, p) > 0 on [2, 4] (16 intervals), min margin %s" % dec(mn), cover and mn > 0)
    return r


def Z5():
    out = C.threshold_cert()
    kinds = [o[0] for o in out]
    segs = [(o[1], o[2]) for o in out if o[0] in ("Dneg", "Dprime", "Dpos")]
    cover = segs[0][0] == 2 and segs[-1][1] == 4 and all(segs[i][1] == segs[i + 1][0] for i in range(len(segs) - 1))
    dneg = [o for o in out if o[0] == "Dneg"]
    dpos = [o for o in out if o[0] == "Dpos"]
    dpr = [o for o in out if o[0] == "Dprime"]
    check("Z5 D < 0 on [2, 12/5], D' > 0 on [12/5, 5/2], D > 0 on [5/2, 4] (contiguous cover of [2,4])",
          cover and dneg[-1][2] == Fr(12, 5) and dpr[-1][2] == Fr(5, 2) and dpos[-1][2] == 4
          and C.threshold_ok(out) and kinds.count("BGlo") == 1 and kinds.count("BGhi") == 1)
    bglo = [o for o in out if o[0] == "BGlo"][0][3]
    bghi = [o for o in out if o[0] == "BGhi"][0][3]
    check("Z5 B - G < 0 at p = %s (upper bound %s), > 0 at p = %s; p* in this bracket" %
          (dec(C.P_LO, 9), dec(bglo, 15), dec(C.P_HI, 9)), bglo < 0 < bghi and Fr(12, 5) < C.P_LO < C.P_HI < Fr(5, 2))
    return out


# ------------------------------------------------------------------ (Z6) Lemma A

def load_json(name):
    with open(os.path.join(ROOT, "certs", name), encoding="utf-8") as fh:
        return json.load(fh)


def _fr(s):
    return Fr(s)


def _A_work(rec):
    kind, ylo, yhi, plo, phi, test = rec
    if kind == "strip":
        lb = LA.box_strip(ylo, yhi, plo, phi)
        return lb > 0 and test == "N", lb
    lbJ, d = LA.box_J(ylo, yhi, plo, phi)
    if test == "J":
        return lbJ > 0, lbJ
    lbM = LA.box_M(ylo, yhi, plo, phi, d)
    return test == "M" and lbM > 0, lbM


def Z6(pool, sample):
    js = load_json("lemmaA.json")
    PD, ETA, YS, PA = _fr(js["P_D"]), _fr(js["ETA"]), _fr(js["Y_S"]), _fr(js["P_A"])
    check("Z6 Lemma A parameters: P_D = 13/5, strip [2, 11/5], Y_S = 10 (x_s = 1/10), P_A = 13/4",
          (PD, ETA, YS, PA) == (CA.P_D, CA.ETA, CA.Y_S, CA.P_A) == (Fr(13, 5), Fr(1, 5), Fr(10), Fr(13, 4)))
    recs = [(b["kind"], _fr(b["y"][0]), _fr(b["y"][1]), _fr(b["p"][0]), _fr(b["p"][1]), b["test"])
            for b in js["boxes"]]
    allb = [(r[1], r[2], r[3], r[4]) for r in recs]
    strip = [(r[1], r[2], r[3], r[4]) for r in recs if r[0] == "strip"]

    def inside(b):
        return (b[3] <= PA and 2 <= b[0] and b[1] <= YS) or (b[2] >= PA and 1 <= b[0] and b[1] <= YS)
    area = (YS - 2) * (PA - 2) + (YS - 1) * (4 - PA)
    check("Z6 Lemma A boxes (%d) tile ([2,10] x [2,13/4]) u ([1,10] x [13/4,4]) in (y, p)" % len(recs),
          tiles(allb, area, inside))
    check("Z6 strip boxes (%d) tile [2, 11/5] x [2, 13/5] (monotonicity of y^{-p/2} Jf there)" % len(strip),
          tiles(strip, ETA * (PD - 2), lambda b: 2 <= b[0] and b[1] <= 2 + ETA and 2 <= b[2] and b[3] <= PD))
    todo = recs[::sample]
    res = pool.map(_A_work, todo, chunksize=1)
    ok = all(r[0] for r in res)
    mn = min(r[1] for r in res)
    check("Z6 Lemma A: %d/%d boxes re-verified (J > 0, M > 0 or N > 0), min lower bound %s"
          % (len(todo), len(recs), dec(mn, 10)), ok and mn > 0)


# ------------------------------------------------------------------ (Z7)-(Z9) Lemmas B, C

def _ct(pb):
    return CB.ct_bounds(pb[0], pb[1])


def _C_work(rec):
    kind, x1lo, x1hi, plo, phi = rec
    ex = None
    if kind != "C2":
        c = CB.ct_bounds(plo, phi)
        ex = dict(G=c[1], BmG=c[2])
    st, a, lo = CB.lemmaC_box((kind, x1lo, x1hi, plo, phi, ex))
    if kind == "C1a" and a[0] != "C1a":
        return False, lo
    return st == "OK" and lo > 0, lo


def _B_work(rec):
    x1lo, x1hi, plo, phi = rec
    ct = CB.ct_bounds(plo, phi)[0]
    st, a, info = CB.lemmaB_box((x1lo, x1hi, plo, phi, ct))
    if st != "OK":
        return False, Fr(9)
    return True, max(info[0], info[1])


def Z9():
    ks = CB.KSCHED
    check("Z9 kappa schedule %s: kappa >= 1, contiguous on [2, 13/4], kappa = 1 on [2, P_K = 27/10]"
          % [(str(a), str(b), str(k)) for (a, b, k) in ks],
          ks[0][0] == 2 and ks[-1][1] == CB.P_A and all(ks[i][1] == ks[i + 1][0] for i in range(len(ks) - 1))
          and all(k >= 1 for (_, _, k) in ks) and ks[0][1] == CB.P_K and ks[0][2] == 1)


def Z78(pool, sample):
    js = load_json("lemmaBC.json")
    check("Z7 Lemma B/C parameters (P_A = 13/4, P_K = 27/10, X_STRIP = 3/5, S_MAX = 10000) match the code",
          (_fr(js["P_A"]), _fr(js["P_K"]), _fr(js["X_STRIP"]), _fr(js["S_MAX"])) == (CB.P_A, CB.P_K, CB.X_STRIP, CB.S_MAX)
          and [[_fr(u) for u in k] for k in js["KSCHED"]] == [list(k) for k in CB.KSCHED])
    PA = CB.P_A
    recC = [(b["kind"], _fr(b["x1"][0]), _fr(b["x1"][1]), _fr(b["p"][0]), _fr(b["p"][1])) for b in js["lemmaC"]]
    recB = [(_fr(b["x1"][0]), _fr(b["x1"][1]), _fr(b["p"][0]), _fr(b["p"][1])) for b in js["lemmaB"]]

    def inside(b):
        return Fr(1, 2) <= b[0] and b[1] <= 1 and 2 <= b[2] and b[3] <= PA
    region = Fr(1, 2) * (PA - 2)
    kinds_ok = all((k == "C2" and x1lo >= CB.X_STRIP) or (k in ("C1a", "C1b") and x1hi <= CB.X_STRIP)
                   for (k, x1lo, x1hi, _, _) in recC)
    c1a_ok = all(phi <= CB.P_K for (k, _, _, _, phi) in recC if k == "C1a")
    check("Z7 Lemma C boxes (%d) tile [1/2,1] x [2,13/4] in (x1, p); C2 on x1 >= 3/5, strips below;"
          " C1a (convexity, kappa = 1) only for p <= 27/10" % len(recC),
          tiles([r[1:] for r in recC], region, inside) and kinds_ok and c1a_ok)
    check("Z8 Lemma B boxes (%d) tile [1/2,1] x [2,13/4] in (x1, p)" % len(recB), tiles(recB, region, inside))
    todo = recC[::sample]
    res = pool.map(_C_work, todo, chunksize=2)
    mn = min(r[1] for r in res)
    check("Z7 Lemma C: %d/%d boxes re-verified, min normalised margin %s" % (len(todo), len(recC), dec(mn, 10)),
          all(r[0] for r in res) and mn > 0)
    todo = recB[::sample]
    res = pool.map(_B_work, todo, chunksize=1)
    mx = max(r[1] for r in res)
    check("Z8 Lemma B: %d/%d boxes re-verified, R(s) <= kappa c for all s >= -b^2, worst ratio %s"
          % (len(todo), len(recB), dec(mx, 6)), all(r[0] for r in res) and mx < 1)


# ------------------------------------------------------------------ (Z11) Corollary 1.3 (cor:p2) ratios

def _ratio_B(P):
    """c*_p / c_{p,2} = B / c_{p,2} with B = (m-1) Btil, c_{p,2} = m^2 (m-1)^2 / 8, m = p/2."""
    import physical as Ph
    M = P / 2
    return 8 * Ph.Btil(M) / (M * M * (M - 1))


def _ratio_G(P):
    """G / c_{p,2} = 2 Gamma(1+m) / (m (m-1)),  G = (m-1) m Gamma(1+m) / 4."""
    M = P / 2
    return 2 * (1 + M).gamma() / (M * (M - 1))


def Z11():
    """Corollary 1.3 (cor:p2): certified enclosures of c*_p / c_{p,2} at p* and on an explicit grid."""
    lo, hi = Fr(2446792113, 10 ** 9), Fr(2446792114, 10 ** 9)
    Pb = E.A(lo).union(E.A(hi))
    rG, rB = _ratio_G(Pb), _ratio_B(Pb)
    a, b = Fr(81675, 10000), Fr(81676, 10000)
    check("Z11 Cor 1.3: c*_p/c_p2 at p* in [%s, %s]: G-form [%s, %s], B-form [%s, %s] (p* bracket ball)"
          % (dec(a, 4), dec(b, 4), dec(E.frac_lower(rG), 7), dec(E.frac_upper(rG), 7),
             dec(E.frac_lower(rB), 7), dec(E.frac_upper(rB), 7)),
          E.A(a) < rG and rG < E.A(b) and E.A(a) < rB and rB < E.A(b))
    # explicit grid: c* = B below p*, c* = G above p* (Theorem 1.2(c))
    grid = [(Fr(21, 10), "B"), (Fr(11, 5), "B"), (Fr(23, 10), "B"), (Fr(12, 5), "B"),
            (Fr(5, 2), "G"), (Fr(3), "G"), (Fr(7, 2), "G"), (Fr(4), "G")]
    encl = [(p, _ratio_B(E.A(p)) if w == "B" else _ratio_G(E.A(p))) for (p, w) in grid]
    sep = all(encl[i][1] > encl[i + 1][1] for i in range(len(encl) - 1))
    check("Z11 Cor 1.3 grid values c*_p/c_p2: %s; strictly decreasing along the grid, = 2 at p = 4"
          % ", ".join("p=%s: %s" % (p, dec(E.frac_lower(r), 4)) for (p, r) in encl),
          sep and encl[-1][1].contains(2) and encl[-1][1].rad() == 0)
    # monotonicity on [p*, 4]: d/dm log(2 Gamma(1+m)/(m(m-1))) = psi(1+m) - 1/m - 1/(m-1)
    # <= psi(3) - 1/2 - 1 < 0 for 1 < m <= 2, since psi increases and psi(3) = 3/2 - gamma < 1
    psi3 = E.A(3).digamma()
    check("Z11 Cor 1.3: psi(3) = 3/2 - gamma < 1 (G/c_p2 decreasing on [p*, 4])", psi3 < 1)


# ------------------------------------------------------------------ (Z10) exact algebra

def gauss_mul(u, v):
    return (u[0] * v[0] - u[1] * v[1], u[0] * v[1] + u[1] * v[0])


ROOTS4 = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def steinhaus_moment4(a):
    """E|sum a_j xi_j|^4 exactly, xi_j uniform on {1, i, -1, -i} (moments of order <= 4 of a
    uniform fourth root of unity agree with those of the Steinhaus variable)."""
    tot = Fr(0)
    n = len(a)
    for w in itertools.product(ROOTS4, repeat=n):
        re = sum(Fr(a[j]) * w[j][0] for j in range(n))
        im = sum(Fr(a[j]) * w[j][1] for j in range(n))
        tot += (re * re + im * im) ** 2
    return tot / 4 ** n


def Z10():
    vecs = [[Fr(1), Fr(2)], [Fr(1), Fr(1), Fr(1)], [Fr(3), Fr(-1), Fr(2), Fr(5)], [Fr(1, 2), Fr(1, 3), Fr(1, 5), Fr(1, 7), Fr(1)]]
    ok = all(steinhaus_moment4(a) == 2 * sum(x * x for x in a) ** 2 - sum(x ** 4 for x in a) for a in vecs)
    check("Z10 E|sum a_j xi_j|^4 = 2 (sum a_j^2)^2 - sum a_j^4 (exact, 4 vectors)", ok)
    # E|R|^2 = b^2, Var |R|^2 = b^4 - sum a_j^4
    ok = True
    for a in vecs:
        b2 = sum(x * x for x in a)
        ok = ok and steinhaus_moment4(a) - b2 ** 2 == b2 ** 2 - sum(x ** 4 for x in a)
    check("Z10 Var(|R|^2) = b^4 - sum_{j>=2} a_j^4 for R = sum_{j>=2} a_j xi_j", ok)
    # two-term even moment E|a xi1 + b xi2|^{2m} = sum_k C(m,k)^2 a^{2(m-k)} b^{2k}, m = 2
    ok = all(steinhaus_moment4([x, y]) == sum(Fr(binom(2, k) ** 2) * x ** (4 - 2 * k) * y ** (2 * k) for k in range(3))
             for (x, y) in [(Fr(1), Fr(2)), (Fr(2, 3), Fr(5, 7))])
    check("Z10 E|a xi1 + b xi2|^4 = a^4 + 4 a^2 b^2 + b^4 (2F1(-2,-2;1;z) closed form)", ok)
    # p = 4: B = 2(Gamma(3) - 2^{-2} Gamma(5)/Gamma(3)^2) = 1, G = Gamma(3) 4 2/16 = 1, JTT = 16*4/128
    B4 = 2 * (Fr(2) - Fr(1, 4) * Fr(24) / Fr(4))
    G4 = Fr(2) * 4 * 2 / 16
    check("Z10 B(4) = G(4) = 1 = sum-a^4 coefficient of E|S|^4, JTT c_{4,2} = 1/2 < 1",
          B4 == 1 and G4 == 1 and Fr(16 * 4, 128) == Fr(1, 2))
    # two-term vector: sum a^4 = 1/2 so deficit = B/2 exactly
    check("Z10 two-term vector (1/sqrt2, 1/sqrt2): sum a^4 = 1/2, hence c*_p <= B(p)",
          Fr(1, 2) ** 2 + Fr(1, 2) ** 2 == Fr(1, 2))


def binom(n, k):
    r = 1
    for i in range(k):
        r = r * (n - i) // (i + 1)
    return r


# ------------------------------------------------------------------ AST audit

def ast_audit():
    nf = ncall = nmath = 0
    for fn in RIGOROUS:
        with open(os.path.join(HERE, fn), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                nf += 1
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
                ncall += 1
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                if any(n in ("math", "numpy", "cmath", "mpmath", "scipy", "random") for n in names):
                    nmath += 1
    return (nf, ncall, nmath)


def guard_audit():
    """Every geometric tail is routed through engine.geometric_tail (asserting |y| < 1 and
    r = max(Fraction(1), ...) |y|); check the guard source and that it rejects |y| >= 1."""
    with open(os.path.join(HERE, "engine.py"), encoding="utf-8") as fh:
        src = fh.read()
    ok = "assert abs(y) < 1" in src and "r = max(Fr(1), Fr(1)) * abs(y)" in src
    for bad in (Fr(1), Fr(-1), Fr(3, 2)):
        try:
            E.geometric_tail(bad, 0)
            ok = False
        except AssertionError:
            pass
    ok = ok and E.geometric_tail(Fr(1, 2), 3) == Fr(1, 4)
    return ok


def main():
    nproc = 8
    sample = 1
    args = sys.argv[1:]
    if "--nproc" in args:
        nproc = int(args[args.index("--nproc") + 1])
    if "--sample" in args:
        sample = int(args[args.index("--sample") + 1])
    check("G0 geometric-tail guard: |y| < 1 asserted, r = max(1, .)|y|, rejects |y| >= 1", guard_audit())
    Z1()
    Z2()
    Z3()
    sx = Z4()
    th = Z5()
    with open(os.path.join(ROOT, "certs", "scalars.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(smallx=[[str(a), str(b), str(m)] for (a, b, m) in sx],
                       threshold=[[k, str(a), str(b), str(v)] for (k, a, b, v) in th]), fh, indent=0)
        fh.write("\n")
    Z9()
    Z10()
    Z11()
    with Pool(nproc) as pool:
        Z6(pool, sample)
        Z78(pool, sample)
    a = ast_audit()
    print("AST %s" % (a,))
    if a != (0, 0, 0):
        raise SystemExit("AST audit failed")
    print("ALL_PASS (%d checks%s)" % (len(RESULTS), "" if sample == 1 else ", sample 1/%d" % sample))


if __name__ == "__main__":
    main()
