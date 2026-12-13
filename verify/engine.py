"""YM-282 rigorous engine: Arb (python-flint) ball arithmetic, exact Fractions.

No floating point literal is used anywhere; all constants are Fractions or decimal
strings parsed by Arb.  Every enclosure returned is rigorous (ball arithmetic plus the
rigorous adaptive Gauss-Legendre integrator acb.integral of Arb/FLINT).
"""
from fractions import Fraction as Fr
from flint import arb, acb, ctx

ctx.prec = 96


def geometric_tail(y, m):
    """Upper bound for sum_{k>=m} |y|^k with the mandatory guard (y a Fraction)."""
    y = Fr(y)
    assert abs(y) < 1
    r = max(Fr(1), Fr(1)) * abs(y)
    assert r < 1
    return r ** m / (1 - r)


def A(q):
    """Exact Fraction -> arb."""
    q = Fr(q)
    return arb(q.numerator) / q.denominator


def C(q):
    return acb(A(q))


# ---------------------------------------------------------------- Rayleigh sums

def rayleigh(M):
    """sigma_m = sum_k j_{0,k}^{-2m} for m = 1..M, exact rationals, from
    log J0(sqrt v) = - sum_m sigma_m v^m / m and J0(sqrt v) = sum_n (-v/4)^n/(n!)^2."""
    c = [Fr(1)]
    f = 1
    for n in range(1, M + 1):
        f *= n
        c.append(Fr((-1) ** n, 4 ** n * f * f))
    lg = [Fr(0)] * (M + 1)
    for n in range(1, M + 1):
        s = c[n] - sum(Fr(k, n) * lg[k] * c[n - k] for k in range(1, n))
        lg[n] = s
    return [None] + [-m * lg[m] for m in range(1, M + 1)]


MR = 40
SIG = rayleigh(MR)
assert SIG[1] == Fr(1, 4) and SIG[2] == Fr(1, 32) and SIG[3] == Fr(1, 192)
J1SQ_LO = Fr(144, 25)         # j_{0,1}^2 > 5.76 (J0 > 0 on [0, 12/5]), certified in constants.py
BETA = Fr(81, 200)            # sup_{u >= 12/5} |J0(u)| <= 0.405, certified in constants.py


def _series_tail_bound(u2_abs_up, m0):
    """Bound for sum_{m>=m0} sigma_m w^m / m with |w| <= u2_abs_up (Fraction), using
    sigma_{m+1} <= sigma_m / j01^2 (geometric guard)."""
    y = Fr(u2_abs_up) / J1SQ_LO
    return SIG[m0] * Fr(u2_abs_up) ** m0 / m0 * geometric_tail(y, 0)


def frac_upper(r):
    """Exact Fraction >= arb r (r real)."""
    u = r.upper()
    man, exp = u.man_exp()
    man = int(man); exp = int(exp)
    return Fr(man) * (Fr(2) ** exp) if exp >= 0 else Fr(man, 2 ** (-exp))


def frac_lower(r):
    u = r.lower()
    man, exp = u.man_exp()
    man = int(man); exp = int(exp)
    return Fr(man) * (Fr(2) ** exp) if exp >= 0 else Fr(man, 2 ** (-exp))


def ball(lo, hi):
    """arb ball containing the closed interval [lo, hi] (Fractions)."""
    return A(lo).union(A(hi))


def cball(lo, hi):
    return acb(ball(lo, hi))


def err_acb(r):
    """acb ball centred at 0 of radius r (Fraction) in both real and imaginary parts."""
    e = arb(0).union(A(r)).union(A(-r))
    return acb(e, e)


def err_arb(r):
    return arb(0).union(A(r)).union(A(-r))


FACT = [1]
for _n in range(1, 80):
    FACT.append(FACT[-1] * _n)


def psi2(E, N=30):
    """psi2(E) = sum_{n>=0} (-E)^n/(n+2)!  (= (e^{-E}-1+E)/E^2), with rigorous tail."""
    if E.abs_upper() > arb(1) / 4:
        return ((-E).exp() - 1 + E) / (E * E)
    s = acb(0)
    pw = acb(1)
    for n in range(N):
        s += pw / FACT[n + 2]
        pw = pw * (-E)
    eb = frac_upper(E.abs_upper())
    return s + err_acb(eb ** N / FACT[N + 2] * geometric_tail(eb, 0))


def rseries(X, z2, shift, M=MR - 1):
    """sum_{m>=shift} sigma_m X^{m-2} z2^{m-shift} / m, (z2 = z^2), with rigorous tail."""
    w = X * z2
    s = acb(0)
    for m in range(M, shift - 1, -1):          # Horner in w, then fix powers
        s = s * w + C(SIG[m] / m)
    # s = sum_{m=shift}^{M} sigma_m/m w^{m-shift}; multiply by X^{shift-2}
    s = s * X ** (shift - 2) if shift >= 2 else s
    wb = frac_upper(w.abs_upper())
    xb = frac_upper(X.abs_upper())
    if wb >= J1SQ_LO * Fr(9, 10):
        return None
    tail = SIG[M + 1] / (M + 1) * wb ** (M + 1 - shift) * xb ** (shift - 2) \
        * geometric_tail(wb / J1SQ_LO, 0)
    return s + err_acb(tail)


# ---------------------------------------------------------------- Bessel balls

def _rad_acb(u):
    return frac_upper(u.real.rad()) + frac_upper(u.imag.rad())


def J0b(u):
    """J0 on an acb ball by the mean value theorem: |J0'| = |J1| <= e^{|Im z|}."""
    m = acb(u.real.mid(), u.imag.mid())
    r = _rad_acb(u)
    if r == 0:
        return m.bessel_j(0)
    eb = frac_upper((abs(u.imag).upper()).exp())
    return m.bessel_j(0) + err_acb(r * eb)


def J1b(u):
    """J1 on an acb ball: |J1'| = |J0 - J2|/2 <= e^{|Im z|}."""
    m = acb(u.real.mid(), u.imag.mid())
    r = _rad_acb(u)
    if r == 0:
        return m.bessel_j(1)
    eb = frac_upper((abs(u.imag).upper()).exp())
    return m.bessel_j(1) + err_acb(r * eb)


# ---------------------------------------------------------------- Lemma A kernel

def kern_series(z, X, P):
    """[(k - J0(sqrt(X) z)^{1/X})/X - W_G] z^{-P-1} via Rayleigh series (|sqrt X z| < j01)."""
    z2 = z * z
    k = (-z2 / 4).exp()
    e2 = rseries(X, z2, 2)
    e3 = rseries(X, z2, 3)
    if e2 is None or e3 is None:
        return acb('nan')
    E = X * z2 * z2 * e2
    br = k * (z2 ** 3 * e3 - X * z2 ** 4 * e2 * e2 * psi2(E))
    return br * (-(P + 1) * z.log()).exp()


def kern_direct(z, X, P, sgn, analytic):
    z2 = z * z
    k = (-z2 / 4).exp()
    J = J0b(X.sqrt() * z) * sgn
    if analytic:
        if not (J.real > 0):
            return acb('nan')
        F = (J.log() / X).exp()
    else:
        if J.real > 0:
            F = (J.log() / X).exp()
        else:
            Mu = J.abs_upper()
            if not Mu.is_finite():
                return acb('nan')
            Xr = X.real
            if Mu <= 1:
                Fu = (Mu.log() / Xr.upper()).exp() if Mu > 0 else arb(0)
            else:
                Fu = (Mu.log() / Xr.lower()).exp()
            F = acb(arb(0).union(Fu.upper()))
    br = (k - F) / X - z2 * z2 * k / 64
    return br * (-(P + 1) * z.log()).exp()


def kern_small_cell(tlo, thi, X, P):
    """Enclosure of int_{tlo}^{thi} kernel dt for 0 <= tlo < thi small: kernel = G6(t) t^{5-p},
    G6 = k [e3 - x t^2 e2^2 psi2(E)] enclosed on the whole cell (real arithmetic)."""
    t = cball(tlo, thi)
    z2 = t * t
    k = (-z2 / 4).exp()
    e2 = rseries(X, z2, 2)
    e3 = rseries(X, z2, 3)
    E = X * z2 * z2 * e2
    G6 = k * (e3 - X * z2 * e2 * e2 * psi2(E))
    Pr = P.real
    wint = (A(thi) ** (6 - Pr) - (A(tlo) ** (6 - Pr) if tlo > 0 else arb(0))) / (6 - Pr)
    return G6.real * wint


J0ZEROS = None


def j0zeros(n):
    """Thin approximations of the first n zeros of J0 (only used as split points)."""
    global J0ZEROS
    if J0ZEROS is None or len(J0ZEROS) < n:
        zs = []
        for k in range(1, n + 1):
            # McMahon start + Newton in arb (split points need not be exact)
            g = arb(k * 4 - 1) * arb.pi() / 4
            for _ in range(30):
                g = (g + g.bessel_j(0) / g.bessel_j(1)).mid()
            zs.append(g.mid())
        J0ZEROS = zs
    return J0ZEROS[:n]


def integrate(f, a, b, tol):
    return acb.integral(f, a, b, abs_tol=tol, rel_tol=tol, eval_limit=200000, depth_limit=60)


def lemmaA_I(xlo, xhi, plo, phi, T_u=Fr(60), tol=None, t0=Fr(1, 2), ncell=5, ua=Fr(3, 2)):
    """Rigorous enclosure (arb) of I(x,p) for all x in [xlo,xhi], p in [plo,phi]."""
    X = cball(xlo, xhi)
    P = cball(plo, phi)
    if tol is None:
        tol = arb(2) ** -34
    tot = arb(0)
    # region 0: [0, t0] in cells
    for i in range(ncell):
        tot += kern_small_cell(t0 * i / ncell, t0 * (i + 1) / ncell, X, P)
    xm = A((xlo + xhi) / 2)
    sx = xm.sqrt()
    ta = A(ua) / sx
    tot += integrate(lambda z, an: kern_series(z, X, P), A(t0), ta, tol).real
    zs = [zz / sx for zz in j0zeros(int(T_u / 3) + 3)]
    T = A(T_u) / sx
    pts = [ta] + [zz for zz in zs if zz < T] + [T]
    for i in range(len(pts) - 1):
        sgn = 1 if i % 2 == 0 else -1
        tot += integrate(lambda z, an, s=sgn: kern_direct(z, X, P, s, an), pts[i], pts[i + 1], tol).real
    # tail t >= T:  |kernel| <= (k/x + W_G + Amp^{1/(2x)}/x) t^{-p-1}
    u = A(T_u)
    Amp = u.bessel_j(0) ** 2 + u.bessel_j(1) ** 2
    Xr = X.real
    Pr = P.real
    Tlo = A(T_u) / ball(xhi, xhi).sqrt()   # T >= T_u/sqrt(xhi)
    kT = (-Tlo * Tlo / 4).exp()
    bnd = (kT / Xr + Tlo ** 4 * kT / 64 + (Amp.log() / (2 * Xr)).exp() / Xr) * Tlo ** (-Pr) / Pr
    tot += err_arb(frac_upper(bnd.abs_upper()))
    return tot


# ---------------------------------------------------------------- Lemma A in the s variable
# I(x,p) = x^{p/2} Jf(1/x,p),  Jf(y,p) = int_0^inf g(s;y) s^{-p-1} ds,
# g(s;y) = y (e^{-y s^2/4} - |J0(s)|^y) - y^2 s^4 e^{-y s^2/4}/64.
# For s < j01 see below.
#   R(s) = -log J0(s) - s^2/4 = sum_{m>=2} sigma_m s^{2m}/m,  R3 = R - s^4/64.
#   (g = y^2 e^{-y s^2/4} [R3 - y R^2 psi2(y R)].)

def Rser(z2, m0, M=MR - 1):
    """sum_{m>=m0} sigma_m/m z2^{m-m0} (rigorous tail), z2 = s^2 (acb)."""
    s = acb(0)
    for m in range(M, m0 - 1, -1):
        s = s * z2 + C(SIG[m] / m)
    wb = frac_upper(z2.abs_upper())
    if wb >= J1SQ_LO * Fr(9, 10):
        return None
    tail = SIG[M + 1] / (M + 1) * wb ** (M + 1 - m0) * geometric_tail(wb / J1SQ_LO, 0)
    return s + err_acb(tail)


def g_series_over_s6(z, Y):
    """g(s;y)/s^6 for |s|^2 < 0.9 j01^2."""
    z2 = z * z
    r2 = Rser(z2, 2)       # R/s^4
    r3 = Rser(z2, 3)       # R3/s^6
    if r2 is None or r3 is None:
        return None
    Rv = r2 * z2 * z2
    return Y * Y * (-Y * z2 / 4).exp() * (r3 - Y * z2 * r2 * r2 * psi2(Y * Rv))


def gs_series(z, Y, P):
    v = g_series_over_s6(z, Y)
    if v is None:
        return acb('nan')
    return v * ((5 - P) * z.log()).exp()


def gs_direct(z, Y, P, sgn, analytic):
    z2 = z * z
    e = (-Y * z2 / 4).exp()
    J = J0b(z) * sgn
    if analytic:
        if not (J.real > 0):
            return acb('nan')
        F = (Y * J.log()).exp()
    else:
        if J.real > 0:
            F = (Y * J.log()).exp()
        else:
            Mu = J.abs_upper()
            if not Mu.is_finite():
                return acb('nan')
            Yr = Y.real
            if Mu <= 1:
                Fu = (Yr.lower() * Mu.log()).exp() if Mu > 0 else arb(0)
            else:
                Fu = (Yr.upper() * Mu.log()).exp()
            F = acb(arb(0).union(Fu.upper()))
    g = Y * (e - F) - Y * Y * z2 * z2 * e / 64
    return g * (-(P + 1) * z.log()).exp()


def gs_cell0(slo, shi, Y, P):
    s = cball(slo, shi)
    v = g_series_over_s6(s, Y)
    Pr = P.real
    wint = (A(shi) ** (6 - Pr) - (A(slo) ** (6 - Pr) if slo > 0 else arb(0))) / (6 - Pr)
    return v.real * wint


def Jf(ylo, yhi, P, S_u=Fr(100), tol=None, s0=Fr(1, 4), ncell=5, sa=Fr(3, 2), logpow=0):
    """Enclosure of Jf(y,p) for y in [ylo,yhi] and p in the acb ball P (multiplying the
    integrand by (-log s)^logpow gives the p-derivatives)."""
    Y = cball(ylo, yhi)
    if tol is None:
        tol = arb(2) ** -30
    tot = arb(0)
    assert logpow == 0
    for i in range(ncell):
        tot += gs_cell0(s0 * i / ncell, s0 * (i + 1) / ncell, Y, P)
    tot += integrate(lambda z, an: gs_series(z, Y, P), A(s0), A(sa), tol).real
    zs = j0zeros(int(S_u / 3) + 3)
    pts = [A(sa)] + [zz for zz in zs if zz < A(S_u)] + [A(S_u)]
    for i in range(len(pts) - 1):
        sgn = 1 if i % 2 == 0 else -1
        tot += integrate(lambda z, an, s=sgn: gs_direct(z, Y, P, s, an), pts[i], pts[i + 1], tol).real
    S = A(S_u)
    Amp = S.bessel_j(0) ** 2 + S.bessel_j(1) ** 2
    Yr = Y.real
    Pr = P.real
    eS = (-Yr.lower() * S * S / 4).exp()
    bnd = (Yr * eS * (1 + Yr * S ** 4 / 64) + Yr * (Yr.lower() * Amp.log() / 2).exp()) * S ** (-Pr) / Pr
    tot += err_arb(frac_upper(bnd.abs_upper()))
    return tot


def lemmaA_I_s(xlo, xhi, plo, phi, **kw):
    P = cball(plo, phi)
    Xb = ball(xlo, xhi)
    return Xb ** (P.real / 2) * Jf(1 / Fr(xhi), 1 / Fr(xlo), P, **kw)


# ---------------------------------------------------------------- y-derivatives (Taylor models)

def psi2d(Z, k, N=40):
    """k-th derivative of psi2(z) = sum_n (-z)^n/(n+2)!, k = 0,1,2, rigorous tail; |Z| < 4."""
    s = acb(0)
    for n in range(N, k - 1, -1):
        c = Fr((-1) ** n * (FACT[n] // FACT[n - k]), FACT[n + 2])
        s = s * Z + C(c)
    zb = frac_upper(Z.abs_upper())
    if zb >= 4:
        return None
    # |term_n| <= n^k zb^{n-k}/(n+2)!; ratio for n >= N+1 bounded by zb*(1+1/N)^k/(N+3) < 1
    r = zb * Fr(N + 1, N) ** k / (N + 3)
    t0 = Fr((N + 1) ** k) * zb ** (N + 1 - k) / FACT[N + 3]
    return s + err_acb(t0 * geometric_tail(r, 0))


def gy_series6(z, Y, k):
    """d^k/dy^k g(s;y) / s^6 for |s|^2 < 0.9 j01^2 (k = 0,1,2)."""
    z2 = z * z
    r2 = Rser(z2, 2)
    r3 = Rser(z2, 3)
    if r2 is None or r3 is None:
        return None
    a = z2 / 4
    Rv = r2 * z2 * z2
    Zv = Y * Rv
    p0 = psi2d(Zv, 0)
    p1 = psi2d(Zv, 1) if k >= 1 else None
    p2 = psi2d(Zv, 2) if k >= 2 else None
    if p0 is None or (k >= 1 and p1 is None) or (k >= 2 and p2 is None):
        return None
    e = (-Y * a).exp()
    s2 = z2
    q = r3 - Y * s2 * r2 * r2 * p0
    h = Y * Y * e
    if k == 0:
        return h * q
    s6 = s2 * s2 * s2
    q1 = -(s2 * r2 * r2 * p0 + Y * s6 * r2 ** 3 * p1)
    h1 = (2 * Y - a * Y * Y) * e
    if k == 1:
        return h1 * q + h * q1
    q2 = -(2 * s6 * r2 ** 3 * p1 + Y * s6 * s2 * s2 * r2 ** 4 * p2)
    h2 = (2 - 4 * a * Y + a * a * Y * Y) * e
    return h2 * q + 2 * h1 * q1 + h * q2


def peak_bound(Mu, yl, j):
    """Upper enclosure of sup_{0 < u <= Mu} u^yl (-log u)^j  (0 < Mu <= 1, yl > 0, j = 1, 2)."""
    cap = (-arb(j) / yl).exp()
    u = Mu if Mu < cap else cap
    if not (u > 0):
        u = cap
    return (yl * u.log()).exp() * (-u.log()) ** j


def gy_direct(z, Y, k, sgn, analytic):
    """d^k/dy^k g(s;y) in the direct form, branch-aware near zeros of J0."""
    z2 = z * z
    a = z2 / 4
    b = z2 * z2 / 64
    e = (-Y * a).exp()
    J = J0b(z) * sgn
    ok = J.real > 0
    if analytic and not ok:
        return acb('nan')
    if ok:
        L = J.log()
        F = (Y * L).exp()
        if k == 0:
            FL = F
        elif k == 1:
            FL = F * (1 + Y * L)
        else:
            FL = F * (2 * L + Y * L * L)
    else:
        # real fallback: |J| <= Mu, bound |F L^j| crudely: |J|^y |log|J||^j <= sup_{u<=Mu} u^y |log u|^j
        Mu = J.abs_upper()
        if not Mu.is_finite() or Mu > 1:
            return acb('nan')
        yl = Y.real.lower()
        yh = Y.real.upper()
        if k == 0:
            B = (yl * Mu.log()).exp() if Mu > 0 else arb(0)
        else:
            # Since 0 < u <= Mu <= 1 and y >= yl:  u^y |log u|^j <= u^yl |log u|^j, and
            # u -> u^yl (-log u)^j increases on (0, e^{-j/yl}] and decreases afterwards, so
            # sup_{0<u<=Mu} = value at min(Mu, e^{-j/yl})  (YM-282 review UMO-1: the peak is at
            # e^{-j/yl}, NOT e^{-j/yh}).  If the comparison is undecided we take the global peak.
            Bm = (yl * Mu.log()).exp() if Mu > 0 else arb(0)
            # k==1: |F(1+yL)| <= F + y F|L| ; k==2: |F(2L + y L^2)| <= 2 F|L| + y F L^2
            FL1 = peak_bound(Mu, yl, 1)
            FL2 = peak_bound(Mu, yl, 2)
            if k == 1:
                B = Bm + yh * FL1
            else:
                B = 2 * FL1 + yh * FL2
        Bu = B.upper()
        FL = acb(arb(0).union(Bu).union(-Bu))
    if k == 0:
        return Y * e - Y * F - Y * Y * b * e if ok else Y * e - Y * FL - Y * Y * b * e
    if k == 1:
        return e * (1 - Y * a) - FL - b * e * (2 * Y - Y * Y * a)
    return e * (-2 * a + Y * a * a) - FL - b * e * (2 - 4 * Y * a + Y * Y * a * a)


def wfac(z, P, j):
    w = (-(P + 1) * z.log()).exp()
    if j == 0:
        return w
    lg = -z.log()
    return w * lg ** j


def Jfd(Y, P, k, j, S_u=Fr(100), tol=None, s0=Fr(1, 4), ncell=5, sa=Fr(3, 2)):
    """Enclosure of d^k/dy^k d^j/dp^j Jf over the balls Y (acb) and P (acb)."""
    if tol is None:
        tol = arb(2) ** -30
    tot = arb(0)
    Pr = P.real
    for i in range(ncell):
        slo, shi = s0 * i / ncell, s0 * (i + 1) / ncell
        s = cball(slo, shi)
        v = gy_series6(s, Y, k).real
        if j == 0:
            wint = (A(shi) ** (6 - Pr) - (A(slo) ** (6 - Pr) if slo > 0 else arb(0))) / (6 - Pr)
        else:
            # int s^{5-p} |log s|^j over the cell, bounded by |log slo_eff|^j * int s^{5-p}
            lo_eff = A(slo) if slo > 0 else arb(0)
            wint0 = (A(shi) ** (6 - Pr) - (A(slo) ** (6 - Pr) if slo > 0 else arb(0))) / (6 - Pr)
            # int_0^c s^{m-1} |log s|^j ds = c^m sum ... use exact formula for j<=2 on [0,c]
            m = 6 - Pr
            def F_(c):
                if c == 0:
                    return arb(0)
                L = -A(c).log()
                if j == 1:
                    return A(c) ** m * (L / m + 1 / (m * m))
                return A(c) ** m * (L * L / m + 2 * L / (m * m) + 2 / (m ** 3))
            wint = F_(shi) - F_(slo)
            wint = wint * (1 if j % 2 == 0 else 1)
        sign = 1
        tot += v * wint * sign
    tot += integrate(lambda z, an: _wrap(gy_series6(z, Y, k), z, P, j, six=True), A(s0), A(sa), tol).real
    zs = j0zeros(int(S_u / 3) + 3)
    pts = [A(sa)] + [zz for zz in zs if zz < A(S_u)] + [A(S_u)]
    for i in range(len(pts) - 1):
        sgn = 1 if i % 2 == 0 else -1
        tot += integrate(lambda z, an, s=sgn: _wrapd(gy_direct(z, Y, k, s, an), z, P, j),
                         pts[i], pts[i + 1], tol).real
    # tail s >= S: |d^k g| <= poly(y,s) e^{-y s^2/4} + |F L^k|-type term, crude
    S = A(S_u)
    Amp = S.bessel_j(0) ** 2 + S.bessel_j(1) ** 2       # |J0(s)| <= sqrt(Amp) for s >= S
    Yr = Y.real
    yh = Yr.upper()
    yl = Yr.lower()
    lA = -Amp.log() / 2                                  # |log|J0|| >= lA, F|L|^i <= ...
    Fm = (-yl * lA).exp()
    # |F L^i| for |J0| <= sqrt(Amp): sup_{u <= sqrt(Amp)} u^y |log u|^i  -> attained where?
    # for y >= 1 and sqrt(Amp) < e^{-2}, u^y|log u|^i is increasing up to sqrt(Amp) only if
    # sqrt(Amp) <= e^{-i/y}; true since sqrt(Amp) < 0.1 < e^{-2}.  But |log u| is unbounded as
    # u -> 0 while u^y -> 0, so sup is at u = sqrt(Amp).
    FLb = [Fm, Fm * (1 + yh * lA), Fm * (2 * lA + yh * lA * lA)][k]
    eS = (-yl * S * S / 4).exp()
    pol = [yh * (1 + yh * S ** 4 / 64), (1 + yh * S * S / 4) * (1 + S ** 4 / 64 * 2 * yh * (1 + yh)),
           (S * S + yh * S ** 4) * (1 + S ** 4 / 64 * 3 * (1 + yh) ** 2)][k]
    gb = pol * eS + (yh if k == 0 else 1) * FLb
    lgS = S.log()
    # int_S^inf s^{-p-1} (log s)^j ds <= S^{-p} (log S + 1/p)^j * j!/p  (crude, valid for log S>=1)
    pl = Pr.lower()
    wtail = S ** (-pl) / pl * [1, lgS + 1 / pl, 2 * (lgS + 1 / pl) ** 2][j]
    tot += err_arb(frac_upper((gb * wtail).abs_upper()))
    return tot


def _wrap(v, z, P, j, six=False):
    if v is None:
        return acb('nan')
    w = ((5 - P) * z.log()).exp()
    if j:
        w = w * (-z.log()) ** j
    return v * w


def _wrapd(v, z, P, j):
    return v * wfac(z, P, j)
