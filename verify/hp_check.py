"""YM-282 layer (b): independent 50-digit mpmath cross-checks (floating point allowed here)."""
import sys
import mpmath as mp

mp.mp.dps = 50
OK = []


def chk(name, cond):
    OK.append(bool(cond))
    print(("HP_PASS " if cond else "HP_FAIL ") + name, flush=True)


def mu(p):
    return mp.gamma(1 + p / 2)


def Phi(a2, s, p):
    """E|a + sqrt(s) xi|^p, xi uniform on the circle."""
    m = p / 2
    if s <= a2:
        return a2 ** m * mp.hyp2f1(-m, -m, 1, s / a2)
    return s ** m * mp.hyp2f1(-m, -m, 1, a2 / s)


def B(p):
    return 2 * (mu(p) - Phi(mp.mpf(1) / 2, mp.mpf(1) / 2, p))


def G(p):
    return mu(p) * p * (p - 2) / 16


def Kp(p):
    return 2 ** (p + 1) * mp.gamma(1 + p / 2) / mp.gamma(-p / 2)


SIGMA = None


def sigmas(M=30):
    """Rayleigh sums from the exact log-series of J0(sqrt v)."""
    global SIGMA
    if SIGMA is None:
        c = [mp.mpf(1)] + [mp.mpf(-1) ** n / (4 ** n * mp.factorial(n) ** 2) for n in range(1, M + 1)]
        lg = [mp.mpf(0)] * (M + 1)
        for n in range(1, M + 1):
            lg[n] = c[n] - mp.fsum(mp.mpf(k) / n * lg[k] * c[n - k] for k in range(1, n))
        SIGMA = [None] + [-m * lg[m] for m in range(1, M + 1)]
    return SIGMA


def Eexcess(us):
    """sum_j sum_{m>=2} sigma_m u_j^{2m}/m  (= -sum log J0(u_j) - sum u_j^2/4), all u_j < 2."""
    sg = sigmas()
    return mp.fsum(sg[m] * u ** (2 * m) / m for u in us for m in range(2, 31))


def deficit_kernel(t, coeffs):
    """e^{-t^2/4} - prod_j J0(a_j t)  (sum a_j^2 = 1), cancellation-free for small t."""
    us = [a * t for a in coeffs]
    if max(us) < 1:
        return mp.exp(-t * t / 4) * (-mp.expm1(-Eexcess(us)))
    return mp.exp(-t * t / 4) - mp.fprod(mp.besselj(0, u) for u in us)


def deficit(coeffs, p, T=80):
    f = lambda t: deficit_kernel(t, coeffs) * t ** (-p - 1)
    pts = [0, mp.mpf(1) / 2] + list(range(1, T + 1))
    tail = mp.quad(lambda t: mp.exp(-t * t / 4) * t ** (-p - 1), [T, mp.inf])
    tail2 = mp.quadosc(lambda t: mp.fprod(mp.besselj(0, a * t) for a in coeffs) * t ** (-p - 1), [T, mp.inf], omega=min(coeffs))
    return Kp(p) * (mp.quad(f, pts) + tail - tail2)


# 1. threshold
pstar = mp.findroot(lambda p: B(p) - G(p), mp.mpf('2.4468'))
print("p* =", mp.nstr(pstar, 40))
chk("p* in certified bracket [2.446792113, 2.446792114]", mp.mpf('2.446792113') < pstar < mp.mpf('2.446792114'))
chk("B(3) and B(4)=G(4)=1", abs(B(mp.mpf(4)) - 1) < mp.mpf(10) ** -45 and abs(G(mp.mpf(4)) - 1) < mp.mpf(10) ** -45)
chk("closed form 2(Gamma(1+p/2) - 2^{-p/2} Gamma(1+p)/Gamma(1+p/2)^2) = B at p=2.7",
    abs(B(mp.mpf('2.7')) - 2 * (mu(mp.mpf('2.7')) - 2 ** (-mp.mpf('1.35')) * mp.gamma(mp.mpf('3.7')) / mu(mp.mpf('2.7')) ** 2)) < mp.mpf(10) ** -45)

# 2. Gaussian normalisation of K_p and the CLT constant
def gser(t):
    if t < 1:
        return mp.fsum((-t * t / 4) ** n / mp.factorial(n) for n in range(2, 60))
    return mp.exp(-t * t / 4) - 1 + t * t / 4


for p in [mp.mpf('2.3'), mp.mpf('3.3')]:
    # int_10^inf (t^2/4 - 1) t^{-p-1} dt in closed form, the Gaussian part numerically
    gint = mp.quad(lambda t: gser(t) * t ** (-p - 1), [0, 1, 10]) \
        + mp.mpf(10) ** (2 - p) / (4 * (p - 2)) - mp.mpf(10) ** (-p) / p \
        + mp.quad(lambda t: mp.exp(-t * t / 4) * t ** (-p - 1), [10, mp.inf])
    chk("mu_p = K_p int (e^{-t^2/4}-1+t^2/4) t^{-p-1} at p=%s" % p, abs(Kp(p) * gint - mu(p)) < mp.mpf(10) ** -30)
    wg = mp.quad(lambda t: t ** 4 * mp.exp(-t * t / 4) / 64 * t ** (-p - 1), [0, 1, 10, mp.inf])
    chk("G = K_p int W_G t^{-p-1} at p=%s" % p, abs(Kp(p) * wg - G(p)) < mp.mpf(10) ** -30)
    chk("K_p/(m-1) = 2^p p Gamma(1+p/2)/Gamma(2-p/2) at p=%s" % p,
        abs(Kp(p) / (p / 2 - 1) - 2 ** p * p * mu(p) / mp.gamma(2 - p / 2)) < mp.mpf(10) ** -40)

# 3. Fourier formula for two-term sums
mp.mp.dps = 20
for (a2, p) in [(mp.mpf('0.7'), mp.mpf('3.1')), (mp.mpf('0.5'), mp.mpf('2.6'))]:
    a, b = mp.sqrt(a2), mp.sqrt(1 - a2)
    v = mu(p) - deficit([a, b], p)
    chk("E|a xi1 + b xi2|^p via Haagerup-Fourier formula (a^2=%s, p=%s)" % (a2, p), abs(v - Phi(a2, 1 - a2, p)) < mp.mpf(10) ** -8)
mp.mp.dps = 50

# 4. Rayleigh sums
mp.mp.dps = 25
zs = [mp.besseljzero(0, k) for k in range(1, 401)]
for m, val in [(2, mp.mpf(1) / 32), (3, mp.mpf(1) / 192), (4, mp.mpf(11) / 12288)]:
    s = mp.fsum(z ** (-2 * m) for z in zs)
    tail = mp.quad(lambda k: (mp.pi * (k - mp.mpf(1) / 4)) ** (-2 * m), [400.5, mp.inf])
    chk("Rayleigh sum sigma_%d = %s" % (m, val), abs(s + tail - val) < mp.mpf(10) ** -12)
chk("j01^2 > 144/25 and sup_{u>=12/5}|J0| = |J0(j11)| < 81/200",
    zs[0] ** 2 > mp.mpf(144) / 25 and abs(mp.besselj(0, mp.besseljzero(1, 1))) < mp.mpf(81) / 200)
mp.mp.dps = 50

# 5. Phi'' closed forms (both branches) against numerical differentiation
mp.mp.dps = 30
def phipp(a2, s, p):
    m = p / 2
    if s < a2:
        return a2 ** (m - 2) * m ** 2 * (m - 1) ** 2 / 2 * mp.hyp2f1(2 - m, 2 - m, 3, s / a2)
    v = a2 / s
    return s ** (m - 2) * (m - 1) * (m * mp.hyp2f1(-m, -m, 1, v) - 2 * v * m * m * mp.hyp2f1(1 - m, 1 - m, 2, v)
                                     + v * v * m * m * (m - 1) / 2 * mp.hyp2f1(2 - m, 2 - m, 3, v))
for (a2, s, p) in [(0.6, 0.2, 2.7), (0.6, 1.5, 2.7), (0.5, 3.0, 3.2), (0.9, 0.05, 2.2), (0.55, 2.2, 3.25)]:
    a2, s, p = mp.mpf(a2), mp.mpf(s), mp.mpf(p)
    d = mp.diff(lambda u: Phi(a2, u, p), s, 2)
    chk("Phi'' closed form (a2=%s, s=%s, p=%s)" % (mp.nstr(a2, 3), mp.nstr(s, 3), mp.nstr(p, 3)), abs(d - phipp(a2, s, p)) < mp.mpf(10) ** -15)
mp.mp.dps = 50

# 6. Lemma A normalised integral against independent quadrature in the t variable
mp.mp.dps = 20
def I_t(x, p):
    x, p = mp.mpf(x), mp.mpf(p)
    def br(t):
        u = mp.sqrt(x) * t
        if u < mp.mpf('0.05'):
            E = sum(c * u ** (2 * k) for k, c in [(2, mp.mpf(1) / 64), (3, mp.mpf(1) / 576), (4, mp.mpf(11) / 49152)]) / x
            return mp.exp(-t * t / 4) * (-mp.expm1(-E)) / x - t ** 4 * mp.exp(-t * t / 4) / 64
        return (mp.exp(-t * t / 4) - abs(mp.besselj(0, u)) ** (1 / x)) / x - t ** 4 * mp.exp(-t * t / 4) / 64
    zs = [mp.besseljzero(0, k) / mp.sqrt(x) for k in range(1, 60)]
    pts = [0] + [z for z in zs if z < 150] + [150]
    return mp.quad(lambda t: br(t) * t ** (-p - 1), pts)
for (x, p, ref) in [('0.25', '2', '0.000974'), ('0.5', '2', '-0.002267'), ('1', '4', '0.001626')]:
    v = I_t(x, p)
    chk("I(%s,%s) = %s (engine thin value)" % (x, p, mp.nstr(v, 8)), abs(v - mp.mpf(ref)) < mp.mpf('2e-6'))
mp.mp.dps = 50

# 7. sharpness: equality at the two-term vector, CLT limit, JTT comparison
for p in [mp.mpf('2.2'), mp.mpf('2.4')]:
    defic = mu(p) - Phi(mp.mpf(1) / 2, mp.mpf(1) / 2, p)
    chk("two-term vector: deficit / sum a^4 = B < G at p=%s" % p, abs(defic / (mp.mpf(1) / 2) - B(p)) < mp.mpf(10) ** -40 and B(p) < G(p))
mp.mp.dps = 20
p = mp.mpf('3.2')
vals = []
for n in [50, 200, 800]:
    def kern(t, n=n):
        u = t / mp.sqrt(n)
        if u < 1:
            sg = sigmas()
            E = mp.fsum(sg[m] * t ** (2 * m) * mp.mpf(n) ** (1 - m) / m for m in range(2, 31))
            return mp.exp(-t * t / 4) * (-mp.expm1(-E))
        return mp.exp(-t * t / 4) - mp.besselj(0, u) ** n
    v = Kp(p) * mp.quad(lambda t: kern(t) * t ** (-p - 1), [0, mp.mpf(1) / 2] + list(range(1, 41)) + [mp.inf])
    vals.append(n * v)
chk("CLT: n (mu_p - E|S_n|^p) -> G(3.2) = %s (n=50,200,800: %s)" % (mp.nstr(G(p), 8), [mp.nstr(v, 8) for v in vals]),
    vals[0] > vals[1] > vals[2] > G(p) and vals[2] - G(p) < (vals[1] - G(p)) / 3)
mp.mp.dps = 50
for p in [mp.mpf('2.1'), mp.mpf('3'), mp.mpf('3.9')]:
    cj = p * p * (p - 2) ** 2 / 128
    chk("JTT constant p^2(p-2)^2/128 < c*_p at p=%s" % p, cj < min(B(p), G(p)))

# 8. random configurations (Fourier formula, 15 digits)
mp.mp.dps = 15
import random
random.seed(282)
worst = mp.inf
for trial in range(6):
    n = random.choice([3, 4, 5])
    a = [mp.mpf(random.random()) for _ in range(n)]
    s = mp.sqrt(mp.fsum(x * x for x in a))
    a = [x / s for x in a]
    p = mp.mpf(random.choice(['2.3', '2.8', '3.6']))
    defic = deficit(a, p)
    ratio = defic / mp.fsum(x ** 4 for x in a) / min(B(p), G(p))
    worst = min(worst, ratio)
chk("random vectors: deficit/(c* sum a^4) >= 1 (worst %s)" % mp.nstr(worst, 6), worst > 1)

# 9. Lemma B bracket series and Lemma C physical closed form (independent re-implementation)
mp.mp.dps = 30
def bracket(v, m, K=400):
    tot = m - m * m * (2 - m) * v
    g = m * m * (m - 1) * (2 - m) * (3 - m) / 4
    for k in range(2, K):
        tot += g * v ** k
        g = g * (k - m) * (k + 2 - m) / (k + 1) ** 2
    return tot
for (a2, s, p) in [(0.6, 1.5, 2.7), (0.5, 3.0, 3.2), (0.55, 2.2, 3.25), (0.75, 40.0, 2.1)]:
    a2, s, p = mp.mpf(a2), mp.mpf(s), mp.mpf(p)
    m = p / 2
    lhs = phipp(a2, s, p) / ((m - 1) * s ** (m - 2))
    chk("Lemma B bracket series = Phi''/((m-1) sigma^(m-2)) (a2=%s, s=%s, p=%s)" % (mp.nstr(a2, 3), mp.nstr(s, 3), mp.nstr(p, 3)),
        abs(lhs - bracket(a2 / s, m)) < mp.mpf(10) ** -20)
def D2_phys(x1, m, K=3000):
    L = mp.log(x1)
    w = (m - 1) * L
    E1 = mp.expm1(w) / w
    z = (1 - x1) / x1
    S = mp.mpf(0)
    h = m * m / 4
    for k in range(2, K):
        S += h * z ** k
        h = h * (k - m) ** 2 / (k + 1) ** 2
    return (mp.gamma(1 + m) - 1) / (m - 1) - x1 * L * E1 - (1 - x1) * ((m + 1) * mp.exp(w) + L * E1) - (m - 1) * x1 ** m * S
for (x1, p) in [(0.55, 2.3), (0.8, 3.1), (0.97, 2.05)]:
    x1, p = mp.mpf(x1), mp.mpf(p)
    m = p / 2
    direct = (mp.gamma(1 + m) - Phi(x1, 1 - x1, p)) / (m - 1)
    chk("Lemma C physical closed form of the two-term deficit (x1=%s, p=%s)" % (mp.nstr(x1, 3), mp.nstr(p, 3)),
        abs(direct - D2_phys(x1, m)) < mp.mpf(10) ** -12)

# 10. small-x lemma: I(x,p)/x >= m(1/10,p) > 0 for x = 1/10, 1/20 (direct quadrature)
mp.mp.dps = 20
def smallx_m(p, x=mp.mpf(1) / 10):
    Mn = lambda n: 2 ** (2 * n - p - 1) * mp.gamma(n - p / 2)
    main = Mn(3) / 576 - Mn(4) / 8192 - x * Mn(5) / 36864 - x ** 2 * Mn(6) * (mp.mpf(1) / 663552 + mp.mpf(3) / 262144) \
        - x ** 3 * 3 * Mn(7) / 2359296 - x ** 4 * 9 * Mn(8) / 33554432
    ea = mp.exp(-1 / x)
    return main - (4 / x + 4) * ea / 288 - ea / (32 * x) - (mp.mpf(81) / 200) ** (1 / x) / (2 * mp.mpf(144) / 25 * x)
for (x, p) in [('0.1', '2'), ('0.1', '3'), ('0.05', '3.9')]:
    v = I_t(x, p) / mp.mpf(x)
    chk("small-x: I(%s,%s)/x = %s >= m(1/10,p) = %s > 0" % (x, p, mp.nstr(v, 6), mp.nstr(smallx_m(mp.mpf(p)), 6)),
        v >= smallx_m(mp.mpf(p)) > 0)
mp.mp.dps = 50

if all(OK):
    print("HP_ALL_PASS (%d checks)" % len(OK))
else:
    sys.exit(1)
