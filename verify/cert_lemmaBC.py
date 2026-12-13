"""Generation / re-verification of Lemma B (majorant) and Lemma C (two-term) certificates."""
import sys, os, json
from fractions import Fraction as Fr
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import engine as E
import lemmaA as LA
import lemmaB as LB
import lemmaC as LC
import physical as Ph
from flint import arb, arb_series, ctx

P_A = Fr(13, 4)
P_K = Fr(27, 10)       # kappa = 1 on [2, P_K]; kappa > 1 (W = G, strip C1b) on [P_K, P_A]
KSCHED = [(Fr(2), Fr(27, 10), Fr(1)), (Fr(27, 10), Fr(29, 10), Fr(102, 100)),
          (Fr(29, 10), Fr(31, 10), Fr(1035, 1000)), (Fr(31, 10), Fr(13, 4), Fr(105, 100))]
X_STRIP = Fr(3, 5)
S_MAX = Fr(10000)


def kappa_of(plo, phi):
    for (a, b, k) in KSCHED:
        if a <= plo and phi <= b:
            return k
    raise ValueError('p-box straddles a kappa breakpoint')


def ct_bounds(plo, phi):
    """Lower bound (Fraction) of c/(m-1) = min(Btil, Gtil) over the p-box, and Gtil ball."""
    M = E.ball(plo / 2, phi / 2)
    G = LC.Gt(M)
    BmG = LA.BminusG_tilde(plo, phi)
    lo = min(E.frac_lower(G), E.frac_lower(G + BmG))
    return lo, (E.frac_lower(G), E.frac_upper(G)), (E.frac_lower(BmG), E.frac_upper(BmG))


def s_grid():
    g = [Fr(-1, 2) + Fr(i, 32) for i in range(16)]
    g += [Fr(i, 16) for i in range(4)]
    g += [Fr(1, 4) + Fr(i, 64) for i in range(144)]
    g += [Fr(5, 2) + Fr(i, 16) for i in range(24)]
    s = Fr(4)
    while s < 64:
        g.append(s)
        s = s * Fr(9, 8)
    s = Fr(64)
    while s < S_MAX:
        g.append(s)
        s = s * Fr(5, 4)
    g.append(S_MAX)
    return g


SG = s_grid()


def lemmaB_box(args):
    x1lo, x1hi, plo, phi, ctlo = args
    kap = kappa_of(plo, phi)
    target = kap * ctlo
    M = E.ball(plo / 2, phi / 2)
    b2max = 1 - x1lo
    worst = Fr(0)
    nt_used = 0
    for i in range(len(SG) - 1):
        slo, shi = SG[i], SG[i + 1]
        if shi <= -b2max:
            continue
        slo = max(slo, -b2max)
        stack = [(slo, shi, 16)]
        while stack:
            a, b, nt = stack.pop()
            r = E.frac_upper(LB.R_upper(a, b, x1lo, x1hi, M, ntau=nt))
            if r < target:
                worst = max(worst, r / target)
                nt_used = max(nt_used, nt)
                continue
            if nt < 256:
                stack.append((a, b, nt * 4))
            elif b - a > Fr(1, 16):
                mid = (a + b) / 2
                stack += [(a, mid, 64), (mid, b, 64)]
            else:
                return ('FAIL', args, str(r / target))
    # tail s >= S_MAX
    b2lo = 1 - x1hi
    cuts = [b2lo + Fr(2) ** k / 64 for k in range(0, 30)]
    I1 = LB.int_abs_phipp(b2lo, 1 - x1lo + S_MAX, x1lo, x1hi, M, cuts)
    tail = E.frac_upper(I1) / S_MAX + E.frac_upper(LB.sup_tail_phipp(b2lo + S_MAX, x1lo, x1hi, M)) / 2
    if tail >= target:
        return ('FAIL', args, str(tail / target))
    return ('OK', args, (worst, tail / target, nt_used))


def lemmaC_box(args):
    kind, x1lo, x1hi, plo, phi, extra = args
    ctx.cap = 3
    M = E.ball(plo / 2, phi / 2)
    if kind == 'C2':
        kap = kappa_of(plo, phi)
        lo, d = LC.taylorC2(x1lo, x1hi, plo, phi, kap)
        return ('OK' if lo > 0 else 'FAIL', args, lo)
    # strip boxes: both tests are self-contained on [1/2, x1hi] (which contains the box)
    Gb = E.ball(*extra['G'])
    BmGb = E.ball(*extra['BmG'])
    KAP = kappa_of(plo, phi)
    if kind == 'C1a':
        # kappa = 1, F = D2 - ct (x1^2 + (1-x1)^2): F(1/2) = (Btil - ct)/2 >= 0, F'(1/2) = 0 (symmetry),
        # and F'' = D2_xx - 4 ct >= D2_xx - 4 min(Btil, Gtil) >= 0 on all of [1/2, x1hi]
        assert KAP == 1
        cthi = min(E.frac_upper(Gb), E.frac_upper(Gb + BmGb))
        lo = convex_lower(x1hi, M, cthi)
        if lo > 0:
            return ('OK', args, lo)
        # fallback (c = G certified by f0 > 0): Taylor bound from x1 = 1/2 over [1/2, x1hi]
        lo2 = c1b_lower(x1hi, M, Gb, BmGb, KAP)
        if lo2 > 0:
            return ('OK', ('C1b',) + tuple(args[1:]), lo2)
        return ('FAIL', args, lo)
    lo = c1b_lower(x1hi, M, Gb, BmGb, KAP)
    return ('OK' if lo > 0 else 'FAIL', args, lo)


def convex_lower(x1hi, M, cthi, width=Fr(1, 40)):
    """min over [1/2, x1hi] of a lower bound for D2_xx - 4 cthi (cells of the given width)."""
    a = Fr(1, 2)
    mn = None
    while a < x1hi:
        b = min(a + width, x1hi)
        d2 = 2 * LC.coef(LC.core(LC.ser(E.ball(a, b)), M, Fr(1)), 2)
        v = E.frac_lower(d2) - 4 * cthi
        mn = v if mn is None else min(mn, v)
        a = b
    return mn


def c1b_lower(x1hi, M, Gt, BmGb, KAP):
    """W = G, kappa = KAP >= 1, on [1/2, x1hi]: with f2(x1) = D2 - Gt (x1^2 + KAP (1-x1)^2),
    f2(1/2) = BmG/2 - (KAP-1) Gt/4,  f2'(1/2) = (KAP-1) Gt >= 0  (D2 is symmetric about 1/2), so
    f2(x1) >= f2(1/2) + (1/2) min(0, min f2'') (x1hi-1/2)^2.  f2(1/2) > 0 forces B > G, i.e. c = G."""
    f0 = E.frac_lower(BmGb / 2 - E.A(KAP - 1) * Gt / 4)
    if f0 <= 0:
        return f0
    pieces = [(Fr(1, 2), x1hi)]
    mins = Fr(0)
    while pieces:
        a, b = pieces.pop()
        d2 = 2 * LC.coef(LC.core(LC.ser(E.ball(a, b)), M, Fr(1)), 2)
        Fpp = E.frac_lower(d2 - E.A(2 + 2 * KAP) * Gt)
        if Fpp >= 0:
            continue
        if b - a > Fr(1, 160):
            m = (a + b) / 2
            pieces += [(a, m), (m, b)]
            continue
        mins = min(mins, Fpp)
    return f0 + Fr(1, 2) * mins * (x1hi - Fr(1, 2)) ** 2


def run_C(pool, pboxes, ctmap):
    # ---- Lemma C
    todo = []
    for pb in pboxes:
        lo_ct, G, BmG = ctmap[pb]
        ex = dict(G=G, BmG=BmG)
        if pb[1] <= P_K:
            xs = pgrid(Fr(1, 2), X_STRIP, 4)
            todo += [('C1a', xs[i], xs[i + 1], pb[0], pb[1], ex) for i in range(4)]
        else:
            todo += [('C1b', Fr(1, 2), X_STRIP, pb[0], pb[1], ex)]
        xs = pgrid(X_STRIP, Fr(1), 16)
        todo += [('C2', xs[i], xs[i + 1], pb[0], pb[1], None) for i in range(16)]
    doneC = []
    rnd = 0
    while todo:
        rnd += 1
        res = pool.map(lemmaC_box, todo, chunksize=4)
        todo = []
        for (st, a, lo) in res:
            if st == 'OK':
                doneC.append((a, lo))
            else:
                kind, x1lo, x1hi, plo, phi, ex = a
                if rnd >= 3:
                    print('  failC', kind, str(x1lo), str(x1hi), str(plo), str(phi), str(lo), flush=True)
                if phi - plo < Fr(1, 4096):
                    raise SystemExit('Lemma C failed at %r %s' % (a[:5], str(lo)))
                for (u, v) in split2(plo, phi):
                    ex2 = None
                    if kind != 'C2':
                        c = _ct((u, v))
                        ex2 = dict(G=c[1], BmG=c[2])
                    if kind == 'C2':
                        for (xa, xb) in split2(x1lo, x1hi):
                            todo.append((kind, xa, xb, u, v, ex2))
                    else:
                        todo.append((kind, x1lo, x1hi, u, v, ex2))
        print('C round', rnd, len(doneC), len(todo), flush=True)
    return doneC


def pgrid(a, b, n):
    return [a + (b - a) * Fr(i, n) for i in range(n + 1)]


def split2(lo, hi):
    m = (lo + hi) / 2
    return [(lo, m), (m, hi)]


def gen(nproc):
    out = {}
    with Pool(nproc) as pool:
        # p-boxes and c-tilde bounds
        pboxes = []
        for (a, b, k) in KSCHED:
            n = int((b - a) * 32) + 1
            pg = pgrid(a, b, n)
            pboxes += [(pg[i], pg[i + 1]) for i in range(len(pg) - 1)]
        cts = pool.map(_ct, pboxes, chunksize=1)
        ctmap = {pb: c for pb, c in zip(pboxes, cts)}
        print('ct done', flush=True)
        doneC = run_C(pool, pboxes, ctmap)
        # ---- Lemma B
        todo = []
        for pb in pboxes:
            xs = pgrid(Fr(1, 2), Fr(1), 16)
            todo += [(xs[i], xs[i + 1], pb[0], pb[1], ctmap[pb][0]) for i in range(16)]
        doneB = []
        rnd = 0
        while todo:
            rnd += 1
            res = pool.map(lemmaB_box, todo, chunksize=1)
            todo = []
            for (st, a, info) in res:
                if st == 'OK':
                    doneB.append((a, info))
                else:
                    x1lo, x1hi, plo, phi, ctlo = a
                    if x1hi - x1lo < Fr(1, 1024):
                        raise SystemExit('Lemma B failed at %r %s' % (a, info))
                    for (u, v) in split2(x1lo, x1hi):
                        for (pp, qq) in split2(plo, phi):
                            todo.append((u, v, pp, qq, _ct((pp, qq))[0]))
            print('B round', rnd, len(doneB), len(todo), flush=True)
    js = dict(P_A=str(P_A), P_K=str(P_K), KSCHED=[[str(a), str(b), str(k)] for (a, b, k) in KSCHED], X_STRIP=str(X_STRIP), S_MAX=str(S_MAX),
              lemmaC=[dict(kind=a[0], x1=[str(a[1]), str(a[2])], p=[str(a[3]), str(a[4])], lb=str(lo))
                      for (a, lo) in doneC],
              lemmaB=[dict(x1=[str(a[0]), str(a[1])], p=[str(a[2]), str(a[3])], ct_lo=str(a[4]),
                           worst_ratio=str(info[0]), tail_ratio=str(info[1]), ntau=info[2])
                      for (a, info) in doneB])
    with open(os.path.join(ROOT, 'certs', 'lemmaBC.json'), 'w') as fh:
        json.dump(js, fh, indent=0)


def _ct(pb):
    return ct_bounds(pb[0], pb[1])


def genC(nproc):
    """Regenerate only the Lemma C part of certs/lemmaBC.json."""
    path = os.path.join(ROOT, 'certs', 'lemmaBC.json')
    with open(path, encoding='utf-8') as fh:
        js = json.load(fh)
    with Pool(nproc) as pool:
        pboxes = []
        for (a, b, k) in KSCHED:
            n = int((b - a) * 32) + 1
            pg = pgrid(a, b, n)
            pboxes += [(pg[i], pg[i + 1]) for i in range(len(pg) - 1)]
        cts = pool.map(_ct, pboxes, chunksize=1)
        ctmap = {pb: c for pb, c in zip(pboxes, cts)}
        doneC = run_C(pool, pboxes, ctmap)
    js['lemmaC'] = [dict(kind=a[0], x1=[str(a[1]), str(a[2])], p=[str(a[3]), str(a[4])], lb=str(lo))
                    for (a, lo) in doneC]
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(js, fh, indent=0)


if __name__ == '__main__':
    if sys.argv[1] == 'genC':
        genC(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    if sys.argv[1] == 'gen':
        gen(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
