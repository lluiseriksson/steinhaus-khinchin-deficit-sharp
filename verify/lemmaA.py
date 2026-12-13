"""Lemma A box certificates (Taylor models in (y,p), y = 1/x)."""
import sys, os
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E
from flint import arb, acb

TOL_THIN = arb(2) ** -30
TOL_BALL = arb(2) ** -18


def thin(y, p, k, j):
    return E.Jfd(E.cball(y, y), E.cball(p, p), k, j, tol=TOL_THIN)


def ballJ(ylo, yhi, plo, phi, k, j):
    return E.Jfd(E.cball(ylo, yhi), E.cball(plo, phi), k, j, tol=TOL_BALL)


def low(x):
    return E.frac_lower(x)


def up(x):
    return E.frac_upper(x)


def taylor_lower(v00, gy, gp, Hyy, Hyp, Hpp, hy, hp):
    """Rigorous lower bound (Fraction) of a C^2 function on the box from its centre value,
    centre gradient and Hessian enclosures over the box."""
    lb = low(v00) - hy * up(abs(gy)) - hp * up(abs(gp))
    lb += Fr(1, 2) * hy * hy * min(Fr(0), low(Hyy)) + Fr(1, 2) * hp * hp * min(Fr(0), low(Hpp))
    lb -= hy * hp * up(abs(Hyp))
    return lb


def box_J(ylo, yhi, plo, phi):
    """Lower bound of Jf on the box; returns (lb, data)."""
    y0, p0 = (ylo + yhi) / 2, (plo + phi) / 2
    hy, hp = (yhi - ylo) / 2, (phi - plo) / 2
    v = thin(y0, p0, 0, 0)
    gy = thin(y0, p0, 1, 0)
    gp = thin(y0, p0, 0, 1)
    Hyy = ballJ(ylo, yhi, plo, phi, 2, 0)
    Hyp = ballJ(ylo, yhi, plo, phi, 1, 1)
    Hpp = ballJ(ylo, yhi, plo, phi, 0, 2)
    return taylor_lower(v, gy, gp, Hyy, Hyp, Hpp, hy, hp), dict(v=v, gy=gy, gp=gp, Hyy=Hyy, Hyp=Hyp, Hpp=Hpp)


def fpow(Yb, Pb):
    """f = (y/2)^{p/2} and its derivatives up to order 2 (arb balls)."""
    L = (Yb / 2).log()
    f = (Pb / 2 * L).exp()
    fy = Pb / (2 * Yb) * f
    fp = L / 2 * f
    fyy = (Pb / 2) * (Pb / 2 - 1) * f / (Yb * Yb)
    fyp = f / (2 * Yb) * (1 + Pb / 2 * L)
    fpp = L * L / 4 * f
    return f, fy, fp, fyy, fyp, fpp


def box_M(ylo, yhi, plo, phi, d=None):
    """Lower bound of M(y,p) = Jf(y,p) - (y/2)^{p/2} Jf(2,p) on the box (I >= D form)."""
    y0, p0 = (ylo + yhi) / 2, (plo + phi) / 2
    hy, hp = (yhi - ylo) / 2, (phi - plo) / 2
    if d is None:
        _, d = box_J(ylo, yhi, plo, phi)
    G0 = thin(Fr(2), p0, 0, 0)
    Gp0 = thin(Fr(2), p0, 0, 1)
    GB = ballJ(Fr(2), Fr(2), plo, phi, 0, 0)
    GpB = ballJ(Fr(2), Fr(2), plo, phi, 0, 1)
    GppB = ballJ(Fr(2), Fr(2), plo, phi, 0, 2)
    f0, fy0, fp0, _, _, _ = fpow(E.A(y0), E.A(p0))
    fB, fyB, fpB, fyyB, fypB, fppB = fpow(E.ball(ylo, yhi), E.ball(plo, phi))
    v = d['v'] - f0 * G0
    gy = d['gy'] - fy0 * G0
    gp = d['gp'] - fp0 * G0 - f0 * Gp0
    Hyy = d['Hyy'] - fyyB * GB
    Hyp = d['Hyp'] - fypB * GB - fyB * GpB
    Hpp = d['Hpp'] - fppB * GB - 2 * fpB * GpB - fB * GppB
    return taylor_lower(v, gy, gp, Hyy, Hyp, Hpp, hy, hp)


def box_strip(ylo, yhi, plo, phi):
    """Lower bound of N = J_y - p J/(2y) on the box (d/dy of y^{-p/2} J is y^{-p/2} N)."""
    y0, p0 = (ylo + yhi) / 2, (plo + phi) / 2
    hy, hp = (yhi - ylo) / 2, (phi - plo) / 2
    Yb, Pb = E.ball(ylo, yhi), E.ball(plo, phi)
    ey, ep = E.err_arb(hy), E.err_arb(hp)
    J0_ = thin(y0, p0, 0, 0)
    Jy0 = thin(y0, p0, 1, 0)
    JyB = ballJ(ylo, yhi, plo, phi, 1, 0)
    JpB = ballJ(ylo, yhi, plo, phi, 0, 1)
    JyyB = ballJ(ylo, yhi, plo, phi, 2, 0)
    JypB = ballJ(ylo, yhi, plo, phi, 1, 1)
    Jy_box = Jy0 + ey * JyyB + ep * JypB
    J_box = J0_ + ey * JyB + ep * JpB
    N = Jy_box - Pb / (2 * Yb) * J_box
    return low(N)


def D_over(plo, phi):
    """Enclosure of D(p) = 2^{-p/2} Jf(2,p) = int (W_B - W_G) t^{-p-1} dt over p in [plo,phi]."""
    p0, hp = (plo + phi) / 2, (phi - plo) / 2
    J = thin(Fr(2), p0, 0, 0) + E.err_arb(hp) * ballJ(Fr(2), Fr(2), plo, phi, 0, 1)
    return (-E.ball(plo, phi) / 2 * arb(2).log()).exp() * J


def rinv(plo, phi):
    """K_p/(m-1) = 2^p p Gamma(1+p/2)/Gamma(2-p/2) over the p-box (p < 4)."""
    P = E.ball(plo, phi)
    return (P * arb(2).log()).exp() * P * (1 + P / 2).gamma() / (2 - P / 2).gamma()


def BminusG_tilde(plo, phi):
    """(B - G)/(m-1) over the p-box."""
    return rinv(plo, phi) * D_over(plo, phi)
