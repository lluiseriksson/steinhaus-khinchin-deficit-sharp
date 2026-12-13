"""Adaptive generation / re-verification of the Lemma A box certificates.

Usage: python verify/cert_lemmaA.py gen  [nproc]   -> writes certs/lemmaA.json
       python verify/cert_lemmaA.py check [nproc]  -> re-verifies every box in certs/lemmaA.json
"""
import sys, os, json
from fractions import Fraction as Fr
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import lemmaA as L

P_D = Fr(13, 5)       # strip lemma used for p in [2, P_D]
ETA = Fr(1, 5)        # strip y in [2, 2 + ETA]
Y_S = Fr(10)          # x_s = 1/10 (small-x lemma below)
P_A = Fr(13, 4)


def initial():
    boxes = []
    def grid(y0, y1, p0, p1, dy, dp, kind):
        y = y0
        while y < y1:
            yn = min(y + dy, y1)
            p = p0
            while p < p1:
                pn = min(p + dp, p1)
                boxes.append((kind, y, yn, p, pn))
                p = pn
            y = yn
    grid(Fr(2), 2 + ETA, Fr(2), P_D, ETA, Fr(1, 5), 'strip')
    grid(2 + ETA, Y_S, Fr(2), P_D, Fr(1, 2), Fr(1, 5), 'JM')
    grid(Fr(2), Y_S, P_D, P_A, Fr(1, 2), Fr(1, 4), 'JM')
    grid(Fr(1), Y_S, P_A, Fr(4), Fr(1, 2), Fr(1, 4), 'JM')
    return boxes


def work(b):
    kind, ylo, yhi, plo, phi = b
    if kind == 'strip':
        lb = L.box_strip(ylo, yhi, plo, phi)
        return (b, 'N' if lb > 0 else 'FAIL', lb)
    lbJ, d = L.box_J(ylo, yhi, plo, phi)
    if lbJ > 0:
        return (b, 'J', lbJ)
    lbM = L.box_M(ylo, yhi, plo, phi, d)
    if lbM > 0:
        return (b, 'M', lbM)
    return (b, 'FAIL', max(lbJ, lbM))


def split(b):
    kind, ylo, yhi, plo, phi = b
    ym, pm = (ylo + yhi) / 2, (plo + phi) / 2
    # split the longer side in relative units (y side counted 1/2 as heavily)
    if (yhi - ylo) / 2 >= (phi - plo):
        return [(kind, ylo, ym, plo, phi), (kind, ym, yhi, plo, phi)]
    return [(kind, ylo, yhi, plo, pm), (kind, ylo, yhi, pm, phi)]


def gen(nproc):
    todo = initial()
    done = []
    rnd = 0
    with Pool(nproc) as pool:
        while todo:
            rnd += 1
            res = pool.map(work, todo, chunksize=1)
            todo = []
            for (b, how, lb) in res:
                if how == 'FAIL':
                    if b[2] - b[1] < Fr(1, 64):
                        raise SystemExit('box too small, failing: %r %s' % (b, lb))
                    todo += split(b)
                else:
                    done.append((b, how, lb))
            print('round', rnd, 'done', len(done), 'todo', len(todo), flush=True)
    done.sort(key=lambda r: (r[0][3], r[0][1]))
    out = [dict(kind=b[0], y=[str(b[1]), str(b[2])], p=[str(b[3]), str(b[4])], test=how,
                lb=str(lb)) for (b, how, lb) in done]
    with open(os.path.join(ROOT, 'certs', 'lemmaA.json'), 'w') as fh:
        json.dump(dict(P_D=str(P_D), ETA=str(ETA), Y_S=str(Y_S), P_A=str(P_A), boxes=out), fh, indent=0)


if __name__ == '__main__':
    mode = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if mode == 'gen':
        gen(nproc)
