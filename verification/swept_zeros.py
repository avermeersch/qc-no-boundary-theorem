"""Determinant zeros crossed in deforming the half-line into the thimble.

sec:detlapse of the paper and fig:zeros.  Reads data/thimble_zero_defence.json,
the output of the full sweep of thimble_zero_defence.py (33 widths, harmonics
l = 2, 3, 5, 10; a = -1, q_f = 10, hbar = 1), in which every zero of y_l(1;N)
is recorded with its winding number about the closed curve formed by the
half-line, the thimble and the arc.  A zero with non-zero winding is one the
deformation crosses.

WHAT IS ASSERTED.
 (1) The summary quoted in the paper: 132 pairs; in 111 of them a crossed zero
     has a larger Re F than the saddle; none is crossed at r = 1/2; the largest
     excess is between 17 and 26 for r <= 0.16, below one at r = 0.392 and
     0.460, between 8 and 15 for 0.79 <= r <= 0.95, between 17 and 21 for
     1.05 <= r <= 1.45, and above 47 for r >= 1.49.
 (2) INDEPENDENTLY of the sweep, for the crossed zero of largest Re F at three
     (r, l): the point is a zero of the determinant (|y| smaller by 1e-8 than
     at a neighbouring lapse, with this file's own integrator); Re F there and
     at the saddle, computed from the closed-form action, agree with the
     recorded values to 1e-6; and the winding number about the deformation
     cycle, recomputed, is non-zero.
 (3) The example quoted in the paper: r = 0.0808, l = 2, N = 2.904 + 0.070 i,
     Re F = +0.82 against -21.84 at the saddle.

Writes nothing.  About a minute.
"""
import json, os, sys
import numpy as np
import mpmath as mp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exact_wavefunction as ex
import thimble_zero_defence as tz

DATA = os.path.join(os.path.dirname(HERE), 'data', 'thimble_zero_defence.json')


def y1(N, r, ell, qf=10.0, a=-1.0, n=40000):
    """Gelfand-Yaglom determinant of the mode on the off-shell background of lapse N."""
    c0 = r*(qf - N*N + 2j*a*N)/(r - 1j*N); c1 = qf - N*N - c0
    q = lambda t: N*N*t*t + c1*t + c0
    y, p = 0j, c0**2 + 0j
    L2 = ell*(ell + 2)
    f = lambda t, y, p: (p/q(t)**2, -N*N*L2*y)
    t, h = 0.0, 1.0/n
    for _ in range(n):
        k1 = f(t, y, p); k2 = f(t + h/2, y + h/2*k1[0], p + h/2*k1[1])
        k3 = f(t + h/2, y + h/2*k2[0], p + h/2*k2[1]); k4 = f(t + h, y + h*k3[0], p + h*k3[1])
        y += h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]); p += h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1]); t += h
    return y


def ReF(N, r, qf=10.0, a=-1.0):
    A, C = ex.consts(mp.mpf(r), mp.mpf(a))
    return float(mp.re(1j*(ex.SD(mp.mpc(N) + 1j*r, A, qf) + C)))


def main():
    print('=' * 74)
    print('Determinant zeros crossed by the deformation of the lapse contour')
    print('=' * 74)
    d = json.load(open(DATA))
    assert len(d) == 132
    best = {}
    for e in d.values():
        sw = [z['ReF'] - e['ReFsaddle'] for z in e['zeros'] if z['winding'] != 0]
        best.setdefault(e['r'], []).append(max(sw) if sw else None)
    pos = sum(1 for v in best.values() for m in v if m is not None and m > 0)
    top = {r: max([m for m in v if m is not None], default=None) for r, v in best.items()}
    print('(1) pairs with a crossed zero above the saddle: %d of 132' % pos)
    assert pos == 111
    assert top[0.5] is None, 'a zero is crossed at r = 1/2'
    def band(lo, hi): return [top[r] for r in sorted(top) if lo <= r <= hi]
    for lo, hi, a, b in ((0.0, 0.16, 16.8, 26.4), (0.79, 0.95, 8.0, 15.0), (1.05, 1.46, 17.0, 21.5)):
        v = band(lo, hi)
        print('    %.2f <= r <= %.2f: largest excess between %.1f and %.1f' % (lo, hi, min(v), max(v)))
        assert a <= min(v) and max(v) <= b, (lo, hi, v)
    assert all(0 < x < 1 for x in band(0.39, 0.47)), band(0.39, 0.47)
    assert min(band(1.48, 2.0)) > 47
    assert abs(max(x for x in top.values() if x is not None) - 55.86) < 0.01
    print('    [ok] none crossed at r = 1/2; excess below one at r = 0.39, 0.46; above 47 for r >= 1.49')

    print('(2) three crossed zeros, re-derived here')
    for key in ('0.08081_2', '0.20000_3', '1.20000_3'):
        e = d[key]; r, ell = e['r'], e['l']; sad = complex(*e['saddle'])
        z = max((z for z in e['zeros'] if z['winding'] != 0), key=lambda z: z['ReF'])
        N = complex(*z['N'])
        ratio = abs(y1(N, r, ell))/abs(y1(N + 0.02, r, ell))
        f0, f1 = ReF(sad, r), ReF(N, r)
        cyc, th, Ns = tz.cycle(r)
        w = tz.winding(cyc, N)
        print('    r = %.5f, l = %d: N = %.4f%+.4fi, |y|/|y(N+0.02)| = %.1e, Re F = %+.3f (saddle %+.3f), winding %d'
              % (r, ell, N.real, N.imag, ratio, f1, f0, w))
        assert ratio < 1e-8
        assert abs(f0 - e['ReFsaddle']) < 1e-6 and abs(f1 - z['ReF']) < 1e-6
        assert w != 0 and f1 > f0
        if key == '0.08081_2':
            assert abs(N - (2.904 + 0.070j)) < 1e-3 and abs(f1 - 0.82) < 0.01 and abs(f0 + 21.84) < 0.01
    print('    [ok] each is a zero of the determinant, inside the deformation cycle, with Re F above the saddle')
    print()
    print('ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
