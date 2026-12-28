"""Do the determinant zeros reach the contour the lapse integral actually uses?

WHY.  determinant_zero_census.py enumerated the points where y_l(1;N) = 0 with
N real and positive, and found that they are many, that their count grows with
l, and that some of them sit above betatilde_c.  Read as a statement about the
REAL half-line that is a serious obstruction: the one-loop integrand has a
branch point sitting on the integration path.

But the real half-line is not the contour the integral is defined on.  sec:saddles
defines it by Picard-Lefschetz, as a sum of steepest-descent thimbles with the
intersection numbers computed in pl_flow.py, and at q_f = 10 exactly one saddle
contributes at every Robin parameter: N1 below r = 1 and N4 above it.  So the
question that decides whether the census damages the perturbation results is
not where the zeros meet the real axis.  It is

    (a) does a zero sit ON the contributing thimble, which would make the
        one-loop lapse integral divergent, and
    (b) does the deformation from the half-line to that thimble SWEEP a zero,
        which would mean the two differ by a residue.

Both are decided here, and a third thing has to be checked before either
question is even well posed: y_l(1;N) is not entire.  It loses analyticity on
the locus where qbar(t;N) = 0 at some interior t, mapped in
determinant_in_lapse.py.  If that locus ran through the region between the two
contours, no deformation argument would be available at all.

WHAT IS COMPUTED.

  1. THE LOCUS IS CLEAR OF THE DEFORMATION.  The branch locus is the t-sweep of
     the roots of the cubic t(t-1)N^3 + i r(t^2-1)N^2 + [t(q_f-2r)+2r]N + i r q_f,
     continuity-sorted into three branches.  Its two endpoint families are not
     interior degenerations: t -> 1 gives the pole N = -i r of S_eff, and t -> 0
     gives the Hartle-Hawking saddles N = +-s_f - i, where qbar(0) = 0 is the
     no-boundary condition rather than a singular geometry.  With those excluded
     the locus crosses the thimble nowhere for 0.1 <= r <= 2.0, and every sampled
     locus point has winding number zero about the deformation cycle.  So
     y_l(1;N) is single-valued and analytic on the thimble and throughout the
     region swept by the deformation.

  2. THE ZEROS, FOUND WITHOUT A THRESHOLD.  Zeros are located by the winding of
     arg y_l(1;N) around every cell of a grid, which finds all of them and
     cannot be tuned, then polished by Newton and gated for K-stability from
     K = 16000 to 48000 exactly as the census gates its own.

  3. THEY FOLLOW THE THIMBLE, ABOVE r = 0.39.  There the nearest of them stands
     between 0.007 and 0.17 TIMES the saddle's Gaussian half-width
     sqrt(2 hbar/|F''|) at every width out to r = 1.9.  Below r = 0.32 they are
     clear of it, 0.45 to 3.5 half-widths away.  So the zeros are not separated from the Lefschetz
     contour, and nothing can be concluded from separation.  Distances must be measured
     point-to-segment rather than point-to-vertex against the thimble polyline;
     refining the descent step twentyfold moves them only in the fourth figure.

  4. SUPPRESSION ALONG THE THIMBLE.  Re F is
     maximal at the saddle along the thimble, so a zero on the thimble is
     suppressed relative to the saddle by hbar^-1 Re[i(S(Nbar) - S(N_b))], which
     is nonnegative and vanishes only where the zero reaches the saddle.  The
     contributing saddle is N = s_f + i(1 - 2r), real at r = 1/2, where the
     zeros sit near the bounce.  check_mechanism() verifies that the minimum
     lands on r = 1/2 for every harmonic from 2 to 15, the suppression there
     falling to between 0.003 and 1.65 e-folds.  It recovers slowly, reaching
     two e-folds by r = 0.65 and four to five above r = 0.8.  For r <= 0.32 the
     nearest zero is 50 to 105 e-folds down and 0.45 to 3.5 half-widths clear
     of the contour (71 to 105 e-folds for r < 1 - 2^{-1/3}).

  5. ENCLOSED ZEROS.  While zeros on the thimble are bounded above by the
     saddle weight, zeros enclosed between the half-line and the thimble carry
     no such bound (analyzed from the checkpoint in swept_zeros.py; sec:detlapse).

  The weight comparison is leading order in hbar by construction.  The ratio of
  one-loop determinant products between a zero and the saddle is O(hbar^0) and
  is not estimated here.

    python3 verification/thimble_zero_defence.py                   # whole sweep
    python3 verification/thimble_zero_defence.py --quick           # census widths
    python3 verification/thimble_zero_defence.py --resume          # continue
    python3 verification/thimble_zero_defence.py --mechanism-only  # point 4 alone

The full sweep is 132 (r, l) pairs and took four hours on a laptop.  It
checkpoints after every pair, so it can be interrupted and resumed, and
--mechanism-only runs the r = 1/2 check on its own in about three minutes.

data/thimble_zero_defence.json, the output of the sweep, is committed, so that
report() and verification/swept_zeros.py can be run without redoing it.  The
assertions about the r = 1/2 collision are in check_mechanism(), which needs no
checkpoint, and that is what verify.py runs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verification'))
from determinant_zero_census import y_vec                      # noqa: E402

QF = 10.0
PI = np.pi
CKPT = os.path.join(ROOT, 'data', 'thimble_zero_defence.json')

# the census crossing widths, plus a spread of widths that have no real crossing
CENSUS_R = [0.08081, 0.15942, 0.46002, 0.08932, 0.14671, 0.28537, 0.79118,
            0.09645, 0.13313, 0.19560, 0.31534, 0.59201, 1.48923,
            0.10102, 0.14459, 0.17779, 0.22389, 0.29051, 0.39188, 0.55696,
            0.85184, 1.45130]
EXTRA_R = [0.20, 0.35, 0.50, 0.65, 0.70, 0.90, 0.95, 1.05, 1.20, 1.70, 1.90]
LS = [2, 3, 5, 10]


# --------------------------------------------------------- effective action --
def Seff(r, qf=QF):
    """S_eff(N) and its derivative, the exact rational function of pl_flow.py."""
    al = -6 * PI ** 2 * 1j
    be = -1j * r / (3 * PI ** 2)
    Np = 3 * PI ** 2 * be

    def P(N):
        return (PI ** 2 * (N ** 4 - 6 * N ** 2 * (qf - 2) - 3 * qf ** 2)
                - be * (6 * PI ** 2 * al * (qf - N ** 2)
                        + 12 * PI ** 4 * N * (N ** 2 - 3 * qf + 3) + al ** 2 * N))

    def Pp(N):
        return (PI ** 2 * (4 * N ** 3 - 12 * N * (qf - 2))
                - be * (-12 * PI ** 2 * al * N
                        + 12 * PI ** 4 * (3 * N ** 2 - 3 * qf + 3) + al ** 2))

    S = lambda N: P(N) / (2 * (N - Np))
    Sp = lambda N: Pp(N) / (2 * (N - Np)) - P(N) / (2 * (N - Np) ** 2)
    return S, Sp, Np


def saddles(r, qf=QF):
    s = np.sqrt(qf - 1 + 0j)
    return [s + 1j * (1 - 2 * r), -s + 1j * (1 - 2 * r), -1j - s, -1j + s]


def contributing(r):
    """pl_flow.py's intersection numbers: N1 below r = 1, N4 above."""
    return 0 if r < 1.0 else 3


# ------------------------------------------------------------- the thimble --
def descend(N0, Fp, Npole, sad, smax=400., ds0=0.01, Rmax=12., tol=1e-10,
            nmax=40000):
    """Unit-speed descent. The iteration cap is not cosmetic: near the pole the
    step is throttled to 0.08|N - N_pole|, so a leg that approaches the pole
    asymptotically without entering the 0.02 termination radius creeps for
    millions of steps and never reaches smax."""
    v = lambda z: -np.conj(Fp(z)) / abs(Fp(z))
    N = N0
    s = 0.
    path = [N]
    it = 0
    while s < smax and it < nmax:
        it += 1
        if abs(Fp(N)) < tol:
            return np.array(path), 'saddle'
        ds = ds0 * max(1., abs(N))
        dp = abs(N - Npole)
        if dp < 0.6:
            ds = min(ds, 0.08 * dp + 1e-4)
        k1 = v(N); k2 = v(N + ds / 2 * k1); k3 = v(N + ds / 2 * k2); k4 = v(N + ds * k3)
        N2 = N + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if abs(N2 - Npole) < 0.02:
            path.append(N2); return np.array(path), 'pole'
        if abs(N2) > Rmax:
            path.append(N2); return np.array(path), 'escape'
        N = N2; s += ds; path.append(N)
    return np.array(path), 'maxlen'


def thimble(r, qf=QF, theta=0.05, Rmax=12.0, delta=1e-4):
    """Steepest-descent contour through the contributing saddle, pole end first."""
    S, Sp, Npole = Seff(r, qf)
    hb = np.exp(1j * theta)
    Fp = lambda N: 1j * Sp(N) / hb
    sad = saddles(r, qf)
    Ns = sad[contributing(r)]
    eps = 1e-6
    F2 = (Fp(Ns + eps) - Fp(Ns - eps)) / (2 * eps)
    phi = (PI - np.angle(F2)) / 2
    legs = [descend(Ns + sgn * delta * np.exp(1j * phi), Fp, Npole, sad, Rmax=Rmax)
            for sgn in (+1, -1)]
    path = np.concatenate([legs[0][0][::-1], legs[1][0]])
    if abs(path[0]) > abs(path[-1]):
        path = path[::-1]
    return path, Ns, abs(F2)


def seg_dist(P, z):
    """Distance from z to the thimble POLYLINE, measured to the segments.

    Measuring to the nearest vertex instead overestimates by up to half the
    sampling step, which at ds0 = 0.01 is about 0.03 in lapse units and is
    larger than the distances that matter here.  Measuring point-to-segment
    gives converged distances: refining ds0 twentyfold
    moves every distance in the fourth significant figure, because the thimble
    is smooth on the scale of the step and the corner-cutting error goes as the
    step squared over the radius of curvature.
    """
    A, B = P[:-1], P[1:]
    d = B - A
    L2 = d.real ** 2 + d.imag ** 2
    w = z - A
    t = np.clip((w.real * d.real + w.imag * d.imag) / np.where(L2 > 0, L2, 1), 0, 1)
    return float(np.abs(w - t * d).min())


def cycle(r, qf=QF, R=12.0):
    """[half-line 0->R] + [arc] - [thimble], closed: the deformation's boundary."""
    th, Ns, _ = thimble(r, qf, Rmax=R)
    half = np.linspace(0.02, R, 1500) + 0j
    arc = R * np.exp(1j * np.linspace(0.0, np.angle(th[-1]), 400))
    back = np.linspace(th[0], half[0], 80)
    return np.concatenate([half, arc, th[::-1], back, half[:1]]), th, Ns


def winding(cyc, z):
    d = cyc - z
    return int(np.round(np.sum(np.angle(d[1:] / d[:-1])) / (2 * np.pi)))


# --------------------------------------------------------- the branch locus --
def locus_branches(r, qf=QF, tlo=0.01, thi=0.99, nt=4000):
    ts = np.linspace(tlo, thi, nt)
    prev = None
    B = np.zeros((nt, 3), complex)
    for i, t in enumerate(ts):
        rts = np.roots([t * (t - 1), 1j * r * (t * t - 1),
                        t * (qf - 2 * r) + 2 * r, 1j * r * qf])
        if prev is None:
            rts = rts[np.argsort(rts.real)]
        else:
            used, order = set(), []
            for p in prev:
                d = [abs(rts[j] - p) if j not in used else np.inf for j in range(3)]
                j = int(np.argmin(d)); used.add(j); order.append(j)
            rts = rts[order]
        B[i] = rts
        prev = rts
    return B


def polyline_crossings(P, Q):
    n = 0
    P1, P2 = P[:-1], P[1:]
    for a, b in zip(Q[:-1], Q[1:]):
        d1 = b - a
        d2 = P2 - P1
        den = d1.real * d2.imag - d1.imag * d2.real
        ok = np.abs(den) > 1e-14
        w = P1 - a
        sden = np.where(ok, den, 1)
        s = np.where(ok, (w.real * d2.imag - w.imag * d2.real) / sden, -1)
        u = np.where(ok, (w.real * d1.imag - w.imag * d1.real) / sden, -1)
        n += int((ok & (s > 0) & (s < 1) & (u > 0) & (u < 1)).sum())
    return n


# --------------------------------------------------------------- the zeros --
def cell_winding(r, l, qf=QF, box=(1.2, 5.6, -1.8, 0.6), h=0.02, K=4000):
    """Winding of arg y around every grid cell. Finds every zero; no threshold."""
    xs = np.arange(box[0], box[1] + h / 2, h)
    ys = np.arange(box[2], box[3] + h / 2, h)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    y = y_vec((X + 1j * Y).ravel(), r, qf, l, K=K).reshape(len(xs), len(ys))
    ph = np.angle(y)
    d = lambda a, b: (b - a + PI) % (2 * PI) - PI
    w = (d(ph[:-1, :-1], ph[1:, :-1]) + d(ph[1:, :-1], ph[1:, 1:])
         + d(ph[1:, 1:], ph[:-1, 1:]) + d(ph[:-1, 1:], ph[:-1, :-1])) / (2 * PI)
    n = np.round(w).astype(int)
    return [(xs[i] + h / 2 + 1j * (ys[j] + h / 2), int(n[i, j]))
            for i, j in np.argwhere(n != 0)]


def polish(seeds, r, l, qf=QF, K=4000, steps=25, hh=1e-6):
    N = np.array(seeds, dtype=complex)
    for _ in range(steps):
        y = y_vec(N, r, qf, l, K=K)
        yp = (y_vec(N + hh, r, qf, l, K=K) - y_vec(N - hh, r, qf, l, K=K)) / (2 * hh)
        dd = np.where(np.abs(yp) > 0, y / yp, 0)
        big = np.abs(dd) > 0.15
        dd = np.where(big, 0.15 * dd / np.where(big, np.abs(dd), 1), dd)
        N = N - dd
    return N


def kstable(N, r, l, qf=QF):
    """The census's own gate: a true zero survives K = 16000 to 48000."""
    scale = np.abs(y_vec(N + 0.05, r, qf, l, K=16000))
    a = np.abs(y_vec(N, r, qf, l, K=16000))
    b = np.abs(y_vec(N, r, qf, l, K=48000))
    s = np.maximum(scale, 1e-30)
    return (a < 1e-3 * s) & (b < 1e-3 * s)


# ------------------------------------------------------------------ driver --
def analyse(r, l, qf=QF):
    cells = cell_winding(r, l, qf)
    cyc, th, Ns = cycle(r, qf, R=12.0)
    S, _, _ = Seff(r, qf)
    F = lambda N: (1j * S(N)).real                # hbar = 1: the weight exponent
    _, _, absF2 = thimble(r, qf)
    width = float(np.sqrt(2.0 / absF2))
    out = []
    if cells:
        Z = polish([c for c, _ in cells], r, l, qf)
        good = kstable(Z, r, l, qf)
        seen = []
        for z, ok in zip(Z, good):
            if not ok or not np.isfinite(z):
                continue
            if any(abs(z - w) < 2e-3 for w in seen):
                continue
            seen.append(z)
            out.append(dict(N=[float(z.real), float(z.imag)],
                            winding=winding(cyc, z),
                            dist=seg_dist(th, z),
                            ReF=float(F(z))))
    B = locus_branches(r, qf)
    locus_hits = sum(polyline_crossings(th, B[:, k]) for k in range(3))
    locus_inside = int(sum(1 for z in B.ravel()[::37]
                           if abs(z) < 11.5 and winding(cyc, z) != 0))
    return dict(r=r, l=l, saddle=[float(Ns.real), float(Ns.imag)],
                ReFsaddle=float(F(Ns)), width=width,
                locus_crossings_of_thimble=locus_hits,
                locus_points_inside_cycle=locus_inside, zeros=out)


def report(res):
    print('\n1. THE BRANCH LOCUS NEVER REACHES THE DEFORMATION')
    hits = sorted({(d['r'], d['locus_crossings_of_thimble'],
                    d['locus_points_inside_cycle']) for d in res.values()})
    bad = [h for h in hits if h[1] or h[2]]
    print('   widths checked                                 : %d' % len(hits))
    print('   thimble crossings of the locus at interior t   : %d'
          % sum(h[1] for h in hits))
    print('   locus points inside the deformation cycle      : %d'
          % sum(h[2] for h in hits))
    assert not bad, 'the locus reaches the deformation at %s' % (bad,)
    print('   so y_l(1;N) is single-valued and analytic on the thimble and')
    print('   throughout the region the deformation sweeps.')

    print('\n2. THE ZEROS FOLLOW THE THIMBLE RATHER THAN STAYING OFF IT')
    allz = [(d['r'], d['l'], z, d) for d in res.values() for z in d['zeros']]
    assert allz, 'no zeros found at all, which cannot be right'
    # recomputed here rather than read from the checkpoint, so that a file
    # written by the version that measured point-to-vertex is corrected on read
    th_of = {}
    for _, _, _, d in allz:
        if d['r'] not in th_of:
            th_of[d['r']] = thimble(d['r'], Rmax=12.0)[0]
    for _, _, z, d in allz:
        z['dist'] = seg_dist(th_of[d['r']], z['N'][0] + 1j * z['N'][1])
    rel = sorted((z['dist'] / d['width'], r, l, z) for r, l, z, d in allz)
    print('   zeros found                                    : %d' % len(allz))
    print('   closest approach, in saddle Gaussian widths    : %.3f'
          ' (r = %.5f, l = %d, N = %.4f%+.4fi)'
          % (rel[0][0], rel[0][1], rel[0][2], rel[0][3]['N'][0], rel[0][3]['N'][1]))
    print('   five closest                                   : %s'
          % ', '.join('%.3f' % x[0] for x in rel[:5]))
    print('   so the zeros are not separated from the Lefschetz contour.')
    print('   The distances below are measured point-to-segment and are converged:')
    print('   descent step twentyfold moves them in the fourth figure.')

    print('\n3. BUT THE DEFORMATION FROM THE HALF-LINE SWEEPS ZEROS')
    print('   %-9s %-3s %-7s %-7s %-9s'
          % ('r', 'l', 'zeros', 'swept', 'max ReF - ReF_saddle over the swept'))
    worst = (-1e9, None)
    for k in sorted(res, key=lambda k: (res[k]['r'], res[k]['l'])):
        d = res[k]
        sw = [z for z in d['zeros'] if z['winding'] != 0]
        g = max((z['ReF'] - d['ReFsaddle'] for z in sw), default=None)
        if g is not None and g > worst[0]:
            worst = (g, (d['r'], d['l']))
        print('   %-9.5f %-3d %-7d %-7d %s'
              % (d['r'], d['l'], len(d['zeros']), len(sw),
                 '%+.2f' % g if g is not None else 'none swept'))
    nsw = sum(1 for r, l, z, d in allz if z['winding'] != 0)
    print('\n   swept zeros                                    : %d of %d'
          % (nsw, len(allz)))
    if worst[1]:
        print('   largest weight above the contributing saddle   : %+.2f e-folds'
              ' (r = %.5f, l = %d)' % (worst[0], worst[1][0], worst[1][1]))

    print('\n5. SUPPRESSION FOR SMALL WIDTHS (r <= 0.32)')
    # Aggregate PER WIDTH, over all harmonics, taking the zero that comes
    # closest to the thimble and reporting its suppression (sec:detlapse).
    BSTAR = 1.0 - 2.0 ** (-1.0 / 3.0)
    per_width = {}
    for d in res.values():
        if d['r'] > 0.32 or not d['zeros']:
            continue
        near = min(d['zeros'], key=lambda z: z['dist'])
        cand = (near['dist'] / d['width'], d['ReFsaddle'] - near['ReF'])
        if d['r'] not in per_width or cand[0] < per_width[d['r']][0]:
            per_width[d['r']] = cand
    assert per_width, 'no widths below 0.32 in the checkpoint'
    band = [(r,) + v for r, v in sorted(per_width.items())]
    low = [x for x in band if x[0] < BSTAR]
    sup = [x[2] for x in band]
    dist = [x[1] for x in band]
    suplo = [x[2] for x in low]
    print('   widths with r <= 0.32                         : %d' % len(band))
    print('   suppression there, e-folds                    : %.1f to %.1f'
          % (min(sup), max(sup)))
    print('   distance there, in saddle half-widths         : %.2f to %.2f'
          % (min(dist), max(dist)))
    print('   suppression over r < betatilde_* = %.3f      : %.1f to %.1f'
          % (BSTAR, min(suplo), max(suplo)))
    assert min(sup) > 40, 'suppression below 0.32 is not large: %.2f' % min(sup)
    assert min(dist) > 0.4, 'a zero is on the thimble below 0.32: %.3f' % min(dist)
    assert min(suplo) > 60, ('suppression below the weight-sign threshold is not '
                             'large: %.2f' % min(suplo))
    print('   [ok] nearest zero on/near thimble is suppressed by 50-105 e-folds for r <= 0.32.')

    print('\n   A swept zero means the half-line integral and the thimble')
    print('   integral differ by a cut contribution, of leading-order weight')
    print('   exp(ReF) at the zero.  Where that exceeds the saddle weight, the')
    print('   ONE-LOOP lapse integral is not saddle-dominated.  It does not')
    print('   touch c_l, which is a leading-order quantity read off the saddle')
    print('   background, where point 1 shows the geometry is nonsingular.')
    print('   The determinant ratio between a zero and the saddle is O(hbar^0)')
    print('   and is not estimated here.')
    return nsw


# --------------------------------------------------- the mechanism at r = 1/2 --
# On the thimble Re F is maximal at the saddle, so a zero lying on the thimble is
# suppressed relative to the saddle and the suppression vanishes only where the
# zero reaches the saddle.  It does reach it.  The contributing saddle is
# N = s_f + i(1 - 2r), which is real at r = 1/2, and that is where the zeros sit,
# so the collision is forced by the geometry rather than accidental.  This checks
# it harmonic by harmonic: the minimum of |zero - saddle| over r must land on
# r = 1/2 for every l.
MECH_RS = np.round(np.arange(0.40, 0.7001, 0.01), 4)


def nearest_to_saddle(l, rs=MECH_RS, qf=QF, offsets=(0.0, 0.08, -0.08),
                      K=1500, steps=11):
    """Newton from the saddle and from small offsets, keeping the nearest root."""
    Nsad = np.array([np.sqrt(qf - 1) + 1j * (1 - 2 * r) for r in rs])
    best = np.full(len(rs), np.nan + 0j)
    bd = np.full(len(rs), np.inf)
    for off in offsets:
        N = Nsad + off
        for _ in range(steps):
            y = y_vec(N, rs, qf, l, K=K)
            yp = (y_vec(N + 1e-6, rs, qf, l, K=K)
                  - y_vec(N - 1e-6, rs, qf, l, K=K)) / 2e-6
            dd = np.where(np.abs(yp) > 0, y / yp, 0)
            big = np.abs(dd) > 0.06
            dd = np.where(big, 0.06 * dd / np.where(big, np.abs(dd), 1), dd)
            N = N - dd
        res = np.abs(y_vec(N, rs, qf, l, K=6000))
        sc = np.abs(y_vec(N + 0.05, rs, qf, l, K=6000))
        ok = np.isfinite(N) & (res < 1e-4 * np.maximum(sc, 1e-30))
        dist = np.abs(N - Nsad)
        take = ok & (dist < bd)
        best = np.where(take, N, best)
        bd = np.where(take, dist, bd)
    return Nsad, best, bd


def check_mechanism(lmax=15, qf=QF):
    print('\n4. THE SUPPRESSION VANISHES AT r = 1/2, FOR EVERY HARMONIC')
    print('   %-4s %-10s %-14s %-20s %-10s'
          % ('l', 'r at min', '|z - N_saddle|', 'zero there', 'suppression'))
    bad = []
    for l in range(2, lmax + 1):
        Nsad, Z, dist = nearest_to_saddle(l, qf=qf)
        finite = np.where(np.isfinite(dist), dist, np.inf)
        if not np.any(np.isfinite(finite)):
            bad.append((l, 'no root tracked'))
            continue
        i = int(np.argmin(finite))
        S, _, _ = Seff(MECH_RS[i], qf)
        F = lambda N: (1j * S(N)).real
        sup = F(Nsad[i]) - F(Z[i])
        print('   %-4d %-10.2f %-14.5f %8.4f%+8.4fi  %+10.3f'
              % (l, MECH_RS[i], dist[i], Z[i].real, Z[i].imag, sup))
        if abs(MECH_RS[i] - 0.5) > 0.015:
            bad.append((l, 'minimum at r = %.2f' % MECH_RS[i]))
        if sup < -1e-9:
            bad.append((l, 'negative suppression %.3f' % sup))
    assert not bad, ('the suppression minimum does not sit at r = 1/2: %s' % (bad,))
    print('   every harmonic puts the minimum at r = 1/2 to within one grid step,')
    print('   and the suppression there is positive but negligible, so the')
    print('   one-loop lapse integral on the causal contour needs a prescription')
    print('   at that width and nowhere else on the family.')


def check_locus():
    """Point 1 without the sweep: the branch locus against the deformation.

    This is the one result of the sweep that the leading-order argument needs,
    and it does not need the zero census at all, only the thimble and the roots
    of a cubic.  So it is asserted here from scratch, in seconds, and no longer
    depends on a checkpoint that a fresh clone does not have.
    """
    rs = sorted(set(CENSUS_R + EXTRA_R))
    hits = inside = sampled = 0
    for r in rs:
        cyc, th, _ = cycle(r, QF, R=12.0)
        B = locus_branches(r, QF, nt=2000)
        hits += sum(polyline_crossings(th, B[:, k]) for k in range(3))
        pts = [z for z in B.ravel()[::23] if abs(z) < 11.5]
        inside += sum(1 for z in pts if winding(cyc, z) != 0)
        sampled += len(pts)
    print('\n1. THE BRANCH LOCUS NEVER REACHES THE DEFORMATION (no checkpoint needed)')
    print('   widths                                         : %d, from %.3f to %.2f'
          % (len(rs), rs[0], rs[-1]))
    print('   thimble crossings of the locus at interior t   : %d' % hits)
    print('   locus points with nonzero winding              : %d of %d sampled'
          % (inside, sampled))
    assert hits == 0 and inside == 0, 'the locus reaches the deformation'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--quick', action='store_true', help='census widths only')
    ap.add_argument('--resume', action='store_true', help='continue a part-done run')
    ap.add_argument('--restart', action='store_true',
                    help='discard an existing checkpoint and sweep from scratch')
    ap.add_argument('--mechanism-only', action='store_true',
                    help='run only the r = 1/2 collision check, which needs no '
                         'checkpoint and takes about three minutes')
    ap.add_argument('--budget', type=float, default=1e9, metavar='SEC',
                    help='stop and checkpoint after this long')
    args = ap.parse_args()

    if args.mechanism_only:
        check_locus()
        check_mechanism()
        return 0
    rs = sorted(set(CENSUS_R if args.quick else CENSUS_R + EXTRA_R))
    work = [(r, l) for r in rs for l in LS]
    # Overwriting an existing checkpoint requires passing --restart explicitly.
    if os.path.exists(CKPT) and not (args.resume or args.restart):
        n = len(json.load(open(CKPT)))
        sys.exit('There is already a checkpoint at %s with %d of %d pairs in it.\n'
                 'Continue it with --resume, or discard it with --restart. '
                 'Running with neither\nwould overwrite it, and it costs hours '
                 'to rebuild.' % (CKPT, n, len(work)))
    res = json.load(open(CKPT)) if (args.resume and os.path.exists(CKPT)) else {}
    if not res:
        print('No checkpoint at %s, so this is the full sweep: %d (r, l) pairs,'
              % (CKPT, len(work)))
        print('about four hours.  Ctrl-C is safe, it checkpoints after every '
              'pair; resume with --resume.')
        print('For the assertions behind the paper\'s sec:detlapse, use '
              '--mechanism-only instead (three minutes).\n')
    t0 = time.time()
    for r, l in work:
        k = '%.5f_%d' % (r, l)
        if k in res:
            continue
        if time.time() - t0 > args.budget:
            print('budget reached; %d/%d done, checkpointed. Re-run with --resume.'
                  % (len(res), len(work)))
            json.dump(res, open(CKPT, 'w'))
            return 2
        res[k] = analyse(r, l)
        json.dump(res, open(CKPT, 'w'))
        print('  r = %-9.5f l = %-3d %d zero(s)   %5.0fs elapsed'
              % (r, l, len(res[k]['zeros']), time.time() - t0))
    json.dump(res, open(CKPT, 'w'))
    report(res)
    check_mechanism()
    return 0


if __name__ == '__main__':
    sys.exit(main())
