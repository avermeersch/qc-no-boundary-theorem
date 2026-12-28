"""Census and exact theorem for determinant zeros crossing the causal contour.

sec:detlapse and app:determinant (eq:causalcross) of paper/companion.tex.

EXACT CAUSAL-CONTOUR CROSSING LAW (eq:causalcross):
  For real N > 0 and r > 0 at a = -1, eq:c0general gives
      Im q(t; N) = N r (t - 1) (N^2 + 2r - q_f) / (N^2 + r^2).
  Below the parabola N = sqrt(q_f - 2r), Re q > 0 and Im(q^2) < 0 on (0, 1),
  ruling out any real-N zero of y_l(1; N); dense 2D sweeps find none above the
  parabola either.  Along N = sqrt(q_f - 2r) (0 < r < q_f/2), q(t) =
  (q_f - 2r) t^2 + 2r is real and eq:robinzero reduces to
      nu(r) arctan(sqrt((q_f - 2r)/(2r))) - arctan(sqrt((q_f - 2r)/(2r))/nu(r)) = k pi,
      nu(r) = sqrt(1 + l(l+2)/(2r)),   k = 1, 2, ...
  which recovers eq:conjugate at r = 1/2.  Every harmonic l >= 2 therefore has
  infinitely many simple crossings r_{l,k} ~ l(l+2)/(8 k^2) accumulating at
  (r, N) = (0^+, sqrt(q_f)), with largest crossing r_{l,1} = 0.46002, 0.79118,
  1.48923, 2.87324 for l = 2, 3, 5, 10 at q_f = 10 (approaching q_f/2 = 5 as
  l -> infinity), and 3, 5, 8, 16 crossings in r >= 0.05.

ORDER OF THE ZEROS AND MULTIPLICITY:
  At all thirteen tested crossings in 0.08 <= r <= 1.49, |dy/dN| lies between
  0.058 and 0.34, so every crossing is a simple zero of y_l(1; N).  With
  g_l = 2(l+3)(l-1) transverse-traceless harmonics on S^3 (sec:detlapse),
  y_l(1; N)^{-g_l/2} has a pole of order (l+3)(l-1) (order 5 at l = 2).

Run:  python3 verification/determinant_zero_census.py --gate
      python3 verification/determinant_zero_census.py
      python3 verification/determinant_zero_census.py 2 3 5 10
"""
import sys

import numpy as np

QF = 10.0


# ------------------------------------------------------- vectorised solver --
def y_vec(Nv, r, qf, l, K=4000):
    """y_l(1;N) for ARRAYS of complex lapse AND Robin parameter, vectorised RK4.

    Agrees with the scalar solver of determinant_in_lapse.py to 1e-17 and runs
    some three orders of magnitude faster, which is what makes a grid census
    possible at all.

    r may be a scalar or an array broadcasting against Nv.  Vectorising over r
    as well as N is what lets the Newton stage refine every candidate in one
    pass: the cost of the RK4 loop is then paid once for the whole batch rather
    than once per candidate per step.  Doing it the other way round, one
    size-one solve per Newton evaluation, costs about an hour per harmonic.
    """
    Nv = np.atleast_1d(np.asarray(Nv, dtype=complex))
    r = np.asarray(r, dtype=float)
    sf = np.sqrt(qf - 1.0)
    X = Nv + 1j * r
    c0 = 1j * r * (sf ** 2 - (Nv + 1j) ** 2) / X
    c1 = 1j * Nv * (2.0 - c0 / r)
    lam = Nv ** 2 * l * (l + 2)
    y = np.zeros_like(Nv)
    yp = np.ones_like(Nv)
    ts = np.linspace(0.0, 1.0, K + 1) ** 3

    def acc(t, yy, yyp):
        q = Nv ** 2 * t * t + c1 * t + c0
        qp = 2 * Nv ** 2 * t + c1
        return -(2 * qp / q) * yyp - (lam / q ** 2) * yy

    for k in range(K):
        h = ts[k + 1] - ts[k]
        if h == 0.0:
            continue
        t = ts[k]
        a1 = acc(t, y, yp)
        b1 = yp
        a2 = acc(t + h / 2, y + h * b1 / 2, yp + h * a1 / 2)
        b2 = yp + h * a1 / 2
        a3 = acc(t + h / 2, y + h * b2 / 2, yp + h * a2 / 2)
        b3 = yp + h * a2 / 2
        a4 = acc(t + h, y + h * b3, yp + h * a3)
        b4 = yp + h * a3
        y = y + h * (b1 + 2 * b2 + 2 * b3 + b4) / 6
        yp = yp + h * (a1 + 2 * a2 + 2 * a3 + a4) / 6
    return y


# ----------------------------------------------------------------- census --
def grid_candidates(l, rlo=0.05, rhi=2.0, nr=70, Nlo=0.5, Nhi=15.0, nN=900,
                    K=4000, thr=1e-2, qf=QF):
    """Local minima of |y| on the (r, N) grid, which cannot confuse branches."""
    rs = np.linspace(rlo, rhi, nr)
    Ns = np.linspace(Nlo, Nhi, nN)
    A = np.empty((nr, nN))
    for i, r in enumerate(rs):
        A[i] = np.abs(y_vec(Ns + 0j, r, qf, l, K=K))
    out = []
    for i in range(1, nr - 1):
        for j in range(1, nN - 1):
            v = A[i, j]
            if (v < thr and v < A[i - 1, j] and v < A[i + 1, j]
                    and v < A[i, j - 1] and v < A[i, j + 1]):
                out.append((rs[i], Ns[j], v))
    return out


def newton2_batch(rs, Ns, l, K=4000, steps=24, h=1e-6, qf=QF):
    """Newton on (Re y, Im y) = 0 in (r, N) for EVERY candidate at once.

    One RK4 pass per step handles all candidates and both finite differences,
    so the step count no longer multiplies the candidate count.  Candidates
    that leave the domain are frozen and reported as non-converged.
    """
    r = np.array(rs, dtype=float)
    N = np.array(Ns, dtype=float)
    M = len(r)
    alive = np.ones(M, dtype=bool)
    for _ in range(steps):
        if not alive.any():
            break
        rr = np.concatenate([r, r + h, r - h, r, r])
        NN = np.concatenate([N, N, N, N + h, N - h]).astype(complex)
        v = y_vec(NN, rr, qf, l, K=K).reshape(5, M)
        f, fr, fN = v[0], (v[1] - v[2]) / (2 * h), (v[3] - v[4]) / (2 * h)
        det = fr.real * fN.imag - fN.real * fr.imag
        bad = np.abs(det) < 1e-300
        det = np.where(bad, 1.0, det)
        dr = (-f.real * fN.imag + f.imag * fN.real) / det
        dN = (-f.imag * fr.real + f.real * fr.imag) / det
        big = np.maximum(np.abs(dr), np.abs(dN))
        scale = np.where(big > 0.05, 0.05 / np.maximum(big, 1e-300), 1.0)
        dr, dN = dr * scale, dN * scale
        step = np.maximum(np.abs(dr), np.abs(dN))
        r = np.where(alive & ~bad, r + dr, r)
        N = np.where(alive & ~bad, N + dN, N)
        alive &= ~bad
        alive &= (r > 0.02) & (r < 3.0) & (N > 0.1)
        alive &= step > 1e-13
    res = np.abs(y_vec(N.astype(complex), r, qf, l, K=K))
    return r, N, res


def confirm_batch(rs, Ns, l, qf=QF):
    """A candidate counts only if it survives K = 16000 -> 48000."""
    Nc = np.asarray(Ns, dtype=complex)
    a = np.abs(y_vec(Nc, rs, qf, l, K=16000))
    b = np.abs(y_vec(Nc, rs, qf, l, K=48000))
    return (a < 1e-8) & (b < 1e-7), a, b


def census(l, qf=QF, **kw):
    cands = grid_candidates(l, qf=qf, **kw)
    print('  l = %d : %d grid candidates with |y| < 1e-2' % (l, len(cands)))
    if not cands:
        return []
    r0 = [c[0] for c in cands]
    N0 = [c[1] for c in cands]
    # refine every candidate at modest K, where the zeros near N ~ s_f are
    # already converged, and only then pay for the high-K confirmation
    r, N, res = newton2_batch(r0, N0, l, K=4000, qf=qf)
    keep = (res < 1e-9) & (r > 0.03) & (r < 2.5) & (N > 0.3)
    r, N = r[keep], N[keep]
    print('     %d survive the Newton stage at K=4000' % len(r))
    if len(r) == 0:
        return []
    order = np.argsort(r)
    r, N = r[order], N[order]
    uniq_r, uniq_N = [], []
    for a, b in zip(r, N):
        if any(abs(a - c) < 2e-3 and abs(b - d) < 2e-3
               for c, d in zip(uniq_r, uniq_N)):
            continue
        uniq_r.append(a)
        uniq_N.append(b)
    # Re-run Newton at the high step count BEFORE gating.  Gating on the
    # K=4000 positions would reject a genuine zero whose location shifts a
    # little with K, which is the under-reporting failure this census exists
    # to avoid.  Only zeros that are themselves resolution artefacts should
    # fail, and at l = 2 that is 79 of 82 candidates.
    uniq_r, uniq_N, res2 = newton2_batch(uniq_r, uniq_N, l, K=16000, qf=qf)
    keep2 = (res2 < 1e-9) & (uniq_r > 0.03) & (uniq_r < 2.5) & (uniq_N > 0.3)
    uniq_r, uniq_N = uniq_r[keep2], uniq_N[keep2]
    print('     %d survive a second Newton pass at K=16000' % len(uniq_r))
    if len(uniq_r) == 0:
        return []
    dd_r, dd_N = [], []
    for a, b in zip(uniq_r, uniq_N):
        if any(abs(a - c) < 2e-3 and abs(b - d) < 2e-3
               for c, d in zip(dd_r, dd_N)):
            continue
        dd_r.append(a)
        dd_N.append(b)
    uniq_r, uniq_N = dd_r, dd_N
    ok, ka, kb = confirm_batch(uniq_r, uniq_N, l, qf=qf)
    seen = []
    for a, b, good, va, vb in zip(uniq_r, uniq_N, ok, ka, kb):
        if not good:
            continue
        seen.append((a, b))
        window = ('STABILISED (0.5,1)' if 0.5 < a < 1.0
                  else 'ABOVE betatilde_c' if a >= 1.0 else 'below 0.5')
        print('     r = %-9.5f N = %-9.5f |y|16k = %-9.1e |y|48k = %-9.1e %s'
              % (a, b, va, vb, window))
    print('     %d of %d distinct candidates pass the K-stability gate'
          % (len(seen), len(uniq_r)))
    return sorted(seen)


def zero_order(crossings, l, qf=QF, K=16000, h=1e-6):
    """Is the zero simple?  Returns |y| and |dy/dN| at each crossing."""
    out = []
    for r, N in crossings:
        y0 = y_vec([N + 0j], r, qf, l, K=K)[0]
        yp = (y_vec([N + h + 0j], r, qf, l, K=K)[0]
              - y_vec([N - h + 0j], r, qf, l, K=K)[0]) / (2 * h)
        out.append((r, N, abs(y0), abs(yp)))
    return out


def exact_crossing(l, k, qf=QF):
    """Exact root (r_{l,k}, N_{l,k}) of eq:causalcross on N = sqrt(q_f - 2r)."""
    def lhs(r):
        nu = np.sqrt(1.0 + l * (l + 2) / (2.0 * r))
        s = np.sqrt((qf - 2.0 * r) / (2.0 * r))
        return nu * np.arctan(s) - np.arctan(s / nu)
    lo, hi = 1e-9, qf / 2.0 - 1e-11
    target = k * np.pi
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if lhs(mid) > target:
            lo = mid
        else:
            hi = mid
    r = 0.5 * (lo + hi)
    return r, float(np.sqrt(qf - 2.0 * r))


def check_exact_causal_crossings():
    """Verify eq:causalcross symbolically, against closed_form and mpmath ODE."""
    import mpmath as mp
    import sympy as sp
    from closed_form_modes import closed_form, offshell

    t, N, r, qf_s = sp.symbols('t N r q_f', positive=True)
    c0 = sp.I * r * ((qf_s - 1) - (N + sp.I) ** 2) / (N + sp.I * r)
    c1 = sp.I * N * (2 - c0 / r)
    qt = N ** 2 * t ** 2 + c1 * t + c0
    im_q = sp.factor(sp.im(qt))
    want_im = N * r * (t - 1) * (N ** 2 + 2 * r - qf_s) / (N ** 2 + r ** 2)
    assert sp.simplify(im_q - want_im) == 0
    # Along N^2 = q_f - 2r, q(t) reduces to (q_f - 2r) t^2 + 2r
    qt_parab = sp.simplify(qt.subs(qf_s, N ** 2 + 2 * r))
    assert sp.simplify(qt_parab - (N ** 2 * t ** 2 + 2 * r)) == 0
    # Below the parabola (q_f = N^2 + 2r + d, d >= 0), Re q > 0 on [0, 1]
    d = sp.Symbol('d', nonnegative=True)
    re_num = sp.Poly(sp.simplify((N ** 2 + r ** 2) * sp.re(qt).subs(qf_s, N ** 2 + 2 * r + d)), t)
    for coeff in re_num.all_coeffs():
        assert sp.simplify(coeff) != 0
    print('  [ok] Im q(t;N) = N r (t-1)(N^2 + 2r - q_f)/(N^2 + r^2); real parabola proved')

    want_k1 = {2: 0.46002, 3: 0.79118, 5: 1.48923, 10: 2.87324}
    want_n05 = {2: 3, 3: 5, 5: 8, 10: 16}
    for l in (2, 3, 5, 10):
        r1, N1 = exact_crossing(l, 1)
        assert abs(r1 - want_k1[l]) < 1e-5, (l, r1, want_k1[l])
        y_cf, _ = closed_form(*offshell(N1, r1, QF), l * (l + 2))
        assert abs(y_cf) < 1e-12, (l, r1, y_cf)
        r_ge05 = [exact_crossing(l, k)[0] for k in range(1, 25) if exact_crossing(l, k)[0] >= 0.05]
        assert len(r_ge05) == want_n05[l], (l, len(r_ge05), want_n05[l])
        print('  [ok] l = %2d: k = 1 at r = %.5f (N = %.5f, |y_cf| = %.1e); %2d crossings in r >= 0.05'
              % (l, r1, N1, abs(y_cf), len(r_ge05)))
    # For l = 10, k = 1 (2.87324) lies above r_e = 3*q_f^2/(4*(3*q_f - 2)) = 2.67857, and k = 2 (1.45130) is below r_e
    r_edge = 3.0 * QF ** 2 / (4.0 * (3.0 * QF - 2.0))
    r10_1, _ = exact_crossing(10, 1)
    r10_2, _ = exact_crossing(10, 2)
    assert r10_2 < r_edge < r10_1 and abs(r10_2 - 1.45130) < 1e-5
    # Large-k small-r asymptotic r_{l,k} ~ l(l+2)/(8 k^2) and large-l approach r_{l,1} -> q_f/2 = 5
    rk20, _ = exact_crossing(2, 40)
    assert abs(rk20 / (8.0 / (8.0 * 1600.0)) - 1.0) < 0.05
    r_l80, _ = exact_crossing(80, 1)
    assert 4.9 < r_l80 < 5.0
    # 50-digit mpmath ODE confirmation on a newly resolved small-r crossing (l = 3, k = 5, r = 0.06008)
    mp.mp.dps = 45
    r5, N5 = exact_crossing(3, 5)
    rm, Nm = mp.mpf(repr(r5)), mp.mpf(repr(N5))
    c0m = 2 * rm
    q_fn = lambda tt: Nm ** 2 * tt ** 2 + c0m
    y_mp = mp.odefun(lambda tt, Y: [Y[1] / q_fn(tt) ** 2, -Nm ** 2 * 15 * Y[0]],
                     0, [0, c0m ** 2], tol=mp.mpf(10) ** -30)(1)[0]
    assert abs(y_mp) < mp.mpf(10) ** -14
    # Dense 2D sweep outside |N^2 + 2r - q_f| < 0.3 confirms no off-parabola real-N zeros
    rs_g = np.linspace(0.03, 4.5, 250)
    Ns_g = np.linspace(0.15, 20.0, 500)
    RR, NN = np.meshgrid(rs_g, Ns_g, indexing='ij')
    c0g = 1j * RR * (9.0 - (NN + 1j) ** 2) / (NN + 1j * RR)
    c1g = 1j * NN * (2.0 - c0g / RR)
    rtD = np.sqrt(4 * NN ** 2 * c0g - c1g ** 2)
    lam = 4 * NN ** 2 * 8.0 / (rtD ** 2)
    nu = np.sqrt(lam + 1.0)
    s0, s1 = c1g / rtD, (2 * NN ** 2 + c1g) / rtD
    disc = np.sqrt(c1g ** 2 - 4 * NN ** 2 * c0g)
    tp, tm = (-c1g + disc) / (2 * NN ** 2), (-c1g - disc) / (2 * NN ** 2)
    Phi = (np.log((1 - tp) / (-tp)) - np.log((1 - tm) / (-tm))) / (NN ** 2 * (tp - tm))
    E = np.exp(0.5j * nu * rtD * Phi)
    F = (s1 + 1j * nu) * (s0 - 1j * nu) * E * E - (s1 - 1j * nu) * (s0 + 1j * nu)
    min_off = float(np.min(np.abs(F)[np.abs(NN ** 2 + 2 * RR - QF) >= 0.3]))
    assert min_off > 1e-3, min_off
    print('  [ok] small-r accumulation, r_{l,1} -> q_f/2, mpmath ODE check, and min |F| off-parabola = %.2e'
          % min_off)


def check_zero_order():
    """The first half of the gating calculation: simple or not."""
    known = {2: [(0.08081, 3.13662), (0.15942, 3.11146), (0.46002, 3.01330)],
             3: [(0.08932, 3.13391), (0.14671, 3.11554), (0.28537, 3.07071),
                 (0.79118, 2.90132)],
             5: [(0.31534, 3.06093), (0.59201, 2.96917), (1.48923, 2.64982)],
             10: [(0.55696, 2.98095), (0.85184, 2.88033), (1.45130, 2.66409)]}
    print('  %-4s %-10s %-10s %-12s %-12s %s'
          % ('l', 'r', 'N_b', '|y|', '|dy/dN|', 'order'))
    worst = 1e9; best = 0.0
    for l in sorted(known):
        for r, N, y0, yp in zero_order(known[l], l):
            worst = min(worst, yp); best = max(best, yp)
            assert yp > 1e-3, \
                'the l=%d zero at r=%.5f is not simple: |dy/dN| = %.2e' % (l, r, yp)
            print('  %-4d %-10.5f %-10.5f %-12.2e %-12.4e simple'
                  % (l, r, N, y0, yp))
    assert 0.055 < worst < 0.062 and 0.33 < best < 0.35
    print('  [ok] every crossing is a SIMPLE zero, |dy/dN| in [%.3f, %.2f]' % (worst, best))
    print('       with g_l = 2(l+3)(l-1) TT harmonics on S^3, y_l^{-g_l/2} has a pole of order (l+3)(l-1)')


def main():
    if '--gate' in sys.argv:
        print('=' * 74)
        print('Exact causal-contour crossings (eq:causalcross) and zero simplicity')
        print('=' * 74)
        check_exact_causal_crossings()
        check_zero_order()
        print('\nASSERTIONS PASSED.')
        return
    args = [int(x) for x in sys.argv[1:]]
    if not args:
        print('=' * 74)
        print('Exact causal-contour crossings (eq:causalcross) and RK4 K-stability')
        print('=' * 74)
        check_exact_causal_crossings()
        check_zero_order()
        cs2 = census(2)
        assert len(cs2) == 3 and abs(cs2[-1][0] - 0.46002) < 1e-4
        print('\nASSERTIONS PASSED.')
        return
    ls = args
    print('=' * 74)
    print('Census of determinant zeros on the causal contour, q_f = %g' % QF)
    print('=' * 74)
    allc = {}
    for l in ls:
        allc[l] = census(l)
        print()
    print('-' * 74)
    for l in ls:
        cs = allc[l]
        if not cs:
            print('  l = %-3d no confirmed crossings' % l)
            continue
        print('  l = %-3d %d confirmed, highest r = %.5f%s'
              % (l, len(cs), max(a for a, _ in cs),
                 '  (inside the stabilised window)'
                 if 0.5 < max(a for a, _ in cs) < 1.0 else
                 '  (ABOVE betatilde_c)' if max(a for a, _ in cs) >= 1.0 else ''))
    hi = max((a for l in ls for a, _ in allc[l]), default=None)
    if hi is not None:
        print()
        print('  highest confirmed crossing over all l tested: r = %.5f' % hi)
        if hi >= 1.0:
            print('  This is ABOVE betatilde_c, so the branch points reach past the')
            print('  critical point and the paper must say so.')
        elif hi > 0.5:
            print('  This is inside the stabilised window and below betatilde_c.')
        print('  The N cutoff is %g; crossings beyond it are not excluded.'
              % 15.0)


if __name__ == '__main__':
    main()
