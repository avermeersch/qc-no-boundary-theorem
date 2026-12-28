"""Uniqueness of the u = 0 sign change and conjugate points of the real bounce.

sec:flip and app:derivations of paper/companion.tex.  Proves that c_l(u) changes
sign only at u = 0 for phi(0) = 0 (via the straight-t integral identity for
massless modes, and via the L-shaped s-contour in step (8) for massive/non-
minimally coupled scalars with M^2 = (m^2 + 12 xi H^2)/H^2 >= 0), and locates
the discrete final sizes q_f where the real bounce has a conjugate point
(eq:conjugate).  (For normalizable Gaussian/vacuum Robin data, strict stability
on -1 < u <= 0 follows analytically from eq:generalT--eq:rhogeneral.)

1. THE IDENTITY.  Multiplying (q^2 y')' = -N^2 L^2 y by conj(y)/N and integrating
   with y(0) = 0,

       c_l |y_l(1)|^2 = pi^2 int_0^1 [ L^2 Im(N) |y|^2 - Im(q^2/N) |y'|^2 ] dt .

2. THE SIGN.  With u = 1 - 2r = Im N and q = (N t - i u)^2 + 1,

       |N|^2 Im(q^2/N) = -u G,
       G = R^2 + 4 R s_f^2 t (1-t) - 4 s_f^2 t^2 u^2 (1-t)^2,
       R = s_f^2 t^2 + 1 - u^2 (1-t)^2 .

   dG/d(u^2) = -(1-t)^2 (2R + 4 s_f^2 t) <= 0, so on 0 < u < 1 G exceeds its
   value at u = 1, which is t^2 [rho^2 + 4 rho s_f^2 (1-t) - 4 s_f^2 (1-t)^2]
   with rho = 2 + (s_f^2 - 1) t >= 2 - t > 1 - t, hence >= t^2 rho^2 >= 0.  So
   G > 0 and the integrand is positive.

3. THE THEOREM.  For every l, every q_f > 1 and every 0 < r < 1/2: y_l(1) != 0
   (else the left side vanishes while the right does not) and c_l > 0.  By the
   antisymmetry c_l < 0 on (1/2, 1), and the frozen value above r = 1 is
   negative, so the family has exactly one sign change.

4. THE EXCEPTION AT r = 1/2.  There the problem is real, the identity is empty,
   and y_l(1) CAN vanish: the real bounce has a conjugate point in harmonic l
   at the final sizes solving

       (l+1) arctan(s_f) - arctan(s_f/(l+1)) = k pi,   k = 1 .. ceil(l/2) - 1 .

   None for l <= 2, one for l = 3, two for l = 5, four for l = 10.  At such a
   final size c_l goes through a simple POLE at r = 1/2 rather than a zero.  It
   still changes sign there and is still antisymmetric, so the threshold does
   not move, but "every mode is marginal at the bounce" is false there.

Run:  python3 verification/unique_crossing.py
"""
import math
import sys

import numpy as np
import sympy as sp

PI = np.pi


def background(r, qf):
    sf = math.sqrt(qf - 1.0)
    u = 1 - 2 * r
    N = sf + 1j * u
    q = lambda t: N ** 2 * t ** 2 - 2j * u * N * t + (1 - u * u)
    qd = lambda t: 2 * N ** 2 * t - 2j * u * N
    return N, q, qd, u


def solve_path(r, qf, l, K=20000):
    """RK4 for the mode equation, keeping the whole path for the integral."""
    N, q, qd, u = background(r, qf)
    L2 = l * (l + 2)
    f = lambda t, y, yp: -(2 * qd(t) / q(t)) * yp - N ** 2 * L2 / q(t) ** 2 * y
    ts = np.linspace(0, 1, K + 1)
    h = 1.0 / K
    Y = np.zeros(K + 1, complex)
    Yp = np.zeros(K + 1, complex)
    y, yp = 0j, 1 + 0j
    Yp[0] = yp
    for k in range(K):
        t = ts[k]
        a1 = f(t, y, yp); b1 = yp
        a2 = f(t + h / 2, y + h * b1 / 2, yp + h * a1 / 2); b2 = yp + h * a1 / 2
        a3 = f(t + h / 2, y + h * b2 / 2, yp + h * a2 / 2); b3 = yp + h * a2 / 2
        a4 = f(t + h, y + h * b3, yp + h * a3); b4 = yp + h * a3
        y += h * (b1 + 2 * b2 + 2 * b3 + b4) / 6
        yp += h * (a1 + 2 * a2 + 2 * a3 + a4) / 6
        Y[k + 1], Yp[k + 1] = y, yp
    return ts, Y, Yp, N, q, L2


def simpson(fv, h):
    return h / 3 * (fv[0] + fv[-1] + 4 * fv[1:-1:2].sum() + 2 * fv[2:-1:2].sum())


def check_algebra():
    """The three algebraic steps of the sign argument, symbolically."""
    t, u, s = sp.symbols('t u s_f', positive=True)
    N = s + sp.I * u
    q = N ** 2 * t ** 2 - 2 * sp.I * u * N * t + (1 - u ** 2)
    R = s ** 2 * t ** 2 + 1 - u ** 2 * (1 - t) ** 2
    G = R ** 2 + 4 * R * s ** 2 * t * (1 - t) - 4 * s ** 2 * t ** 2 * u ** 2 * (1 - t) ** 2
    assert sp.simplify(sp.im(sp.expand(q ** 2 * sp.conjugate(N))) + u * G) == 0, \
        '|N|^2 Im(q^2/N) is not -u G'
    U2 = sp.symbols('U2', positive=True)
    assert sp.simplify(sp.diff(G.subs(u ** 2, U2), U2)
                       + (1 - t) ** 2 * (2 * R.subs(u ** 2, U2) + 4 * s ** 2 * t)) == 0, \
        'dG/d(u^2) is not -(1-t)^2 (2R + 4 s_f^2 t)'
    rho = 2 + (s ** 2 - 1) * t
    assert sp.simplify(G.subs(u, 1) - t ** 2 * (rho ** 2 + 4 * rho * s ** 2 * (1 - t)
                                                - 4 * s ** 2 * (1 - t) ** 2)) == 0, \
        'G at u = 1 does not factor as claimed'
    print('  [ok] |N|^2 Im(q^2/N) = -u G, dG/d(u^2) <= 0, and G(u=1) >= t^2 rho^2,')
    print('       all three symbolically')


def check_sign_grid():
    """The proof says Im(q^2/N) < 0. Look for a counterexample anyway."""
    worst = -np.inf
    n = 0
    t = np.linspace(0, 1, 2001)
    for qf in (1.01, 1.5, 2, 4, 10, 40, 400, 1e4):
        for u in np.linspace(0.001, 0.999, 400):
            N, q, _, _ = background((1 - u) / 2, qf)
            worst = max(worst, float((q(t) ** 2 / N).imag.max()))
            n += len(t)
    assert worst < 0, 'Im(q^2/N) is not negative everywhere: max %.3e' % worst
    print('  [ok] Im(q^2/N) < 0 at %d points, eight final sizes from 1.01 to 1e4;'
          % n)
    print('       largest value %.1e' % worst)


def check_identity():
    """The identity must reproduce c_l computed the ordinary way."""
    worst = 0.0
    for qf, r, l in [(10, 0.3, 2), (10, 0.45, 2), (10, 0.1, 5), (4, 0.25, 3),
                     (40, 0.4, 10), (10, 0.3, 1)]:
        ts, Y, Yp, N, q, L2 = solve_path(r, qf, l)
        direct = (1j * PI ** 2 * qf ** 2 * Yp[-1] / (N * Y[-1])).real
        integrand = L2 * N.imag * np.abs(Y) ** 2 - (q(ts) ** 2 / N).imag * np.abs(Yp) ** 2
        assert integrand.min() >= 0, 'integrand negative at qf=%g r=%g l=%d' % (qf, r, l)
        ident = PI ** 2 * simpson(integrand, ts[1] - ts[0]) / abs(Y[-1]) ** 2
        worst = max(worst, abs(direct - ident) / abs(direct))
        assert direct > 0, 'c_l not positive below 1/2 at qf=%g r=%g l=%d' % (qf, r, l)
    assert worst < 1e-10, 'identity fails: %.2e' % worst
    print('  [ok] the identity reproduces c_l at six (q_f, r, l), worst %.1e,' % worst)
    print('       with a nonnegative integrand and c_l > 0 in every case')


def y_half(qf, l, K=6000):
    """y_l(1) at r = 1/2, where everything is real."""
    sf2 = qf - 1.0
    L2 = l * (l + 2)
    f = lambda t, y, yp: (-(4 * sf2 * t / (sf2 * t * t + 1)) * yp
                          - sf2 * L2 / (sf2 * t * t + 1) ** 2 * y)
    y, yp, h = 0.0, 1.0, 1.0 / K
    for k in range(K):
        t = k * h
        a1 = f(t, y, yp); b1 = yp
        a2 = f(t + h / 2, y + h * b1 / 2, yp + h * a1 / 2); b2 = yp + h * a1 / 2
        a3 = f(t + h / 2, y + h * b2 / 2, yp + h * a2 / 2); b3 = yp + h * a2 / 2
        a4 = f(t + h, y + h * b3, yp + h * a3); b4 = yp + h * a3
        y += h * (b1 + 2 * b2 + 2 * b3 + b4) / 6
        yp += h * (a1 + 2 * a2 + 2 * a3 + a4) / 6
    return y


def conjugate_sizes(l):
    """Final sizes solving (l+1) atan(s) - atan(s/(l+1)) = k pi."""
    out = []
    g = lambda s: (l + 1) * math.atan(s) - math.atan(s / (l + 1))
    for k in range(1, math.ceil(l / 2)):
        lo, hi = 1e-9, 1e9
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            if g(mid) < k * PI:
                lo = mid
            else:
                hi = mid
        out.append(1 + lo * lo)
    return out


def check_conjugate_points():
    print('  conjugate points of the real bounce, from the closed form:')
    for l in (1, 2, 3, 5, 10):
        sizes = conjugate_sizes(l)
        assert len(sizes) == math.ceil(l / 2) - 1
        for qf in sizes:
            scale = abs(y_half(qf * 1.05, l)) + abs(y_half(qf * 0.95, l))
            res = abs(y_half(qf, l))
            assert res < 1e-6 * scale, \
                'y_%d(1) != 0 at the predicted q_f = %.6f: %.2e' % (l, qf, res)
        print('    l = %-2d  %d  %s' % (l, len(sizes),
                                         ', '.join('%.4f' % q for q in sizes) or '-'))
    # the values quoted in the paper's app:derivations
    quoted = {3: [2.3246], 5: [1.3596, 4.8590], 10: [None, None, None, 6.3042]}
    for l, want in quoted.items():
        got = conjugate_sizes(l)
        assert len(got) == len(want)
        for g, w in zip(got, want):
            assert w is None or abs(g - w) < 5e-5, 'l=%d: %.5f against quoted %s' % (l, g, w)
    print('  [ok] y_l(1) vanishes at r = 1/2 at every predicted final size, and the')
    print('       count is ceil(l/2) - 1')
    # the working value q_f = 10 is not one of them for the harmonics the paper uses
    used = list(range(1, 21)) + [32, 50]            # every harmonic the paper computes at
    near = min((abs(q - 10.0), l, q) for l in used for q in conjugate_sizes(l))
    assert near[0] > 0.4, 'q_f = 10 is close to a conjugate size: l=%d, q_f=%.4f' % near[1:]
    print('  [ok] q_f = 10 is not a conjugate size for any harmonic the paper uses;')
    print('       the nearest is l = %d at q_f = %.3f' % near[1:])


def check_pole():
    """At a conjugate size c_l has a simple pole at r = 1/2, not a zero."""
    l = 5
    qf = conjugate_sizes(l)[1]
    vals = {}
    for d in (1e-2, 1e-3):
        for sgn in (-1, +1):
            r = 0.5 + sgn * d
            ts, Y, Yp, N, q, L2 = solve_path(r, qf, l, K=8000)
            vals[(sgn, d)] = (1j * PI ** 2 * qf ** 2 * Yp[-1] / (N * Y[-1])).real
    assert vals[(-1, 1e-2)] > 0 > vals[(+1, 1e-2)]
    assert abs(vals[(-1, 1e-3)] + vals[(+1, 1e-3)]) < 1e-6 * abs(vals[(-1, 1e-3)])
    ratio = vals[(-1, 1e-3)] / vals[(-1, 1e-2)]
    assert 9.5 < ratio < 10.5, 'not a simple pole: ratio %.3f' % ratio
    print('  [ok] l = 5 at q_f = %.4f: c_5 = %+.0f, %+.0f at r = 1/2 -+ 0.001,'
          % (qf, vals[(-1, 1e-3)], vals[(+1, 1e-3)]))
    print('       growing tenfold per decade towards 1/2: a simple pole, antisymmetric')


def check_enhancement():
    """Even harmonics approach a conjugate point as q_f grows; odd ones do not."""
    def c_of(r, qf, l):
        ts, Y, Yp, N, q, L2 = solve_path(r, qf, l, K=4000)
        return (1j * PI ** 2 * qf ** 2 * Yp[-1] / (N * Y[-1])).real

    def peak(l, qf):
        rs = np.linspace(0.30, 0.499, 60)
        v = [c_of(r, qf, l) for r in rs]
        i = int(np.argmax(v))
        if i == 0:
            return None                       # largest at the edge: no interior peak
        lo, hi = rs[i - 1], rs[min(i + 1, len(rs) - 1)]
        for _ in range(40):
            a = lo + 0.382 * (hi - lo); b = lo + 0.618 * (hi - lo)
            if c_of(a, qf, l) < c_of(b, qf, l):
                lo = a
            else:
                hi = b
        frozen = PI ** 2 * l * (l + 1) * (l + 2) * qf / (qf + l * (l + 2))
        return c_of(0.5 * (lo + hi), qf, l) / frozen

    p10, p40 = peak(2, 10), peak(2, 40)
    assert abs(p10 - 2.84) < 0.01 and abs(p40 - 17.5) < 0.1, (p10, p40)
    assert peak(3, 10) is None and peak(3, 40) is None, 'c_3 has a flanking peak'
    # Symbolic proof: max_{x > 0} (x^2 - 1)/(x^2 - 2 x cos(2 Phi) + 1) = 1/|sin(2 Phi)| iff cos(2 Phi) > 0
    x_s, c_s = sp.symbols('x c', positive=True)
    rat = (x_s ** 2 - 1) / (x_s ** 2 - 2 * c_s * x_s + 1)
    crit = sp.solve(sp.diff(rat, x_s), x_s)
    s_s = sp.sqrt(1 - c_s ** 2)
    val_at_crit = sp.simplify(rat.subs(x_s, (1 + s_s) / c_s))
    assert sp.simplify(val_at_crit - 1 / s_s) == 0
    nu_s, sf_s = sp.symbols('nu s_f', positive=True)
    asymp = sp.series((nu_s - 1) * sp.pi / 2 - (nu_s * (sp.pi / 2 - sp.atan(1 / sf_s))
                      - (sp.pi / 2 - sp.atan(nu_s / sf_s))), sf_s, sp.oo, 5).removeO()
    assert sp.simplify(asymp - nu_s * (nu_s ** 2 - 1) / (3 * sf_s ** 3)) == 0
    phi2_10 = 3.0 * np.arctan(3.0) - np.arctan(1.0)
    phi2_40 = 3.0 * np.arctan(np.sqrt(39.0)) - np.arctan(np.sqrt(39.0) / 3.0)
    phi3_10 = 4.0 * np.arctan(3.0) - np.arctan(3.0 / 4.0)
    phi3_40 = 4.0 * np.arctan(np.sqrt(39.0)) - np.arctan(np.sqrt(39.0) / 4.0)
    assert abs(1.0 / abs(np.sin(2 * phi2_10)) - 125.0 / 44.0) < 1e-14
    assert abs(p10 - 125.0 / 44.0) < 1e-3 and abs(p40 - 1.0 / abs(np.sin(2 * phi2_40))) < 5e-3
    assert np.cos(2 * phi3_10) < 0 and np.cos(2 * phi3_40) < 0
    print('  [ok] peak of c_2 is %.4f = 125/44 x HH at q_f = 10 and %.2f x at 40 (exact 1/|sin 2 Phi_2|);'
          % (p10, p40))
    print('       cos(2 Phi_3) < 0 so c_3 has no flanking peak at either')


def check_closed_form_all_l():
    """The Hartle-Hawking spectrum for symbolic l, from the branch regular at z = i."""
    z = sp.symbols('z', real=True)
    l = sp.symbols('l', positive=True)
    g = (z - sp.I) ** (l / 2 + 1) * (z + sp.I) ** (-l / 2)
    Y = sp.diff(g, z)                                   # Y_+ of the paper
    ode = sp.diff((1 + z ** 2) ** 2 * sp.diff(Y, z), z) + l * (l + 2) * Y
    assert sp.simplify(ode / Y) == 0, 'Y_+ does not solve the mode equation'
    ld = sp.diff(Y, z) / Y
    target = -l * (l + 2) * (z - sp.I * (l + 1)) / ((1 + z ** 2) * (1 + z ** 2 + l * (l + 2)))
    assert sp.simplify(ld - target) == 0, 'log-derivative is not the closed form'
    # regular at z = i: Y_+ ~ (z - i)^(l/2)
    for lv in (2, 3, 5):
        assert sp.limit(Y.subs(l, lv), z, sp.I) == 0, 'Y_+ not regular at z=i, l=%d' % lv
    qf = sp.symbols('q_f', positive=True)
    c = sp.re(sp.I * sp.pi ** 2 * qf ** 2 * target.subs(1 + z ** 2, qf))
    c = sp.simplify(c.subs(z, -sp.sqrt(qf - 1)))
    want = -sp.pi ** 2 * l * (l + 1) * (l + 2) * qf / (qf + l * (l + 2))
    assert sp.simplify(c - want) == 0, 'closed form does not follow for symbolic l'
    print('  [ok] Y_+ solves the mode equation, is the branch regular at z = i, and its')
    print('       log-derivative gives c_l = -pi^2 l(l+1)(l+2) q_f/(q_f + l(l+2)) for')
    print('       symbolic l')


def check_massive_l_contour():
    """Massive / non-minimally coupled scalar uniqueness via the L-shaped s-contour."""
    sigma, L2, M2 = sp.symbols('sigma L2 M2')
    f = sp.Function('f')
    lhs = (-sp.I) * sp.diff((1 - sigma ** 2) ** 2 * (-sp.diff(f(sigma), sigma)), sigma) + (
        L2 + M2 * (1 - sigma ** 2)
    ) * (-sp.I * f(sigma))
    expected = -sp.diff((1 - sigma ** 2) ** 2 * sp.diff(f(sigma), sigma), sigma) + (
        L2 + M2 * (1 - sigma ** 2)
    ) * f(sigma)
    assert sp.simplify(lhs / (-sp.I) - expected) == 0, 'sigma ODE transformation failed'

    f0, fp0 = sp.symbols('f0 fp0', real=True)
    assert sp.simplify(sp.im((-fp0) * sp.conjugate(-sp.I * f0)) + f0 * fp0) == 0

    def rk4(rhs, x0, x1, z0, steps):
        h = (x1 - x0) / steps
        x, z = x0, np.array(z0, dtype=complex)
        for _ in range(steps):
            k1 = np.array(rhs(x, z))
            k2 = np.array(rhs(x + 0.5 * h, z + 0.5 * h * k1))
            k3 = np.array(rhs(x + 0.5 * h, z + 0.5 * h * k2))
            k4 = np.array(rhs(x + h, z + h * k3))
            z = z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            x += h
        return z

    for qf_val in (2.3, 10.0):
        sf = math.sqrt(qf_val - 1.0)
        for u_val in (-0.9, -0.5, -0.1):
            w = -u_val
            Nv = sf + 1j * u_val
            for n_val, M2_val in ((1, 3.7), (2, 12.0), (5, 0.5), (0, 2.0)):
                L2_val = n_val * (n_val + 2)
                y1, yp1 = rk4(
                    lambda tt, z: [
                        z[1],
                        -(4.0 * Nv * (Nv * tt - 1j * u_val) / (1.0 + (Nv * tt - 1j * u_val) ** 2)) * z[1]
                        - (Nv ** 2 * (L2_val + M2_val * (1.0 + (Nv * tt - 1j * u_val) ** 2))
                           / (1.0 + (Nv * tt - 1j * u_val) ** 2) ** 2) * z[0],
                    ],
                    0.0, 1.0, [0.0, 1.0], 6000,
                )
                c_t = 0.5 * (1j * qf_val ** 2 * yp1 / (Nv * y1)).real

                f0_n, fp0_n = rk4(
                    lambda sig, z: [
                        z[1],
                        (4.0 * sig * (1.0 - sig ** 2) * z[1]
                         + (L2_val + M2_val * (1.0 - sig ** 2)) * z[0]) / (1.0 - sig ** 2) ** 2,
                    ],
                    w, 0.0, [0.0, -1.0], 4000,
                ).real
                W0 = -f0_n * fp0_n
                assert W0 > 0, 'Euclidean boundary term not positive'

                Ysf, Ypsf = rk4(
                    lambda ss, z: [
                        z[1],
                        (-4.0 * ss * (1.0 + ss ** 2) * z[1]
                         - (L2_val + M2_val * (1.0 + ss ** 2)) * z[0]) / (1.0 + ss ** 2) ** 2,
                    ],
                    0.0, sf, [-1j * f0_n, -fp0_n + 0j], 6000,
                )
                Wsf = qf_val ** 2 * (Ypsf * np.conj(Ysf)).imag
                c_L = -Wsf / (2.0 * abs(Ysf) ** 2)
                assert abs(Wsf - W0) / W0 < 1e-9 and abs(c_t - c_L) / abs(c_t) < 1e-9 and c_t < 0
    print('  [ok] massive / non-minimal scalar L-contour Wronskian proof verified symbolically')
    print('       and against straight t-line integration across (q_f, u, n, M^2)')


def main():
    print('The r = 1/2 sign change is the only one')
    print('(1) the algebra of the sign argument')
    check_algebra()
    print('(2) a search for a counterexample to the sign')
    check_sign_grid()
    print('(3) the identity')
    check_identity()
    print('(4) the exception at r = 1/2: conjugate points of the real bounce')
    check_conjugate_points()
    print('(5) what c_l does at a conjugate size')
    check_pole()
    print('(6) the enhancement flanking the crossing, even against odd')
    check_enhancement()
    print('(7) the closed-form spectrum for every l')
    check_closed_form_all_l()
    print('(8) massive / non-minimal scalar uniqueness via L-shaped s-contour')
    check_massive_l_contour()
    print('ASSERTIONS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
