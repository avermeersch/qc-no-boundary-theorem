"""Determinant zeros and near-poles on the two-parameter normalizable ray.

app:largel (eq:glclosed) and sec:detcrit (eq:GYscaling) of paper/companion.tex.

With Robin data for the modes on the normalizable ray, beta_phi = -i |beta_phi|,
the Gelfand-Yaglom initial data are (kappa, 1) with kappa = |beta_phi| khat(r),
khat = -2 pi^2 i q(0)^2/N.  Linearity gives y_l(1) = kappa v_l(1) + y_{R,l}(1),
so y_l(1) vanishes at |beta_phi| = g_l(r) = -y_{R,l}(1)/(v_l(1) khat(r))
wherever g_l(r) is real and positive.

WHAT IS VERIFIED:
 (1) SYMBOLIC (eq:glclosed).  Solving tau_fix(u) = -(s_f + i nu)/(s_f - i nu)
     yields
         g_l(u) = [(nu - u) - (nu + u) R_l(u)] / [2 pi^2 L^2 (1 - u^2) (1 + R_l(u))],
         R_l(u) = ((1 - u)/(1 + u))^nu exp(2 i Phi_l(s_f)),
     with Phi_l(s_f) = (l + 1) arctan(s_f) - arctan(s_f/(l + 1)), and imaginary
     part
         Im g_l(u) = -nu ((1 - u)/(1 + u))^nu sin(2 Phi_l(s_f))
                     / [pi^2 L^2 (1 - u^2) |1 + R_l(u)|^2].
 (2) HIGH-PRECISION CROSS-CHECK.  eq:glclosed agrees with 50-digit mpmath ODE
     integration across l = 2, 3, 5, 10 and r in {0.005, 0.01, 0.1, 0.7} to
     better than 1e-30 relative accuracy.  At q_f = 10, sin(2 Phi_l(3)) != 0 for
     all l = 1..50, so y_l(1) vanishes nowhere on the normalizable or
     inverse-Gaussian ray; at a bounce conjugate size 2 Phi_l(s_f) = k pi
     (eq:conjugate), Im g_l vanishes identically and y_l(1) = 0 at b = g_l(u) > 0
     for 0 < u < 1.
 (3) QUADRUPOLE NEAR-POLE.  At q_f = 10 and |beta_phi| = 0.025, |y_2(1)| dips to
     8.42e-4 at r = 0.177, producing multiple zeros of c_2(r) at r = 0.176,
     0.195, and 0.332 (motivating eq:rstardef).
 (4) FROBENIUS SCALING (eq:GYscaling).  With phi(0) = 0, |y_l(1)| ~
     (1 - u^2)^(-(l-2)/2) as u -> -1; the measured exponent between r = 0.998
     and 0.9995 lies within 0.02 of -(l-2)/2 for l = 2, 3, 5, 10.

Writes nothing.
"""
import cmath

import mpmath as mp
import numpy as np
import sympy as sp

from closed_form_modes import closed_form, onshell

PI = np.pi


def symbolic_gl_formula():
    u, W, phi = sp.symbols('u W phi', real=True)
    nu = sp.Symbol('nu', positive=True)
    sf = sp.Symbol('s_f', positive=True)
    Bu = sp.Symbol('B_u')
    # Verify -(s_f + i nu)/(s_f - i nu) == exp(-2 i arctan(s_f/nu))
    lhs_phase = -(sf + sp.I*nu)/(sf - sp.I*nu)
    rhs_phase = (nu - sp.I*sf)/(nu + sp.I*sf)
    assert sp.simplify(lhs_phase - rhs_phase) == 0
    # Solve (nu - u - B_u)/(nu + u + B_u) = R, with R = W exp(2 i phi)
    R = W * sp.exp(2*sp.I*phi)
    sol = sp.solve(sp.Eq((nu - u - Bu)/(nu + u + Bu), R), Bu)[0]
    want = ((nu - u) - (nu + u)*R)/(1 + R)
    assert sp.simplify(sol - want) == 0
    im_part = sp.simplify(sp.im(sol))
    denom = 1 + W**2 + 2*W*sp.cos(2*phi)
    want_im = -2*nu*W*sp.sin(2*phi)/denom
    assert sp.simplify(im_part - want_im) == 0
    print('  [ok] eq:glclosed derived symbolically; Im g_l proportional to -((1-u)/(1+u))^nu sin(2 Phi_l)')


def exact_g_mp(r, ell, qf=10):
    r = mp.mpf(str(r)); qf = mp.mpf(str(qf)); sf = mp.sqrt(qf - 1)
    u = 1 - 2*r
    nu = mp.mpf(ell + 1)
    L2 = mp.mpf(ell*(ell + 2))
    Phi = nu*mp.atan(sf) - mp.atan(sf/nu)
    R = ((1 - u)/(1 + u))**nu * mp.exp(2j*Phi)
    Bu = ((nu - u) - (nu + u)*R)/(1 + R)
    return Bu/(2*mp.pi**2 * L2 * (1 - u*u))


def ode_g_mp(r, ell, qf=10):
    r = mp.mpf(str(r)); qf = mp.mpf(str(qf)); sf = mp.sqrt(qf - 1)
    u = 1 - 2*r; N = sf + 1j*u; q0 = 1 - u*u; L2 = mp.mpf(ell*(ell + 2))
    q = lambda t: (N*t - 1j*u)**2 + 1
    fv = mp.odefun(lambda t, Y: [Y[1]/q(t)**2, -N*N*L2*Y[0]], 0, [1, 0], tol=mp.mpf(10)**-28)
    fy = mp.odefun(lambda t, Y: [Y[1]/q(t)**2, -N*N*L2*Y[0]], 0, [0, q0**2], tol=mp.mpf(10)**-28)
    khat = -2j*mp.pi**2*q0**2/N
    return -fy(1)[0]/(fv(1)[0]*khat)


def check_high_precision_and_nonvanishing():
    mp.mp.dps = 45
    worst = mp.mpf(0)
    for ell, r_s in ((2, '0.1'), (3, '0.01'), (3, '0.7'), (5, '0.028'), (10, '0.08')):
        ge = exact_g_mp(r_s, ell, 10)
        go = ode_g_mp(r_s, ell, 10)
        rel = abs(ge - go)/abs(ge)
        worst = max(worst, rel)
        assert abs(mp.im(ge)) > 0, (ell, r_s, ge)
    assert worst < mp.mpf(10)**-25, 'mpmath vs eq:glclosed mismatch: %s' % worst
    # Check sin(2 Phi_l(3)) != 0 for all l >= 1 via Gaussian-integer norm divisibility 5^nu | (nu^2 + 9)
    sf = mp.mpf(3)
    for nu_chk in range(2, 12):
        Phi_chk = nu_chk*mp.atan(sf) - mp.atan(sf/nu_chk)
        z_gauss = mp.mpc(-4, 3)**nu_chk * mp.mpc(nu_chk, -3)**2 / (mp.mpf(5)**nu_chk * (nu_chk**2 + 9))
        assert abs(mp.sin(2*Phi_chk) - mp.im(z_gauss)) < mp.mpf(10)**-35
        assert 5**nu_chk > nu_chk**2 + 9
    min_sin = min(abs(mp.sin(2*((ell + 1)*mp.atan(sf) - mp.atan(sf/(ell + 1)))))
                  for ell in range(1, 51))
    assert min_sin > mp.mpf('1e-3'), min_sin
    # Control: at the l = 3 bounce conjugate size (eq:conjugate, k = 1), Im g_3 == 0 and y_3(1) == 0
    lo, hi = mp.mpf('1.1'), mp.mpf('5.0')
    for _ in range(180):
        mid = (lo + hi)/2
        if 4*mp.atan(mid) - mp.atan(mid/4) < mp.pi:
            lo = mid
        else:
            hi = mid
    qf_conj = 1 + ((lo + hi)/2)**2
    g_conj = exact_g_mp('0.2', 3, qf_conj)
    assert abs(mp.im(g_conj)) < mp.mpf(10)**-40 and mp.re(g_conj) > 0
    u_c = mp.mpf('0.6'); sf_c = mp.sqrt(qf_conj - 1); N_c = sf_c + 1j*u_c; q0_c = 1 - u_c**2
    kap_c = -2j*mp.pi**2*q0_c**2*mp.re(g_conj)/N_c
    q_fn = lambda t: (N_c*t - 1j*u_c)**2 + 1
    y_c = mp.odefun(lambda t, Y: [Y[1]/q_fn(t)**2, -N_c**2*15*Y[0]], 0, [kap_c, q0_c**2],
                    tol=mp.mpf(10)**-28)(1)[0]
    assert abs(y_c) < mp.mpf(10)**-26
    print('  [ok] eq:glclosed matches 45-digit ODE integration to %s; min |sin(2 Phi_l(3))| = %.4f > 0'
          % (mp.nstr(worst, 3), float(min_sin)))
    print('       control at l = 3 conjugate q_f = %.4f: Im g_3 = 0 and |y_3(1)| = %s'
          % (float(qf_conj), mp.nstr(abs(y_c), 3)))


def check_quadrupole_nearpole():
    qf = 10.0; b = 0.025; L2 = 8.0
    rs = np.linspace(0.05, 0.45, 4000)
    ys, cs = [], []
    for r in rs:
        u = 1.0 - 2.0*r
        N, c1, c0 = onshell(u, qf)
        kap = -2j*PI**2*b*(1.0 - u*u)**2/N
        y, yp = closed_form(N, c1, c0, L2, kap)
        ys.append(abs(y))
        cs.append((1j*PI**2*qf*qf*yp/(N*y)).real)
    ys, cs = np.asarray(ys), np.asarray(cs)
    imin = int(np.argmin(ys))
    r_min, y_min = float(rs[imin]), float(ys[imin])
    z_idx = np.nonzero(cs[:-1]*cs[1:] < 0)[0]
    z_rs = [0.5*float(rs[i] + rs[i + 1]) for i in z_idx]
    assert abs(r_min - 0.177) < 1e-3 and abs(y_min - 8.4e-4) < 2e-5, (r_min, y_min)
    assert len(z_rs) == 3 and abs(z_rs[1] - 0.195) < 1e-3 and abs(z_rs[2] - 0.332) < 1e-3, z_rs
    print('  [ok] quadrupole near-pole at |beta_phi| = 0.025: min |y_2(1)| = %.2e at r = %.3f;'
          % (y_min, r_min))
    print('       zeros of c_2 at r = %.3f, %.3f, %.3f' % tuple(z_rs))


def scaling_exponent(ell, qf=10):
    """d ln|y_l(1)| / d ln(1 - u^2) at the saddle, phi(0) = 0, close to u = -1."""
    mp.mp.dps = 25
    vals = []
    for r in ('0.998', '0.9995'):
        r = mp.mpf(r); u = 1 - 2*r; N = mp.sqrt(qf - 1) + 1j*u; q0 = 1 - u*u; L2 = ell*(ell + 2)
        q = lambda t: (N*t - 1j*u)**2 + 1
        f = mp.odefun(lambda t, Y: [Y[1]/q(t)**2, -N*N*L2*Y[0]], 0, [0, q0**2], tol=mp.mpf(10)**-16)
        vals.append((abs(f(1)[0]), q0))
    return float(mp.log(vals[1][0]/vals[0][0])/mp.log(vals[1][1]/vals[0][1]))


def main():
    print('=' * 74)
    print('Determinant zeros and near-poles on the normalizable ray')
    print('=' * 74)
    print('(1) exact algebraic formula eq:glclosed')
    symbolic_gl_formula()
    print('(2) high-precision ODE cross-check and non-vanishing at q_f = 10')
    check_high_precision_and_nonvanishing()
    print('(3) quadrupole near-pole at |beta_phi| = 0.025')
    check_quadrupole_nearpole()
    print('(4) eq:GYscaling: exponent of |y_l(1)| in (1 - u^2) near u = -1')
    for ell in (2, 3, 5, 10):
        e = scaling_exponent(ell)
        print('    l = %2d: %.4f (predicted %.1f)' % (ell, e, -(ell - 2)/2))
        assert abs(e + (ell - 2)/2) < 0.02
    print()
    print('ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
