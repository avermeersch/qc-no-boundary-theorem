"""Robin data for the perturbations at general a, and the family at large width.

sec:supanalytic, sec:othercoeff and sec:further of the paper.  Writes nothing.  About two minutes.

PART 1.  Robin data for the perturbations.  With a normalizable Gaussian state
for the modes, beta_phi = -i |beta_phi|, the Gelfand-Yaglom data are
(y(0), y'(0)) = (kappa, 1) with kappa = 2 pi^2 q(0)^2 beta_phi / N.  At the
saddle q(0) = 1 - u^2 and N = s_f + i u, with u = Im N, so kappa, like the mode
equation, depends on the background boundary data (a, r) only through u.  The
analysis of the paper's sec:twoparam, done at a = -1, should therefore carry over
to every a under u = 1 - 2r  <->  u = sqrt(1 + 2ar + r^2) - r.

PART 2.  Large width for -1 < a < 0, where there is no Hartle-Hawking saddle.
"""
import sys, os
import numpy as np
import mpmath as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_wavefunction as ex

PI = np.pi

def r_of_u(u, a):  return (1 - u*u)/(2*(u - a))
def u_of_r(r, a):  return np.sqrt(1 + 2*a*r + r*r) - r

def c_ell(u, ell, bphi=None, neumann=False, qf=10.0, n=20000):
    """Fluctuation exponent at the saddle N = s_f + i u, for perturbation data bphi."""
    N = np.sqrt(qf - 1) + 1j*u
    q0 = 1 - u*u
    q = lambda t: (N*t - 1j*u)**2 + 1
    L2 = ell*(ell + 2)
    if neumann:
        y, p = 1.0 + 0j, 0.0 + 0j
    else:
        kappa = 0.0 if bphi is None else 2*PI**2*q0**2*bphi/N
        y, p = kappa + 0j, q0**2 + 0j                 # p = q^2 y'
    f = lambda t, y, p: (p/q(t)**2, -N*N*L2*y)
    t, h = 0.0, 1.0/n
    for _ in range(n):
        k1 = f(t, y, p); k2 = f(t + h/2, y + h/2*k1[0], p + h/2*k1[1])
        k3 = f(t + h/2, y + h/2*k2[0], p + h/2*k2[1]); k4 = f(t + h, y + h*k3[0], p + h*k3[1])
        y += h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]); p += h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1]); t += h
    return float((1j*PI**2*p/(N*y)).real)

def bisect(f, lo, hi, it=28):
    flo = f(lo)
    for _ in range(it):
        mid = 0.5*(lo + hi); fm = f(mid)
        if (fm > 0) == (flo > 0): lo, flo = mid, fm
        else: hi = mid
    return 0.5*(lo + hi)

print('PART 1.  Robin data for the perturbations')
print('(1a) the implementation reproduces the paper at a = -1, r = 0.3 (u = 0.4), q_f = 10')
cD, cN = c_ell(0.4, 2), c_ell(0.4, 2, neumann=True)
print('     Dirichlet c_2 = %.2f (paper +159.19), Neumann c_2 = %.2f (paper +113.37)' % (cD, cN))
assert abs(cD - 159.19) < 0.02 and abs(cN - 113.37) < 0.02
b = -0.025j
signs = [(r, c_ell(1 - 2*r, 2, b)) for r in (0.185, 0.25, 0.34)]
print('     |beta_phi| = 0.025: c_2 at r = 0.185, 0.25, 0.34 is %+.1f, %+.1f, %+.1f (paper: -, +, -)'
      % tuple(c for _, c in signs))
assert signs[0][1] < 0 and signs[1][1] > 0 and signs[2][1] < 0
rstar = bisect(lambda r: c_ell(1 - 2*r, 2, b), 0.30, 0.36)
print('     highest zero of c_2 at r = %.4f (paper: 0.332)' % rstar)
assert abs(rstar - 0.332) < 0.001
ustar = 1 - 2*rstar

print('(1b) at fixed beta_phi, c_ell depends on (a, r) only through u')
for u in (0.6, 0.2, -0.3):
    row = []
    for a in (-1.0, -0.5, -2.0, -3.0):
        if u <= a or (a < -1 and u < -(-a - np.sqrt(a*a - 1))):
            row.append('   (u not reached)')
            continue
        r = r_of_u(u, a)
        assert abs(u_of_r(r, a) - u) < 1e-12
        row.append('a=%4.1f r=%.4f' % (a, r))
    print('     u = %+.1f is reached at: %s' % (u, ';  '.join(row)))
print('     (the mode problem is built from u alone, so equal u gives equal c_ell identically;')
print('      sec:twoparam of the paper therefore applies to every a with r -> r(u; a))')

print('(1c) the all-mode threshold in u, |beta_phi| = 0.025: zeros of c_ell approach u = 0 from above')
us = {}
for ell in (2, 5, 10, 20):
    lo = {2: 0.28, 5: 0.02, 10: 0.005, 20: 0.001}[ell]
    hi = {2: 0.40, 5: 0.12, 10: 0.05, 20: 0.02}[ell]
    us[ell] = bisect(lambda u: c_ell(u, ell, b), lo, hi)
    assert c_ell(us[ell] + 0.01, ell, b) > 0 and c_ell(max(us[ell] - 0.01, -0.02), ell, b) < 0
print('     u_*(l) for l = 2, 5, 10, 20: ' + ', '.join('%.4f' % us[l] for l in (2, 5, 10, 20)))
print('     at a = -1 these are r_* = ' + ', '.join('%.3f' % ((1 - us[l])/2) for l in (2, 5, 10, 20))
      + ' (paper: 0.332, 0.470, 0.491, 0.498)')
assert us[2] > us[5] > us[10] > us[20] > 0
for a in (-0.5, -2.0):
    print('     at a = %4.1f the same thresholds sit at r = ' % a
          + ', '.join('%.4f' % r_of_u(us[l], a) for l in (2, 5, 10, 20))
          + ', below r_flip = %.4f' % (-1/(2*a)))
    for l in (2, 5, 10, 20):
        assert r_of_u(us[l], a) < -1/(2*a)

print('(1d) at u = 0 every harmonic is stable for a normalizable state, and unstable for the opposite sign')
for ell in (2, 5, 10):
    cm, cp = c_ell(0.0, ell, -0.3j), c_ell(0.0, ell, +0.3j)
    print('     l = %2d: c_l(u=0) = %+.4f for beta_phi = -0.3i,  %+.4f for +0.3i' % (ell, cm, cp))
    assert cm < 0 < cp

print()
print('PART 2.  Large width for -1 < a < 0')
mp.mp.dps = 40
pi = mp.pi
print('(2a) u tends to a, and the weight to -2 pi^2 a (3 - a^2)')
for a in (mp.mpf('-0.5'), mp.mpf('-0.3'), mp.mpf('-0.8')):
    lim = -2*pi**2*a*(3 - a**2)
    for r in (mp.mpf(10), mp.mpf(100), mp.mpf(1000)):
        D = 1 + 2*a*r + r**2
        u = mp.sqrt(D) - r
        W = 2*pi**2*r*(3*a**2 + 6*a*r + 2*r**2 + 3) - 4*pi**2*D**mp.mpf(1.5)
        print('     a = %5s r = %5s: u - a = %-10s weight - limit = %s'
              % (mp.nstr(a, 2), mp.nstr(r, 4), mp.nstr(u - a, 3), mp.nstr(W - lim, 3)))
    assert abs(W - lim) < mp.mpf('0.05') and abs(u - a) < mp.mpf('0.001')      # both approach like 1/r
    print('         limit of the weight: %s  (a = -1 gives 4 pi^2 = %s)' % (mp.nstr(lim, 6), mp.nstr(4*pi**2, 6)))

print('(2b) the perturbations at the limiting saddle u = a are stable')
for a in (-0.3, -0.5, -0.8):
    vals = [c_ell(a, l) for l in (2, 5)]
    hh = [-PI**2*l*(l+1)*(l+2)*10/(10 + l*(l+2)) for l in (2, 5)]
    print('     a = %4.1f: c_2 = %+9.3f (HH %+.3f),  c_5 = %+9.3f (HH %+.3f)' % (a, vals[0], hh[0], vals[1], hh[1]))
    assert vals[0] < 0 and vals[1] < 0      # stable; NOT bounded by the HH value, c_l(u) is not monotonic

print('(2c) the width r_e(a) at which the endpoint of the contour overtakes the saddle')
def re_of(a, qf):
    g = lambda r: (-3*pi**2*qf*(qf + 4*a*r)/(2*r)
                   - (2*pi**2*r*(3*a**2 + 6*a*r + 2*r**2 + 3) - 4*pi**2*(1 + 2*a*r + r**2)**mp.mpf(1.5)))
    return mp.findroot(g, qf/(4*abs(a)))
print('     %6s %10s %12s %12s %12s' % ('a', 'r_flip', 'r_e (q_f=10)', 'r_e (q_f=40)', 'q_f/4|a|'))
for a in (mp.mpf(-1), mp.mpf('-0.8'), mp.mpf('-0.5'), mp.mpf('-0.3'), mp.mpf('-0.1')):
    r10, r40 = re_of(a, mp.mpf(10)), re_of(a, mp.mpf(40))
    print('     %6s %10s %12s %12s %12s' % (mp.nstr(a, 2), mp.nstr(-1/(2*a), 5), mp.nstr(r10, 6),
                                             mp.nstr(r40, 6), mp.nstr(10/(4*abs(a)), 4)))
    assert r10 > -1/(2*a)
assert abs(re_of(mp.mpf(-1), mp.mpf(10)) - mp.mpf(75)/28) < mp.mpf(10)**-20
print('     (a = -1, q_f = 10 reproduces the r_e = 75/28 = 2.679 of the paper)')

print('(2d) the two terms of the exact formula at a = -0.5, q_f = 10, on either side of r_e')
# The identity Psi = e^{iC}(G_D - E) is tested against quadrature in
# exact_wavefunction.py.  It is not re-tested
# here: at these widths the leading exponents cancel to over a thousand digits
# along the real N axis, so that quadrature is not usable.
a, qf, hb = mp.mpf('-0.5'), mp.mpf(10), mp.mpf(1)
re = re_of(a, qf)
mp.mp.dps = 60
ratios = []
for fac in ('0.8', '0.95', '1.05', '1.2'):
    r = re*mp.mpf(fac)
    A, C = ex.consts(r, a)
    G = ex.exact(r, a, qf, hb); E = mp.exp(1j*C/hb)*ex.endpoint_piece(r, a, qf, hb)
    ratios.append(abs(E/G))
    print('     r = %s r_e = %s: |E/G_D| = %s' % (fac, mp.nstr(r, 5), mp.nstr(abs(E/G), 3)))
assert ratios[0] < ratios[1] < 1 < ratios[2] < ratios[3]
print()
print('ASSERTIONS PASSED.')
