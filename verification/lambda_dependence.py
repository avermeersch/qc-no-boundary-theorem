"""The Lambda-dependence of the weight and the sign of c_l, for every Robin coefficient.

sec:lambda and sec:flip of the paper: eq:udef, eq:qbar, eq:dlam, eq:dlamu, eq:antisymu, eq:signc.
Writes nothing.  About a minute.

Setting.  Robin coefficient alpha = 6 pi^2 i a (the same number in physical and
rescaled units), physical width b, so r = pi^2 Lambda b and hbar = Lambda/3.
The initial state exp(i S_B) = exp(-6 pi^2 a q0 - q0^2/2b) is a Gaussian centred
at q0 = -6 pi^2 a b (in rescaled units: -2 a r) whose normalization does not
depend on Lambda.  For 1 + 2ar + r^2 = D > 0 the contributing saddle is
N = s_f + i (sqrt(D) - r), and

    ln|Psi| = 6 pi^4 b G(r),   G = 3a^2 + 6ar + 2r^2 + 3 - 2 D^(3/2)/r,
    G'(r)   = 6a + 4r - 2 sqrt(D) (2r^2 + ar - 1)/r^2.

Claims tested:
 (A) G'(r) = 0 at r_flip = -1/(2a), where the saddle is real, for every a < 0,
     with G' > 0 below and G' < 0 above.
 (B) d ln|Psi| / d Lambda = Im V_4, the imaginary part of the four-volume of the
     saddle, V_4 = 2 pi^2 N int_0^1 q dt.  In rescaled variables this reads
     Im V_4 = (2 pi^2/3) r^2 G'(r), independently of q_f.
 (C) The exact |Psi| at fixed physical width is largest at r = -1/(2a).
 (D) The fluctuation exponent c_2 changes sign at the same width, positive
     (unstable) below and negative (stable) above.
"""
import mpmath as mp
import numpy as np
mp.mp.dps = 40
pi = mp.pi

def D_(r, a): return 1 + 2*a*r + r**2
def G(r, a):  return 3*a**2 + 6*a*r + 2*r**2 + 3 - 2*D_(r, a)**mp.mpf(1.5)/r
def Gp(r, a): return 6*a + 4*r - 2*mp.sqrt(D_(r, a))*(2*r**2 + a*r - 1)/r**2

def saddle(r, a, qf):
    N = mp.sqrt(qf - 1) + 1j*(mp.sqrt(D_(r, a)) - r)
    c0 = r*(qf - N**2 + 2j*a*N)/(r - 1j*N)          # initial size of the classical solution
    c1 = qf - N**2 - c0
    return N, c0, c1

print('(A) G\' vanishes at r_flip = -1/(2a) and changes sign there')
for a in (mp.mpf('-0.3'), mp.mpf('-0.5'), mp.mpf(-1), mp.mpf(-2), mp.mpf(-3)):
    r0 = -1/(2*a)
    lo, hi = Gp(r0*mp.mpf('0.98'), a), Gp(r0*mp.mpf('1.02'), a)
    print('    a = %5s  r_flip = %-8s G\'(r_flip) = %-9s G\'(0.98 r_flip) = %-8s G\'(1.02 r_flip) = %s'
          % (mp.nstr(a, 3), mp.nstr(r0, 5), mp.nstr(Gp(r0, a), 3), mp.nstr(lo, 4), mp.nstr(hi, 4)))
    assert abs(Gp(r0, a)) < mp.mpf(10)**-30 and lo > 0 and hi < 0
    N, c0, c1 = saddle(r0, a, mp.mpf(10))
    assert abs(mp.im(N)) < mp.mpf(10)**-30 and abs(c0 - 1) < mp.mpf(10)**-30, 'saddle not the real bounce'
print('    at r_flip the saddle is real and the classical solution starts at the throat, q(0) = 1')

print('(B) Im V_4 = (2 pi^2/3) r^2 G\'(r), for any q_f')
worst = 0
for a in (mp.mpf('-0.5'), mp.mpf(-1), mp.mpf(-2)):
    for r in (mp.mpf('0.1'), mp.mpf('0.2'), mp.mpf('0.26'), mp.mpf('0.6')):
        if D_(r, a) <= 0 or (a == -1 and r >= 1):
            continue
        for qf in (mp.mpf(3), mp.mpf(10), mp.mpf(40)):
            N, c0, c1 = saddle(r, a, qf)
            V4 = 2*pi**2*N*(N**2/3 + c1/2 + c0)
            worst = max(worst, abs(mp.im(V4) - 2*pi**2/3*r**2*Gp(r, a)))
print('    largest discrepancy over 3 coefficients, 4 widths, 3 final sizes: %s' % mp.nstr(worst, 3))
assert worst < mp.mpf(10)**-30
assert abs(saddle(mp.mpf('0.3'), mp.mpf(-1), mp.mpf(10))[1] - 4*mp.mpf('0.3')*mp.mpf('0.7')) < mp.mpf(10)**-30

print('(C) the exact |Psi| at fixed physical width, maximized over Lambda')
def ln_abs_psi(r, a, hb, qf):
    k = 6*pi**2/hb
    A = -r*(r + 2*a)
    reiC = 2*pi**2*r*(3*a**2 + 6*a*r + 2*r**2 + 3)
    zA = k**(mp.mpf(2)/3)*(1 - A); zf = k**(mp.mpf(2)/3)*(1 - qf)
    return reiC/hb + mp.log(mp.airyai(zA)) + mp.log(abs(mp.airyai(zf) + 1j*mp.airybi(zf)))
for a in (mp.mpf('-0.5'), mp.mpf(-1), mp.mpf('-1.5'), mp.mpf(-2)):   # a = -3 leaves too little room below the collision
    r0 = -1/(2*a); b = mp.mpf(20); qf_phys = mp.mpf(3000)
    f = lambda Lam: ln_abs_psi(pi**2*Lam*b, a, Lam/3, (Lam/3)*qf_phys)
    L0 = r0/(pi**2*b)
    Ls = mp.findroot(lambda L: mp.diff(f, L), (L0*mp.mpf('0.995'), L0*mp.mpf('1.005')),
                     solver='secant', tol=mp.mpf(10)**-8, verify=False)
    rs = pi**2*Ls*b
    print('    a = %5s: maximum at r = %-12s against r_flip = %s' % (mp.nstr(a, 3), mp.nstr(rs, 8), mp.nstr(r0, 8)))
    assert abs(rs/r0 - 1) < 1e-3

print('(D) the quadrupole fluctuation exponent c_2 on either side of r_flip, q_f = 10')
def c_ell(r, a, qf=10.0, ell=2, n=40000):
    N, c0, c1 = [complex(x) for x in saddle(mp.mpf(r), mp.mpf(a), mp.mpf(qf))]
    L2 = ell*(ell + 2)
    q = lambda t: N*N*t*t + c1*t + c0
    def rhs(t, y, p):                      # p = q^2 y'
        return p/q(t)**2, -N*N*L2*y
    t, h = 0.0, 1.0/n
    y, p = 0.0 + 0j, c0**2 * 1.0          # y(0) = 0, y'(0) = 1
    for _ in range(n):
        k1 = rhs(t, y, p); k2 = rhs(t + h/2, y + h/2*k1[0], p + h/2*k1[1])
        k3 = rhs(t + h/2, y + h/2*k2[0], p + h/2*k2[1]); k4 = rhs(t + h, y + h*k3[0], p + h*k3[1])
        y += h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]); p += h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1]); t += h
    return float((1j*np.pi**2*p/(N*y)).real)        # q_f^2 y'(1) = p(1)
ref = c_ell(0.3, -1.0)
print('    reference, a = -1, r = 0.3: c_2 = %.2f (the paper quotes +159.19)' % ref)
assert abs(ref - 159.19) < 0.05
for a, below, above in ((-0.5, 0.80, 1.20), (-1.0, 0.40, 0.60), (-2.0, 0.22, 0.262), (-3.0, 0.150, 0.1705)):
    r0 = -1/(2*a)
    cb, ca = c_ell(below, a), c_ell(above, a)
    cb2, ca2 = c_ell(below, a, n=80000), c_ell(above, a, n=80000)
    print('    a = %5.1f  r_flip = %.4f   c_2(r = %.4f) = %+10.3f   c_2(r = %.4f) = %+10.3f   (step-doubling changes: %.1e, %.1e)'
          % (a, r0, below, cb, above, ca, abs(cb2 - cb), abs(ca2 - ca)))
    assert cb > 0 and ca < 0, 'c_2 does not change sign across r_flip'

print('(E) everything depends on (a, r) only through u = Im N = sqrt(D) - r')
worst = 0
for a in (mp.mpf('-0.5'), mp.mpf(-1), mp.mpf(-2), mp.mpf(-3)):
    for r in (mp.mpf('0.05'), mp.mpf('0.12'), mp.mpf('0.16'), mp.mpf('0.6')):
        if D_(r, a) <= 0 or (a == -1 and r >= 1):
            continue
        N, c0, c1 = saddle(r, a, mp.mpf(10))
        u = mp.im(N)
        V4 = 2*pi**2*N*(N**2/3 + c1/2 + c0)
        worst = max(worst, abs(c0 - (1 - u**2)), abs(c1 + 2j*u*N),
                    abs(mp.im(V4) - 2*pi**2/3*u*(3 - u**2)))
print('    q(0) = 1 - u^2, q\'(0) = -2iuN, Im V_4 = (2 pi^2/3) u (3 - u^2): largest discrepancy %s' % mp.nstr(worst, 3))
assert worst < mp.mpf(10)**-30
# two different (a, r) with the same u must give the same c_2
u_target = mp.mpf('0.2')
pairs = []
for a in (mp.mpf(-1), mp.mpf(-2), mp.mpf(-3), mp.mpf('-0.5')):
    rr = (1 - u_target**2)/(2*(u_target - a))        # solves sqrt(D) - r = u
    pairs.append((float(a), float(rr), c_ell(float(rr), float(a))))
for a, rr, c in pairs:
    print('    a = %5.1f  r = %.6f  u = 0.2   c_2 = %.6f' % (a, rr, c))
assert max(c for _, _, c in pairs) - min(c for _, _, c in pairs) < 1e-6

print('(F) boundary of validity: |u| > 1 (a > 1, or a < -1 above r_+) has q(0) < 0 and breaks sign definiteness')
N_gt, c0_gt, _ = saddle(mp.mpf('1.5'), mp.mpf(3), mp.mpf(10))
u_gt = mp.im(N_gt)
imV4_gt = (2*pi**2/3)*u_gt*(3 - u_gt**2)
assert abs(u_gt - 2) < mp.mpf(10)**-30 and mp.re(c0_gt) < 0 and abs(mp.im(c0_gt)) < mp.mpf(10)**-30 and imV4_gt < 0
# verify c_2 turns negative above exact root u = sqrt(3 + 2*sqrt(3)) ~ 2.5425 at a = 3
u_c2_exact = float(mp.sqrt(3 + 2*mp.sqrt(3)))
r_c2_exact = (1 - u_c2_exact**2)/(2*(u_c2_exact - 3.0))
c2_at_exact = c_ell(r_c2_exact, 3.0)
u_test_pos, u_test_neg = 2.5, 2.6
r_pos = (1 - u_test_pos**2)/(2*(u_test_pos - 3.0))
r_neg = (1 - u_test_neg**2)/(2*(u_test_neg - 3.0))
c2_pos, c2_neg = c_ell(r_pos, 3.0), c_ell(r_neg, 3.0)
print('    a = 3, r = 1.5: u = %.4f > sqrt(3), q(0) = %.4f, Im V_4 = %.4f < 0'
      % (float(u_gt), float(mp.re(c0_gt)), float(imV4_gt)))
print('    a = 3: c_2(u = %.4f = sqrt(3+2*sqrt(3))) = %+.2e; c_2(2.5) = %+.3f, c_2(2.6) = %+.3f'
      % (u_c2_exact, c2_at_exact, c2_pos, c2_neg))
assert abs(c2_at_exact) < 1e-4 and c2_pos > 0 and c2_neg < 0
# conjugate regime u < -1 on the upper branch r > r_+ = -a + sqrt(a^2 - 1) for a < -1
a_lt, r_lt, qf_lt = mp.mpf(-2), mp.mpf(4), mp.mpf(100)
r_plus = -a_lt + mp.sqrt(a_lt**2 - 1)
N_lt, c0_lt, _ = saddle(r_lt, a_lt, qf_lt)
u_lt = mp.im(N_lt)
imV4_lt = (2*pi**2/3)*u_lt*(3 - u_lt**2)
sad_exp = 2*pi**2*r_lt*(3*a_lt**2 + 6*a_lt*r_lt + 2*r_lt**2 + 3) - 4*pi**2*D_(r_lt, a_lt)**mp.mpf(1.5)
end_exp = -3*pi**2*qf_lt*(qf_lt + 4*a_lt*r_lt)/(2*r_lt)
c2_lt = c_ell(float(r_lt), float(a_lt), qf=float(qf_lt), ell=2)
c3_lt = c_ell(float(r_lt), float(a_lt), qf=float(qf_lt), ell=3)
r_conj = (1 - u_test_neg**2)/(2*(-u_test_neg - (-2.0)))
c2_conj = c_ell(r_conj, -2.0)
print('    a = -2, r = 4 > r_+ = %.4f (q_f = 100): u = %.4f < -sqrt(3), q(0) = %.4f, Im V_4 = %+.4f > 0'
      % (float(r_plus), float(u_lt), float(mp.re(c0_lt)), float(imV4_lt)))
print('    saddle exponent %.1f >> endpoint exponent %.1f; c_2 = %+.3f > 0, c_3 = %+.3f < 0'
      % (float(sad_exp), float(end_exp), c2_lt, c3_lt))
print('    conjugation outside |u| <= 1: c_2(u = -2.6, a = -2, r = %.4f) = %+.3f = -c_2(+2.6)'
      % (r_conj, c2_conj))
assert r_lt > r_plus and abs(u_lt + 3) < mp.mpf(10)**-30 and mp.re(c0_lt) < 0 and imV4_lt > 0
assert sad_exp > end_exp + 20000 and c2_lt > 0 and c3_lt < 0 and abs(c2_conj + c2_neg) < 1e-4
print()
print('ASSERTIONS PASSED.')
