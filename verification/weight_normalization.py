"""The weight of the saddle: what depends on a convention, and what does not.

sec:norm of the paper.  Robin data alpha = 6 pi^2 i a, beta = -i bt, r = 3 pi^2 bt.

 (1) The boundary term S_B = alpha q0 + q0^2/(2 beta) is an UNNORMALIZED
     Gaussian in the initial size, eq:gaussian:
         exp(i S_B/hbar) = exp(6 pi^2 a^2 r/hbar) exp(-(q0 + 2ar)^2/(2 bt hbar)),
     centred at q0 = -2ar with peak value exp(6 pi^2 a^2 r/hbar).
 (2) With the initial state normalized, the leading exponent of |Psi| is
         hbar ln|Psi| = -2 pi^2 u^2 (3r + 2u),   u = sqrt(1 + 2ar + r^2) - r,
     eq:wnorm.  It is never positive and vanishes only at u = 0.  At a = -1 it
     is -2 pi^2 (1-2r)^2 (2-r) for r < 1 and 4 pi^2 - 6 pi^2 r for r > 1, and has
     no zero at r = 1 - 2^(-1/3), where the exponent taken with S_B as written
     changes sign.  Checked against the exact formula as hbar -> 0.
 (3) At fixed PHYSICAL boundary data the normalization does not depend on
     Lambda, so the Lambda-dependence of |Psi| is free of the convention.  The
     exact |Psi| is largest where r = 1/2 at a = -1 (the general-a version is in
     lambda_dependence.py).

Writes nothing.  A few seconds.
"""
import mpmath as mp
mp.mp.dps = 40
pi = mp.pi

def ln_abs_psi(r, hb, qf, a=-1):
    """ln|Psi| from the exact formula (S_B as written, endpoint piece dropped)."""
    k = 6*pi**2/hb
    A = -r*(r + 2*a)
    zA = k**(mp.mpf(2)/3)*(1 - A)
    zf = k**(mp.mpf(2)/3)*(1 - qf)
    return (2*pi**2*r*(3*a**2 + 6*a*r + 2*r**2 + 3)/hb + mp.log(mp.airyai(zA))
            + mp.log(abs(mp.airyai(zf) + 1j*mp.airybi(zf)))
            + mp.log(2*pi**mp.mpf(1.5)*k**(-mp.mpf(1)/6)))

print('(1) the boundary weight is a Gaussian centred at q0 = -2ar with peak exp(6 pi^2 a^2 r/hbar)')
for a in (mp.mpf(-1), mp.mpf('-0.5'), mp.mpf(-2), mp.mpf('0.7')):
    for r in (mp.mpf('0.3'), mp.mpf('0.8'), mp.mpf('1.5')):
        bt = r/(3*pi**2); hb = mp.mpf(1)
        worst = 0
        for q0 in (mp.mpf('-0.5'), mp.mpf('0.2'), -2*a*r, mp.mpf(4)):
            lhs = (-6*pi**2*a*q0 - q0**2/(2*bt))/hb                 # i S_B/hbar with alpha = 6 pi^2 i a
            rhs = 6*pi**2*a**2*r/hb - (q0 + 2*a*r)**2/(2*bt*hb)
            worst = max(worst, abs(lhs - rhs))
        assert worst < mp.mpf(10)**-30
print('    [ok] identity holds at four coefficients and three widths')

print('(2) normalized leading exponent, exact formula against -2 pi^2 u^2 (3r + 2u)')
print('    %5s %6s %14s %14s %14s' % ('a', 'r', 'hbar=0.02', 'hbar=0.005', 'closed form'))
for a, rs in ((mp.mpf(-1), ('0.1', '0.2063', '0.35', '0.5', '0.7', '0.9', '1.3', '1.8')),
              (mp.mpf('-0.5'), ('0.4', '1.0', '1.6')), (mp.mpf(-2), ('0.1', '0.25', '0.26'))):
    for r in rs:
        r = mp.mpf(r)
        u = mp.sqrt(1 + 2*a*r + r**2) - r
        vals = [hb*(ln_abs_psi(r, hb, mp.mpf(10), a) - 6*pi**2*a**2*r/hb) for hb in (mp.mpf('0.02'), mp.mpf('0.005'))]
        cf = -2*pi**2*u**2*(3*r + 2*u)
        print('    %5s %6s %14s %14s %14s' % (mp.nstr(a, 3), mp.nstr(r, 4), mp.nstr(vals[0], 6), mp.nstr(vals[1], 6), mp.nstr(cf, 6)))
        assert abs(vals[1] - cf) < 0.05, 'closed form not approached'
        assert cf <= mp.mpf(10)**-30, 'normalized exponent is positive'
r = mp.mpf('0.3'); assert abs(-2*pi**2*(1 - 2*r)**2*(2 - r) - (-2*pi**2*(1 - 2*r)**2*(3*r + 2*(1 - 2*r)))) < mp.mpf(10)**-30
print('    [ok] never positive; zero only at u = 0; no zero at r = 0.2063')

print('(3) at fixed physical width b, where is |Psi| largest as a function of Lambda?')
print('    (hbar = Lambda/3, r = pi^2 Lambda b; q_f fixed in physical units)')
for b in (mp.mpf(2), mp.mpf(5), mp.mpf(20)):
    qf_phys = mp.mpf(3000)
    def f(Lam):
        hb = Lam/3; r = pi**2*Lam*b
        return ln_abs_psi(r, hb, hb*qf_phys)          # tilde q_f = H^2 q_f
    Lam_half = 1/(2*pi**2*b)
    Lstar = mp.findroot(lambda L: mp.diff(f, L), (Lam_half*mp.mpf('0.9'), Lam_half*mp.mpf('1.1')),
                        solver='secant', tol=mp.mpf(10)**-8, verify=False)
    rstar = pi**2*Lstar*b
    print('    b = %4s: maximum at r = %s   (hbar there = %s)' % (mp.nstr(b, 3), mp.nstr(rstar, 8), mp.nstr(Lstar/3, 3)))
    assert abs(rstar - mp.mpf(1)/2) < 0.02
print()
print('ASSERTIONS PASSED.')
