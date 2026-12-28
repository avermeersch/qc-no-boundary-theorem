"""Large-l Liouville-Green asymptotics of the perturbation threshold.

sec:general, sec:scan and app:largel of paper/companion.tex.  Derives the exact
phase integral, the q_f-independent growth exponent, the exact Wronskian value
of c_l at u = 0, and the leading 1/L^2 threshold displacement for fixed-width
Gaussian states.

NOTATION.  L^2 = l(l+2); u = 1 - 2r, so qbar(0) = 4r(1-r) = 1 - u^2 and
Nbar = s_f + i u with s_f = sqrt(q_f - 1).  The mode equation is
(qbar^2 y')' = -Nbar^2 L^2 y with data (y(0), y'(0)) = (kappa, 1) and
kappa = 2 pi^2 qbar(0)^2 beta_phi / Nbar.

RESULT 1 (exact).  qbar is a quadratic with roots t_pm = i(u pm 1)/Nbar, so

    Phi(1) = Int_0^1 dt/qbar(t)
           = [ ln(r/(1-r)) + i(pi - 2 arctan(1/s_f)) ] / (2 i Nbar)

The Liouville-Green solutions are y_pm = qbar^{-1/2} exp(pm i L Nbar Phi(t)),
and in the exponent the Nbar cancels against the one in Phi:

    i L Nbar Phi(1) = L [ ln(r/(1-r)) + i(pi - 2 arctan(1/s_f)) ] / 2

RESULT 2 (exact).  The growth rate is therefore the real part of that,

    Re = +- L Lambda_r / 2 ,      Lambda_r = ln(r/(1-r))

which does not depend on Nbar or on q_f at all.  Lambda_r is negative below
r = 1/2, zero at it, positive above, and Lambda_r = 4(r - 1/2) + O((r-1/2)^3).
So the boundary data are forgotten once L|Lambda_r| >> 1, which near r = 1/2 is

    2 L |1 - 2r| >> 1

This is the collapse the paper observed empirically, now with the exact scaling
variable L|Lambda_r| in place of l|1-2r|, and with the reason the suppression
fails at r = 1/2 however large l is: Lambda_r vanishes there.

RESULT 3 (exact, and this is the one that matters).  At r = 1/2 the background
is real, so the mode equation has real coefficients and a Wronskian argument
gives c_l in closed form.  Splitting y into real solutions Y1, Y2 with data
(Re kappa, 1) and (Im kappa, 0), the combination that survives Re[i y'/y] is
minus the Wronskian, which qbar^2 W = const evaluates at t = 0, giving

    c_l(1/2) = 2 pi^4 Im(beta_phi) / [ (q_f - 1) |y_l(1)|^2 ]

exactly, for every l, every q_f and every beta_phi.  The sign is the sign of
Im(beta_phi) and nothing else.  Normalisability of the perturbation state
requires Im(beta_phi) < 0, since the boundary weight is
exp(i phi_0^2/2 beta_phi hbar) and it must decay.  Hence

    c_l(1/2) < 0  STRICTLY, for every harmonic and every normalisable state.

r = 1/2 therefore lies in the stable region for every harmonic, which is why
the crossings sit below it rather than straddling it.  This is exact and
replaces a numerical observation.

RESULT 4 (asymptotic).  Matching the Liouville-Green solutions to the data at
t = 0 gives (alpha - beta)/(alpha + beta) = rho with

    rho = qbar(0)/(i L Nbar kappa) + qbar'(0)/(2 i L Nbar)

and the second term is O(u/L), hence O(1/L^3) at the crossing, because
qbar'(0) = -2 i u Nbar vanishes at r = 1/2.  So rho = 1/(2 pi^2 i L beta_phi)
to leading order.  Re[(1-T)/(1+T)] with T = (beta/alpha) e^{-2E} vanishes
exactly when |T| = 1, i.e. when L Lambda_r = ln|beta/alpha| = -2 Re rho, so

    r_*(l) - 1/2  =  - 1 / ( 4 pi^2 l(l+2) |beta_phi| )  +  ...

on the normalisable ray.  The displacement is NEGATIVE, falls like 1/l(l+2),
falls like 1/|beta_phi|, and carries no q_f dependence at this order.  All four
features are checked below.  The 1/|beta_phi| law is the one the paper observed
over five decades; it is now derived.

WHAT THIS ESTABLISHES.  lim_l r_*(l) = 1/2 analytically, approaching 1/2 from
below for any normalisable state by Result 3, so sup_l r_*(l) = 1/2.  (That no
harmonic re-enters instability on 1/2 < r < 1 is proved analytically in
Proposition 1(c) and checked on a grid in stable_side_scan.py.)

VALIDITY.  Result 4 needs |rho| << 1, i.e. L |beta_phi| >> 1/(2 pi^2) = 0.05.
It therefore does not cover the small-|beta_phi| region where the displacement
is largest and where the maximum over width sits; that region is numerical.

Run:  python3 verification/large_l_asymptotics.py
"""
import os
import numpy as np

PI = np.pi

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'two_param_scan.py')


def _tensor_solver():
    """c_of and _mode_y1 from two_param_scan.py, rather than a second copy."""
    src = open(_SRC).read()
    ns = {}
    exec(compile(src[:src.index('def main(')], 'two_param_scan.py', 'exec'), ns)
    return ns['c_of'], ns['_mode_y1']


def phase_integral_closed(r, qf):
    """Result 1: Phi(1) = Int_0^1 dt/qbar in closed form."""
    sf = np.sqrt(qf - 1.0)
    nb = sf + 1j * (1.0 - 2.0 * r)
    return (np.log(r / (1.0 - r)) + 1j * (PI - 2.0 * np.arctan(1.0 / sf))) / (2j * nb)


def phase_integral_quadrature(r, qf, K=2000001):
    u = 1.0 - 2.0 * r
    sf = np.sqrt(qf - 1.0)
    nb = sf + 1j * u
    ts = np.linspace(0.0, 1.0, K)
    q = nb ** 2 * ts ** 2 - 2j * u * nb * ts + (1.0 - u ** 2)
    return np.trapezoid(1.0 / q, ts)


def lambda_r(r):
    """Result 2: the growth exponent is +- L Lambda_r/2, with no q_f in it."""
    return np.log(r / (1.0 - r))


def c_at_half_closed(qf, l, bphi, y1):
    """Result 3: c_l(1/2) = 2 pi^4 Im(bphi) / ((q_f-1)|y_l(1)|^2)."""
    return 2.0 * PI ** 4 * np.imag(bphi) / ((qf - 1.0) * abs(y1) ** 2)


def displacement_closed(l, b):
    """Result 4: r_*(l) - 1/2 on the normalisable ray beta_phi = -i b."""
    return -1.0 / (4.0 * PI ** 2 * l * (l + 2) * b)


def crossing_near_half(c_of, qf, l, b, width=0.06, iters=42, n=6000):
    """Bisect the crossing in (1/2 - width, 1/2).  Result 3 guarantees that
    c_l(1/2) < 0, so the bracket is valid whenever the lower end is positive."""
    lo, hi = 0.5 - width, 0.5
    if c_of(lo, qf, l, -1j * b, n=n) < 0.0:
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if c_of(mid, qf, l, -1j * b, n=n) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- the checks --
def check_phase_integral():
    worst = 0.0
    for qf in (4.0, 10.0, 40.0):
        for r in (0.2, 0.35, 0.5, 0.65, 0.8):
            a = phase_integral_quadrature(r, qf)
            b = phase_integral_closed(r, qf)
            worst = max(worst, abs(a - b) / abs(b))
    assert worst < 1e-10, 'phase integral closed form failed: %.2e' % worst
    print('  [ok] Phi(1) closed form against quadrature, worst %.1e' % worst)


def check_exponent_is_qf_free():
    """Result 2: Re[i L Nbar Phi(1)] = L Lambda_r/2 identically."""
    worst = 0.0
    for qf in (4.0, 10.0, 40.0, 400.0):
        sf = np.sqrt(qf - 1.0)
        for r in (0.1, 0.3, 0.49, 0.7, 0.95):
            nb = sf + 1j * (1.0 - 2.0 * r)
            lhs = np.real(1j * 7.0 * nb * phase_integral_closed(r, qf))
            rhs = 7.0 * lambda_r(r) / 2.0
            worst = max(worst, abs(lhs - rhs) / max(1e-12, abs(rhs)))
    assert worst < 1e-12, 'growth exponent is not q_f-free: %.2e' % worst
    # and the exponent vanishes only at r = 1/2, which is why no amount of l
    # suppresses the boundary data there
    assert abs(lambda_r(0.5)) < 1e-15, 'Lambda_r should vanish at r = 1/2'
    for r in (0.2, 0.45):
        assert lambda_r(r) < 0.0 and lambda_r(1.0 - r) > 0.0, \
            'Lambda_r should be odd about r = 1/2'
    # near r = 1/2 it is 4(r-1/2), which is the l|1-2r| collapse
    eps = 1e-4
    assert abs(lambda_r(0.5 + eps) / (4.0 * eps) - 1.0) < 1e-6, \
        'Lambda_r should be 4(r-1/2) + O((r-1/2)^3) near the midpoint'
    print('  [ok] Re[i L Nbar Phi(1)] = L ln(r/(1-r))/2, no Nbar and no q_f,')
    print('       worst %.1e; vanishes only at r = 1/2 and equals 4(r-1/2) there'
          % worst)


def check_value_at_half(c_of, mode_y1):
    """Result 3: the exact value, and its sign."""
    worst = 0.0
    for qf in (4.0, 10.0, 40.0):
        for l in (2, 3, 5, 10):
            for bphi in (-0.025j, -1.0j, -0.3 - 0.2j, 0.5 - 0.05j):
                c = c_of(0.5, qf, l, bphi, n=12000)
                y1 = mode_y1(0.5, qf, l, bphi, n=12000)
                pred = c_at_half_closed(qf, l, bphi, y1)
                worst = max(worst, abs(c - pred) / abs(pred))
                assert c < 0.0, (
                    'c_%d(1/2) = %.4f is not negative at beta_phi = %s, but '
                    'Im(beta_phi) < 0' % (l, c, bphi))
    assert worst < 1e-9, 'the r=1/2 closed form failed: %.2e' % worst
    # the sign tracks Im(beta_phi) and nothing else: a non-normalisable state
    # with Im(beta_phi) > 0 must give c > 0 at the midpoint
    for l in (2, 5):
        c = c_of(0.5, 10.0, l, +1.0j, n=12000)
        assert c > 0.0, \
            'c_%d(1/2) should be positive for Im(beta_phi) > 0, got %.4f' % (l, c)
    # real beta_phi is the conjugation-invariant case and must give exactly zero
    for l in (2, 5):
        assert abs(c_of(0.5, 10.0, l, 0.7, n=12000)) < 1e-10, \
            'real beta_phi should give c_l(1/2) = 0 exactly'
    print('  [ok] c_l(1/2) = 2 pi^4 Im(bphi)/((q_f-1)|y_l(1)|^2), worst %.1e'
          % worst)
    print('       negative for every normalisable state, positive for Im>0,')
    print('       exactly zero for real beta_phi; 48 cases, complex bphi included')


def check_displacement(c_of):
    """Result 4: the closed form for the crossing, and its four features."""
    worst = 0.0
    byqf = {}
    for qf in (4.0, 10.0, 40.0):
        for b in (1.0, 10.0):
            for l in (2, 3, 5, 10, 20):
                r = crossing_near_half(c_of, qf, l, b)
                assert r is not None, \
                    'no crossing below 1/2 for l=%d, b=%g, q_f=%g' % (l, b, qf)
                d = r - 0.5
                pred = displacement_closed(l, b)
                assert d < 0.0, 'the crossing is not below 1/2'
                worst = max(worst, abs(d / pred - 1.0))
                byqf.setdefault((l, b), []).append(d)
    assert worst < 2e-3, 'displacement law failed: worst ratio error %.2e' % worst
    # q_f-independence: the same (l, b) at three final sizes must agree
    spread = max(max(v) - min(v) for v in byqf.values())
    assert spread < 1e-8, 'displacement depends on q_f: spread %.2e' % spread
    print('  [ok] r_*(l) - 1/2 = -1/(4 pi^2 l(l+2)|bphi|), worst %s relative'
          % ('%.1e' % worst).replace('e-0', 'e-'))
    print('       negative, falls as 1/l(l+2) and as 1/|bphi|, and is')
    print('       q_f-independent to %.1e across q_f = 4, 10, 40' % spread)


def check_limit_and_sup(c_of):
    """What the two results buy: the limit, and the approach from below."""
    b = 1.0
    ds = []
    for l in (5, 10, 20, 40):
        r = crossing_near_half(c_of, 10.0, l, b)
        ds.append((l, r))
    # monotone increase towards 1/2, strictly from below
    for (l1, r1), (l2, r2) in zip(ds, ds[1:]):
        assert r1 < r2 < 0.5, \
            'crossings should increase towards 1/2 from below: %r' % (ds,)
    # and the extrapolated limit is 1/2 to the order the law predicts
    l, r = ds[-1]
    assert abs(r - 0.5) < 2.0 / (4.0 * PI ** 2 * l * (l + 2) * b), \
        'the l=%d crossing is further from 1/2 than the law allows' % l
    print('  [ok] crossings increase strictly towards 1/2 from below:')
    print('       ' + '  '.join('l=%d: %.6f' % (l, r) for l, r in ds))
    print('  [ok] so lim_l r_l = 1/2 and sup_l r_l = 1/2, a limit not attained,')
    print('       with Result 3 supplying the sign and Result 4 the rate')


def main():
    print('=' * 74)
    print('Large-l asymptotics of the perturbation threshold')
    print('=' * 74)
    c_of, mode_y1 = _tensor_solver()
    print('(1) the phase integral in closed form')
    check_phase_integral()
    print('(2) the growth exponent is q_f-free and vanishes only at r = 1/2')
    check_exponent_is_qf_free()
    print('(3) the exact value of c_l at r = 1/2, and its sign')
    check_value_at_half(c_of, mode_y1)
    print('(4) the displacement of the crossing')
    check_displacement(c_of)
    print('(5) the limit, and the direction of approach')
    check_limit_and_sup(c_of)
    print()
    print('ASSERTIONS PASSED.')
    print('lim_l r_l = 1/2 is now derived, and the approach is from below for')
    print('every normalisable perturbation state.  The remaining numerical')
    print('ingredient is only that no harmonic re-enters instability in (1/2,1).')


if __name__ == '__main__':
    main()
