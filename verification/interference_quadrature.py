"""Direct quadrature inside the interference window: the oscillation, shown.

WHY.  interference_window.py predicts, from saddle structure and flow topology,
that inside r_- < r < r_+ the causal contour picks up two weight-degenerate
saddles differing by a pure phase 8 pi^2 (A-1)^{3/2}/hbar, so that |Psi| should
oscillate in the Robin parameter.  That is an inference from the saddle-point
data.  This file integrates the exact lapse integral instead and checks whether
the oscillation is there and whether its period is the predicted one.

THE CONTOUR.  Inside the window both saddles and the pole sit at the same depth,
Im N = -r, which is what makes this awkward.  The saddles are at
Re N = s_f +- sqrt(A-1) and the pole at Re N = 0, with the branch cut of
X^{-1/2} running left from it.  The contour used here leaves the endpoint at
N = 0, drops to depth -r at Re N = 0.35, which is right of the pole and clear of
the cut, runs along that depth through both saddles, and then turns up into
arg N = pi/6.  The last leg is fixed by convergence: S_eff ~ pi^2 N^3/2 at large
N, so the integrand decays where Im(N^3) > 0, that is for 0 < arg N < pi/3.

PRECISION CHECK. At 50 digits with the horizontal leg subdivided, psi() agrees
with 120-digit quadrature.
twelve irregular minima across a range holding about five periods.  This was
put down to cancellation, on the grounds that the integrand reaches about e^{400}
along the contour while the answer is about e^{97}, and the file asserted that
50 digits fails.  That diagnosis was wrong.  The failure was the under-resolved
horizontal leg described under RESOLUTION below: mpmath stops refining a
quadrature when its error estimate meets the working precision, so a leg that is
under-resolved as one interval is resolved or not depending on the precision
asked for, which looks exactly like a precision threshold.  With the leg split
into pieces, 50 digits agrees with 120 to 3e-19 and 80 digits to 1e-81.
check_gate() now asserts that agreement.  Scans are still run at 120 digits.

RESULT.  At a = -2, q_f = 10, hbar = 1, r = 1:

    |Psi|                   9.885859852e+41   (converged, dps >= 80)
    single-saddle envelope  7.29705e+42       = exp(2 pi^2 r (3a^2+6ar+2r^2+3))
    ratio                   0.1355

so the quadrature sits well below the envelope a single contributing saddle
would give, which is what interference between two equal-modulus contributions
does.  Scanning r across [1.0000, 1.0384] at 33 points and dps = 120, the ratio
oscillates between 0.034 and 0.22 and the minima are separated by

    measured period    0.01920
    analytic period    0.018942   at the scan midpoint

where the analytic value is 2 pi / |d(delta)/dr| with
delta = 8 pi^2 (A-1)^{3/2}/hbar, giving
d(delta)/dr = 12 pi^2 sqrt(A-1) * dA/dr and A = -r(r+2a).  The two agree to
1.4 percent, inside the 6 percent resolution of a grid whose spacing is 0.0012
against a period of 0.019.

THE ENVELOPE IS NOT A BOUND ON |Psi|.  The ratio above is below one here, but
that is a fact about r = 1, not a gate.  Above r = 1.3263 at a = -2 the ratio
exceeds one and keeps growing, because a THIRD contribution takes over: the
N = 0 endpoint of the half-line, whose exponent is exactly
-3 pi^2 q_f (q_f + 4ar)/(2 hbar r).  The contour below is a valid deformation
there and the quadrature is converged; it is the two-saddle envelope that stops
being the whole story.  endpoint_regime.py establishes this, including the
threshold and the fact that the a = -1 case has one too, at
r = 3 q_f^2 / 4(3 q_f - 2).  Do not reintroduce a |Psi| <= 2 e^W assertion here.

RESOLUTION OF THE HORIZONTAL LEG.  The
leg along Im N = -r starts at X = N + ir = 0.35, close to the pole at X = 0,
where S_eff carries -3 pi^2 (q_f-A)^2/(2X).  On that leg X is real, so this term
is a pure phase, and near the start it turns through thousands of radians per
unit of X.  Integrated as one interval the leg is under-resolved whenever its
left end carries weight, which is the case close to the caustic.  Subdividing the
leg avoids this under-resolution.
percent was then read as physics, "the subleading terms of the uniform
expansion", and asserted as such.  It was a quadrature error.  psi() now splits
the two long legs into NSUB pieces each, which brings every one of those points
to the 1e-14 level, and check_airy_oscillatory() asserts agreement with the
exact formula instead.

THE EXACT FORMULA.  The Wheeler-DeWitt equation of this model is Airy's equation
in z = (6 pi^2/hbar)^{2/3}(1 - q), and with the reduction of the Robin integral
to Dirichlet form the wave function is known in closed form,

    Psi = e^{iC/hbar} [ G_D - E ],
    G_D = 2 pi^{3/2} k^{-1/6} e^{-i pi/4} Ai(z_A) [Ai(z_f) + i Bi(z_f)],

with k = 6 pi^2/hbar, z_A = k^{2/3}(1-A), z_f = k^{2/3}(1-q_f), and E the piece
of contour between the pole and the start of the Robin half-line, which is the
endpoint contribution of endpoint_regime.py and is below 1e-13 of G_D for every
width used here.  psi_exact() is G_D.  The paper's uniform law, psi_airy(), is
G_D with Ai(z_f) + i Bi(z_f) replaced by its leading large-argument form, so its
relative error is one constant, 3.06e-8 at q_f = 10 and hbar = 1, at every width
and every a.  It is not an expansion about the caustic and has no subleading
terms that grow there.  The Airy-product form of the Dirichlet propagator is
eq. (85) of Feldbrugge, Lehners and Turok, arXiv:1703.02076, section IV.C; with
their footnote 4 it becomes the real-argument form used here.

The phase of the oscillation is NOT predicted by 2|cos(delta/2)|, and should not
be: that form assumes the two prefactors are equal, whereas the saddles sit at
different Re N so their X^{-1/2} factors and Gaussian widths differ, contributing
a constant offset and an unequal amplitude.  The measured ratio never approaches
the value 2 that equal prefactors would give.  What is predicted, and what is
confirmed, is the period.

Run:  python3 verification/interference_quadrature.py           # checks 1-3, ~75 s
      python3 verification/interference_quadrature.py --scan    # adds the scan, ~2 min
"""
import sys

import mpmath as mp

QF = 10.0
NSUB = 4      # pieces per long leg of the contour; see RESOLUTION in the header


def set_precision(dps):
    mp.mp.dps = dps


def S_eff(N, r, a, qf):
    """Exact rational S_eff at general alpha, the same form as pl_flow.py's SP."""
    pi = mp.pi
    al = 6 * pi ** 2 * mp.mpc(0, 1) * a
    be = -mp.mpc(0, 1) * (mp.mpf(r) / (3 * pi ** 2))
    Np = 3 * pi ** 2 * be
    P = (pi ** 2 * (N ** 4 - 6 * N ** 2 * (qf - 2) - 3 * qf ** 2)
         - be * (6 * pi ** 2 * al * (qf - N ** 2)
                 + 12 * pi ** 4 * N * (N ** 2 - 3 * qf + 3) + al ** 2 * N))
    return P / (2 * (N - Np))


def integrand(N, r, a, qf, hb):
    X = N + mp.mpc(0, 1) * r
    return mp.exp(mp.mpc(0, 1) * S_eff(N, r, a, qf) / hb) / mp.sqrt(X)


def psi(r, a, qf=QF, hb=1.0, Rmax=14.0, nsub=NSUB):
    """Half-line contour, dropped to depth -r through both saddles.

    The two long legs are each split into nsub pieces.  As single intervals they
    are under-resolved near the caustic, where the start of the horizontal leg,
    close to the pole, carries weight; see RESOLUTION in the header.
    """
    sf = mp.sqrt(qf - 1)
    A = -mp.mpf(r) * (mp.mpf(r) + 2 * a)
    s_right = sf + mp.sqrt(A - 1) if A > 1 else sf
    xturn = max(s_right + 2, 6)
    phi = mp.pi / 6
    pts = [mp.mpc(0, 0), mp.mpc(0.35, -r), mp.mpc(xturn, -r),
           mp.mpc(xturn, -r) + Rmax * mp.exp(mp.mpc(0, 1) * phi)]
    tot = mp.mpc(0)
    for k in range(len(pts) - 1):
        A0, B0 = pts[k], pts[k + 1]
        d = B0 - A0
        cuts = [0, 1] if k == 0 else mp.linspace(0, 1, nsub + 1)
        tot += mp.quad(lambda t: integrand(A0 + t * d, r, a, qf, hb) * d, cuts)
    return tot


def envelope(r, a):
    """exp of the common weight inside the window."""
    return mp.exp(2 * mp.pi ** 2 * r * (3 * a ** 2 + 6 * a * r + 2 * r ** 2 + 3))


def SD(X, A, qf):
    """The Dirichlet effective lapse action, eq:SDdef."""
    return mp.pi ** 2 * (X ** 3 / 2 - 3 * X * (qf + A - 2) - 3 * (qf - A) ** 2 / (2 * X))


def constant_C(r, a):
    """The additive constant of the reduction at general a."""
    return 2j * mp.pi ** 2 * r * (-3 * a ** 2 - 6 * a * r - 2 * r ** 2 - 3)


def psi_airy(r, a, qf=QF, hb=1.0):
    """The uniform Airy law, evaluated on its OSCILLATORY side.

    Same expression as the paper's uniform law, with the argument taken in the
    universal form zeta = (6 pi^2/hbar)^{2/3} (1-A) of interference_window.py's
    check_airy_variable_universal().  Inside the window 1-A < 0, so this is
    Ai of a negative argument.
    """
    A = -mp.mpf(r) * (mp.mpf(r) + 2 * a)
    Xs = mp.sqrt(qf - 1)
    F = mp.mpc(0, 1) * (SD(Xs, A, qf) + constant_C(mp.mpf(r), a)) / hb
    zeta = (6 * mp.pi ** 2 / hb) ** (mp.mpf(2) / 3) * (1 - A)
    return (2 * mp.pi * mp.exp(F) / mp.sqrt(Xs)
            * (6 * mp.pi ** 2 / hb) ** (-mp.mpf(1) / 3) * mp.airyai(zeta))


def psi_exact(r, a, qf=QF, hb=1.0):
    """The exact wave function, up to the endpoint piece E (see the header).

    e^{iC/hbar} 2 pi^{3/2} k^{-1/6} e^{-i pi/4} Ai(z_A) [Ai(z_f) + i Bi(z_f)].
    """
    r = mp.mpf(r)
    A = -r * (r + 2 * a)
    k = 6 * mp.pi ** 2 / hb
    zA = k ** (mp.mpf(2) / 3) * (1 - A)
    zf = k ** (mp.mpf(2) / 3) * (1 - qf)
    return (2 * mp.pi ** mp.mpf(1.5) * k ** (-mp.mpf(1) / 6) * mp.exp(-mp.mpc(0, 1) * mp.pi / 4)
            * mp.exp(mp.mpc(0, 1) * constant_C(r, a) / hb)
            * mp.airyai(zA) * (mp.airyai(zf) + mp.mpc(0, 1) * mp.airybi(zf)))


def analytic_period(r, a, hb=1.0):
    """2 pi / |d delta / dr| with delta = 8 pi^2 (A-1)^{3/2}/hbar."""
    A = -r * (r + 2 * a)
    dA = -(2 * r + 2 * a)
    return float(2 * mp.pi / abs(12 * mp.pi ** 2 * mp.sqrt(A - 1) * dA / hb))


# ---------------------------------------------------------------- the checks --
def check_gate(a=-2.0, r=1.0, qf=QF, hb=1.0):
    """The quadrature is converged in the working precision."""
    vals = {}
    for dps in (50, 80, 120):
        set_precision(dps)
        vals[dps] = abs(psi(r, a, qf, hb))
    set_precision(120)
    low = float(abs(vals[50] - vals[120]) / vals[120])
    good = float(abs(vals[80] - vals[120]) / vals[120])
    print('  %-6s %-24s %s' % ('dps', '|Psi|', 'rel. to dps=120'))
    for dps in (50, 80, 120):
        rel = float(abs(vals[dps] - vals[120]) / vals[120])
        print('  %-6d %-24s %.2e' % (dps, mp.nstr(vals[dps], 10), rel))
    assert low < 1e-12, (
        'dps=50 departs from dps=120 by %.2e.  With the long legs of the contour '
        'split into pieces it should agree; if it does not, a leg is under-resolved '
        'again (see RESOLUTION in the header)' % low)
    assert good < 1e-40, 'dps=80 is not converged against dps=120: %.2e' % good
    print('  [ok] 50 digits agrees with 120 to %.1e, and 80 with 120 to %.1e'
          % (low, good))


def check_below_envelope(a=-2.0, r=1.0, qf=QF, hb=1.0):
    set_precision(120)
    v = abs(psi(r, a, qf, hb))
    env = envelope(r, a)
    ratio = float(v / env)
    assert 0.0 < ratio < 0.5, \
        'the quadrature is not suppressed below the single-saddle envelope: %.4f' % ratio
    print('  |Psi| = %s, envelope = %s, ratio = %.5f'
          % (mp.nstr(v, 8), mp.nstr(env, 6), ratio))
    print('  [ok] the quadrature sits well below the envelope a single saddle')
    print('       would give, as two interfering contributions should')


def check_airy_oscillatory(a=-2.0, qf=QF, hb=1.0):
    """The window IS the oscillatory side of the paper's uniform Airy law.

    This is the check that ties the new regime to the paper's critical point.
    The uniform law was verified at a = -1 on its DECAYING side in
    claims_check.py.  Here the same expression, with the universal argument
    zeta = (6 pi^2/hbar)^{2/3}(1-A), is evaluated at negative zeta and compared
    with the exact lapse integral, down to the caustic.  Three things are
    asserted: the quadrature reproduces the exact Airy-product formula; the
    uniform law agrees with it to the 1e-7 level at every width, the point
    nearest the caustic included; and the error of the uniform law is one and
    the same number at every width, as it must be if it comes from the
    large-argument form of the final-size factor and from nothing else.
    """
    set_precision(120)
    print('  %-7s %-18s %-13s %-13s %s'
          % ('r', '|Psi| quadrature', 'exact/quad-1', 'law/quad-1', 'zeta'))
    worst_exact, devs = 0.0, []
    for r in (0.28, 0.30, 0.32, 0.40, 0.60, 0.80, 1.00, 1.20, 1.30):
        q = abs(psi(r, a, qf, hb))
        ex = float(abs(psi_exact(r, a, qf, hb)) / q - 1)
        dev = float(abs(psi_airy(r, a, qf, hb)) / q - 1)
        A = -r * (r + 2 * a)
        zeta = float((6 * mp.pi ** 2 / hb) ** (mp.mpf(2) / 3) * (1 - A))
        worst_exact = max(worst_exact, abs(ex))
        devs.append(dev)
        print('  %-7.2f %-18s %-13.2e %-13.3e %.1f' % (r, mp.nstr(q, 7), ex, dev, zeta))
    assert worst_exact < 1e-10, \
        'the quadrature departs from the exact Airy-product formula: %.2e' % worst_exact
    worst = max(abs(d) for d in devs)
    assert worst < 1e-6, 'the Airy law fails on the oscillatory side: %.2e' % worst
    spread = max(devs) - min(devs)
    assert spread < 1e-10, (
        'the error of the uniform law varies with the width by %.2e; it should be '
        'the single constant set by the large-argument form of the q_f factor' % spread)
    assert 2e-8 < devs[0] < 4e-8, \
        'the constant error of the uniform law is not the expected 3.06e-8: %.3e' % devs[0]
    print('  [ok] the quadrature reproduces the exact Airy-product formula to %.0e'
          % worst_exact)
    print('       for zeta from -0.6 to -38.1, the caustic included, so the interval')
    print('       is the oscillatory side of the same Airy function as the transition')
    print('       of the paper.  The uniform law is off by the same %.3e at every'
          % devs[0])
    print('       width: that is the large-argument error of its q_f factor, and it')
    print('       does not grow towards the caustic.')


def scan(a=-2.0, qf=QF, hb=1.0, r0=1.0, dr=0.0012, n=33, dps=120):
    set_precision(dps)
    rs = [r0 + dr * k for k in range(n)]
    rat = []
    for r in rs:
        rat.append(float(abs(psi(r, a, qf, hb)) / envelope(r, a)))
    mins = [k for k in range(1, n - 1) if rat[k] < rat[k - 1] and rat[k] < rat[k + 1]]
    print('  ratio |Psi|/envelope over r in [%.4f, %.4f], dps=%d' % (rs[0], rs[-1], dps))
    for k in range(0, n, 4):
        print('     r = %.4f   %.5f' % (rs[k], rat[k]))
    print('  minima at r =', ['%.4f' % rs[k] for k in mins])
    assert len(mins) >= 2, 'fewer than two minima found; widen the scan'
    meas = (rs[mins[-1]] - rs[mins[0]]) / (len(mins) - 1)
    mid = 0.5 * (rs[mins[0]] + rs[mins[-1]])
    pred = analytic_period(mid, a, hb)
    rel = abs(meas - pred) / pred
    print('  measured period %.5f, analytic %.5f at r = %.4f, difference %.1f%%'
          % (meas, pred, mid, 100 * rel))
    assert rel < 0.10, 'the measured period departs from the analytic one by %.1f%%' % (100 * rel)
    print('  [ok] the oscillation is present and its period is the predicted one,')
    print('       to within the %.0f%% resolution of the grid' % (100 * dr / pred))


def main():
    print('=' * 74)
    print('Quadrature inside the interference window')
    print('=' * 74)
    print('(1) convergence in the working precision')
    check_gate()
    print('(2) suppression below the single-saddle envelope')
    check_below_envelope()
    print('(3) the window is the oscillatory side of the paper\'s uniform law')
    check_airy_oscillatory()
    if '--scan' in sys.argv:
        print('(4) the oscillation and its period')
        scan()
    else:
        print('(4) skipped; pass --scan to run it (about two minutes)')
    print()
    print('ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
