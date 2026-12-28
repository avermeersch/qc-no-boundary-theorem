"""Scalar perturbations on the Robin family and the per-harmonic stability threshold.

sec:other and sec:scan of paper/companion.tex.  Verifies that minimally
and non-minimally coupled scalar harmonics obey the same conjugation symmetry
and u = 0 threshold as tensor modes, and computes the per-mode threshold
r_*(n) = sup{r : c_n(r) > 0} for normalizable Gaussian states.

RESULT 1 (exact).  A minimally coupled scalar chi on the background saddle,
expanded in S^3 harmonics with -Lap Y_n = n(n+2) Y_n and Int sqrt(gamma)|Y|^2 = 1,
has per-harmonic quadratic action

    S^(2) = (1/2) Int_0^1 dt N [ qbar^2 chidot^2/N^2 - n(n+2) chi^2 - m^2 qbar chi^2 ]

For m = 0 this is IDENTICALLY the tensor action of the paper with the overall
prefactor P = V_3/2 -> 1/2 and l(l+2) -> n(n+2).  The prefactor is a harmonic
normalisation convention and c is homogeneous of degree one in it, so it moves
no zeros.  The mode equation is

    (qbar^2 y')' = -Nbar^2 [ n(n+2) + m^2 qbar(t) ] y

so a massless scalar harmonic n IS the tensor mode l = n.  Everything in the
paper's one-loop section therefore transfers: the antisymmetry, the flip at
exactly betatilde_c/2, the simultaneity across harmonics, the finite-q_f closed
form, and the Gelfand-Yaglom scaling.  The scalar label runs from n = 0, so
n = 0 and n = 1 are new cases outside the tensor range l >= 2.

RESULT 2 (exact).  For m != 0 the extra term carries m^2 qbar(t) with m^2 real,
and qbar conjugates under r -> 1-r, so the operator still maps to its complex
conjugate and the antisymmetry survives.  The flip stays at betatilde_c/2 for
any mass.  Non-minimal coupling xi R chi^2 is covered: on a saddle R = 4 Lambda
exactly, so it is a constant shift m^2 -> m^2 + 12 xi H^2.

RESULT 3.  n = 0 is the homogeneous mode.  Where qbar(0) = 0 the Frobenius
exponents are s = 0 and s = -1, so the regular branch is a nonzero constant and
y(0) = 0 cannot be imposed at r = 0 or r = 1 (it would force y == 0).  On the
V-branch interior it is fine, and there the massless n = 0 problem integrates in
closed form,

    c_0 = Re[ i P / ( beta_chi + Nbar Int_0^1 dt/qbar(t)^2 ) ]

which is antisymmetric and vanishes at r = 1/2 like every other harmonic.  n = 0
is a minisuperspace degree of freedom rather than a perturbation, so excluding it
is natural, but it obeys the same law.

RESULT 4.  On the normalizable ray beta_phi = -i|beta_phi|, c_2(r) can cross
zero three times at small |beta_phi|: a near-pole, a zero, and a final zero
above which the mode remains Gaussian.  At |beta_phi| = 0.025, q_f = 10 the
sign pattern in r is

    +  (0 .. 0.177)   near-pole
    -  (0.177 .. 0.195)
    +  (0.195 .. 0.332)
    -  (above 0.332)

so the stability threshold is defined as the last crossing,

    r_*(n) = sup{ r : c_n(r) > 0 },

giving r_*(2) = 0.332 at |beta_phi| = 0.025.

RESULT 5.  In tensor normalization (beta_chi = 2 pi^2 beta_phi), the
scalar dipole n = 1 reaches r_*(1) = 0.137 at |beta_phi| = 0.042, while
r_*(2) = 0.332 at |beta_phi| = 0.025.  Across all widths scanned, the
all-harmonic supremum sup_n r_*(n) sits at 0.494 to 0.500, approaching 1/2
from below.  scan_ray() asserts that bound on the supremum rather than
any per-mode bound, since individual low modes cross below betatilde_*.

Run:  python3 verification/scalar_sector.py          # exact checks, ~1 min
      python3 verification/scalar_sector.py --scan   # adds the ray scan, ~15 min
"""
import sys
import numpy as np

PI = np.pi
QF = 10.0
RSTAR = 1.0 - 2.0 ** (-1.0 / 3.0)        # measure-sign threshold, 0.2062994740159


# ---------------------------------------------------------------- background --
def background(r, qf):
    """Contributing saddle, tilde units: qbar = Nb^2 t^2 + B t + C."""
    s = np.sqrt(qf - 1.0)
    if r < 1.0:
        Nb = s + 1j * (1.0 - 2.0 * r)
        return Nb, -2j * (1.0 - 2.0 * r) * Nb, 4.0 * r * (1.0 - r)
    Nb = s - 1j
    return Nb, 2j * Nb, 0.0


# --------------------------------------------------------------- mode solver --
def solve_mode(r, qf, n, m2=0.0, kappa=0.0, K=4000):
    """(qbar^2 y')' = -Nbar^2[n(n+2) + m2 qbar] y, data (y(0), y'(0)) = (kappa, 1).

    Where qbar(0) = 0 the Dirichlet datum is replaced by the regular Frobenius
    branch y ~ t^{n/2}, which exists only for n >= 1.
    """
    Nb, B, C = background(r, qf)
    lam = n * (n + 2)
    q = lambda t: Nb ** 2 * t ** 2 + B * t + C
    qp = lambda t: 2.0 * Nb ** 2 * t + B

    def rhs(t, Y):
        y, yp = Y
        return np.array([yp,
                         -(2.0 * qp(t) / q(t)) * yp
                         - (Nb ** 2 * (lam + m2 * q(t)) / q(t) ** 2) * y])

    if abs(C) > 1e-14:
        t0 = 0.0
        Y = np.array([kappa + 0j, 1.0 + 0j])
    else:
        if n == 0:
            raise ValueError('n=0 has no vanishing regular branch at qbar(0)=0')
        t0 = 1e-12
        s = n / 2.0
        Y = np.array([t0 ** s + 0j, s * t0 ** (s - 1.0) + 0j])

    ss = np.linspace(t0 ** (1.0 / 3.0) if t0 > 0 else 0.0, 1.0, K + 1)
    ts = ss ** 3
    for k in range(K):
        h = ts[k + 1] - ts[k]
        if h == 0.0:
            continue
        k1 = rhs(ts[k], Y)
        k2 = rhs(ts[k] + h / 2, Y + h * k1 / 2)
        k3 = rhs(ts[k] + h / 2, Y + h * k2 / 2)
        k4 = rhs(ts[k] + h, Y + h * k3)
        Y = Y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return Nb, Y


def c_n(r, qf, n, m2=0.0, bphi=0.0, P=0.5, K=4000):
    """Scalar width coefficient.  bphi is in the paper's TENSOR units, i.e.
    kappa = 2 pi^2 qbar(0)^2 bphi / Nbar, so that c_n equals the tensor c_l
    at l = n divided by 2 pi^2 (see check 2)."""
    Nb, B, C = background(r, qf)
    kappa = 2.0 * PI ** 2 * C ** 2 * bphi / Nb
    Nb, Y = solve_mode(r, qf, n, m2=m2, kappa=kappa, K=K)
    return float(np.real(1j * P * qf ** 2 * Y[1] / (Nb * Y[0])))


def y1_of(r, qf, n, bphi=0.0, m2=0.0, K=4000):
    """|y(1)| and |y'(1)/y(1)|, the scale-free degeneracy diagnostics."""
    Nb, B, C = background(r, qf)
    kappa = 2.0 * PI ** 2 * C ** 2 * bphi / Nb
    _, Y = solve_mode(r, qf, n, m2=m2, kappa=kappa, K=K)
    return abs(Y[0]), abs(Y[1] / Y[0])


def c0_closed(r, qf, bphi=0.0, P=0.5, K=200000):
    """n=0, massless, in closed form: c_0 = Re[i P / (beta_chi + Nbar I)],
    I = Int_0^1 dt/qbar^2, beta_chi = 2 pi^2 bphi (same kappa convention)."""
    Nb, B, C = background(r, qf)
    ts = np.linspace(0.0, 1.0, K + 1)
    I = np.trapezoid(1.0 / (Nb ** 2 * ts ** 2 + B * ts + C) ** 2, ts)
    return float(np.real(1j * P / (2.0 * PI ** 2 * bphi + Nb * I)))


# ------------------------------------------------------- the right threshold --
def last_crossing(n, bphi, qf=QF, lo=0.02, hi=0.98, step=3e-3, m2=0.0, K=1200):
    """sup{ r : c_n(r) > 0 }: the width above which the harmonic is stable.

    This is the quantity that means "this mode is Gaussian from here up".
    Taking the FIRST sign change instead can return a crossing back INTO
    instability, or a near-pole, both of which occur on the physical ray.

    The grid is offset by half a step so that it cannot land exactly on
    r = 1/2, where c vanishes identically at bphi = 0 and a product test for
    sign changes would see nothing.
    """
    rs = [lo + step * (k + 0.5) for k in range(int((hi - lo) / step))]
    v = [c_n(r, qf, n, m2=m2, bphi=bphi, K=K) for r in rs]
    changes = sum(1 for k in range(len(v) - 1) if v[k] * v[k + 1] < 0)
    down = [k for k in range(len(v) - 1) if v[k] > 0.0 and v[k + 1] < 0.0]
    if not down:
        return None, changes
    k = down[-1]
    a, b = rs[k], rs[k + 1]
    for _ in range(24):
        mid = (a + b) / 2
        if c_n(mid, qf, n, m2=m2, bphi=bphi, K=K) > 0.0:
            a = mid
        else:
            b = mid
    return (a + b) / 2, changes


# ---------------------------------------------------------------- the checks --
def check_action():
    """Result 1 and 2: the scalar action, symbolically."""
    import sympy as sp
    N, m, lam, Q, D, X = sp.symbols('N m lambda_n Q D chi', positive=True)
    # sqrt(-g) = N q for ds^2 = -(N^2/q)dt^2 + q dOmega3^2;  g^{tt} = -q/N^2
    L = -sp.Rational(1, 2) * (N * Q) * ((-Q / N ** 2) * D ** 2
                                        + lam * X ** 2 / Q + m ** 2 * X ** 2)
    target = sp.Rational(1, 2) * N * (Q ** 2 * D ** 2 / N ** 2
                                      - lam * X ** 2 - m ** 2 * Q * X ** 2)
    assert sp.simplify(sp.expand(L - target)) == 0, 'scalar action reduction failed'

    # massless scalar == tensor action with P -> 1/2, l(l+2) -> lambda_n
    P, l = sp.symbols('P l', positive=True)
    tens = P * N * (Q ** 2 * D ** 2 / N ** 2 - l * (l + 2) * X ** 2)
    diff = sp.simplify(sp.expand(tens.subs({P: sp.Rational(1, 2),
                                            l: sp.Symbol('n', positive=True)})
                                 - target.subs({m: 0, lam: sp.Symbol('n', positive=True)
                                                * (sp.Symbol('n', positive=True) + 2)})))
    assert diff == 0, 'massless scalar is not the tensor action with l -> n'

    # Euler-Lagrange: (q^2 y')' = -Nbar^2[lambda_n + m^2 q] y
    t = sp.Symbol('t')
    qf = sp.Function('q')(t)
    y = sp.Function('y')(t)
    Nb = sp.Symbol('Nbar')
    Ls = sp.Rational(1, 2) * Nb * (qf ** 2 * sp.diff(y, t) ** 2 / Nb ** 2
                                   - lam * y ** 2 - m ** 2 * qf * y ** 2)
    el = sp.expand((sp.diff(Ls, y) - sp.diff(sp.diff(Ls, sp.diff(y, t)), t)) * Nb)
    want = sp.expand(-(sp.diff(qf ** 2 * sp.diff(y, t), t)
                       + Nb ** 2 * (lam + m ** 2 * qf) * y))
    assert sp.simplify(el - want) == 0, 'mode equation does not match'

    # Frobenius exponents at qbar(0)=0 are s = n/2 and -(n+2)/2, mass-independent.
    # Near qbar ~ B t with B = 2 i Nbar, so B^2 = -4 Nbar^2, the leading equation
    # is t^2 y'' + 2 t y' - (n(n+2)/4) y = 0, i.e. s(s+1) = n(n+2)/4.
    s, nn = sp.symbols('s n', nonnegative=True)
    indicial = s * (s + 1) - nn * (nn + 2) / 4
    for root in (nn / 2, -(nn + 2) / 2):
        assert sp.simplify(indicial.subs(s, root)) == 0, \
            'Frobenius exponent %s does not solve the indicial equation' % root
    assert sp.simplify(sp.expand(indicial
                                 - (s - nn / 2) * (s + (nn + 2) / 2))) == 0, \
        'the indicial equation has roots other than n/2 and -(n+2)/2'
    print('  [ok] scalar action = (1/2)N[q^2 chidot^2/N^2 - n(n+2)chi^2 - m^2 q chi^2]')
    print('  [ok] massless scalar harmonic n == tensor mode l = n')
    print('  [ok] mode equation (q^2 y\')\' = -Nbar^2[n(n+2) + m^2 q] y')
    print('  [ok] Frobenius exponents n/2, -(n+2)/2, independent of m')


def check_scalar_equals_tensor():
    """Result 1, numerically: identical at matched kappa, including the ray.

    The tensor solver is imported from two_param_scan.py by executing everything
    above its main(), so this check compares against that file rather than
    against a second copy of the same loop.

    What this does and does not establish.  At m = 0 the scalar mode equation IS
    the tensor one with l -> n, so c_n^scalar = c_l^tensor / V_3 identically, and
    no numerical work can confirm or refute it.  What the residual below measures
    is that the two INDEPENDENT implementations agree, which is worth having and
    is why the check compares across files rather than within one.  The paper
    therefore states the relation as an identity and does not quote this number.
    """
    src = open(__file__.replace('scalar_sector.py', 'two_param_scan.py')).read()
    ns = {}
    exec(compile(src[:src.index('def main(')], 'two_param_scan.py', 'exec'), ns)
    cT = ns['c_of']
    worst = 0.0
    for n in (2, 3, 5):
        for r in (0.30, 0.45):
            for bphi in (0.0, 0.025, -0.025j):
                a = c_n(r, QF, n, bphi=bphi, K=6000)
                b = cT(r, QF, n, bphi, n=6000)
                worst = max(worst, abs(a - b / (2 * PI ** 2)) / abs(a))
    assert worst < 1e-10, 'scalar != tensor/(2 pi^2) at matched kappa: %.2e' % worst
    print('  [ok] scalar(n) = tensor(l=n)/(2 pi^2) at matched kappa, worst %.1e' % worst)


def check_antisymmetry():
    """Results 1 and 2: c_n(1-r) = -c_n(r), massless and massive."""
    worst = 0.0
    for m2 in (0.0, 1.0, 2.0, 4.0, 10.0):
        for n in (1, 2, 3, 5, 10):
            for r in (0.20, 0.30, 0.45):
                a = c_n(r, QF, n, m2=m2)
                b = c_n(1 - r, QF, n, m2=m2)
                worst = max(worst, abs(a + b) / max(1.0, abs(a)))
            mid = c_n(0.5, QF, n, m2=m2)
            assert abs(mid) < 1e-10, \
                'c_%d(1/2) != 0 at m2=%g: %.3e' % (n, m2, mid)
    assert worst < 1e-12, 'scalar antisymmetry broken: %.2e' % worst
    print('  [ok] c_n(1-r) = -c_n(r) for n = 1,2,3,5,10 and m^2 = 0,1,2,4,10')
    print('       worst residual %.1e; c_n(1/2) = 0 in every case' % worst)
    print('       both are IDENTITIES, not measurements: under r -> 1-r the saddle')
    print('       and background map to their own conjugates, and conjugation')
    print('       commutes exactly with the arithmetic of any integrator, while at')
    print('       r = 1/2 the background is real so Re[i S] vanishes.  The residual')
    print('       above measures this implementation, not the claim.  What needs')
    print('       computing is check_unique_crossing() below.')


def check_unique_crossing():
    """The content of the r = 1/2 crossing is that it is the ONLY one.

    c_n(1/2) = 0 is forced by the reality of the background there, so it is no
    evidence for the threshold on its own.  The statement with content is that
    c_n changes sign once on the V-branch and nowhere else (sec:other and
    app:derivations, proved analytically for m^2 + 12 xi H^2 >= 0 via the L-shaped
    s-contour in unique_crossing.py).  Scoped to phi(0) = 0: opening the
    perturbation Robin axis can produce three sign changes at small |beta_phi|,
    which is RESULT 4 above.

    Above r = 1 the contributing background is the frozen Hartle-Hawking one and
    c_n is the closed form, negative at every harmonic, so no crossing can occur
    there.  That half is exact and is asserted rather than scanned.
    """
    worst_gap = 1.0
    for m2 in (0.0, 1.0, 2.0, 4.0, 10.0):
        for n in (1, 2, 3, 5, 10):
            rs = [0.02 + 0.02 * k for k in range(49)]          # 0.02 .. 0.98
            sg = [1 if c_n(r, QF, n, m2=m2, K=1500) > 0.0 else -1 for r in rs]
            flips = [(rs[k], rs[k + 1]) for k in range(len(sg) - 1)
                     if sg[k] != sg[k + 1]]
            assert len(flips) == 1, \
                'n=%d m2=%g: %d sign changes on the V-branch, expected 1: %s' \
                % (n, m2, len(flips), flips)
            lo, hi = flips[0]
            assert lo <= 0.5 <= hi + 1e-12, \
                'n=%d m2=%g: the crossing is not at 1/2, it is in (%.3f, %.3f)' \
                % (n, m2, lo, hi)
            worst_gap = min(worst_gap, hi - lo)
        # above r = 1 the frozen value is negative at every harmonic
        for n in (1, 2, 3, 5, 10):
            frozen = -PI ** 2 * n * (n + 1) * (n + 2) * QF / (QF + n * (n + 2))
            assert frozen < 0.0, 'frozen value not negative at n=%d' % n
    print('  [ok] exactly one sign change on the V-branch, bracketing r = 1/2,')
    print('       for n = 1,2,3,5,10 at m^2 = 0,1,2,4,10 with phi(0) = 0')
    print('       (bracket width %.3f), and the frozen value above r = 1 is'
          % worst_gap)
    print('       negative at every harmonic, so the family has no other crossing')


def check_n0():
    """Result 3: the homogeneous mode."""
    worst = 0.0
    for r in (0.15, 0.30, 0.45):
        a, b = c0_closed(r, QF), c0_closed(1 - r, QF)
        worst = max(worst, abs(a + b) / max(1.0, abs(a)))
    assert worst < 1e-12, 'n=0 antisymmetry broken: %.2e' % worst
    assert abs(c0_closed(0.5, QF)) < 1e-12, 'c_0(1/2) != 0'
    try:
        solve_mode(1.3, QF, 0)
    except ValueError:
        pass
    else:
        raise AssertionError('n=0 should refuse the vanishing branch at qbar(0)=0')
    # with an imaginary perturbation width the homogeneous mode is already
    # stable at r = 1/2, so its crossing lies BELOW 1/2 and cannot raise the sup
    for bphi in (0.1 / (2 * PI ** 2), 0.49 / (2 * PI ** 2), 1.0 / (2 * PI ** 2)):
        assert c0_closed(0.5, QF, bphi=-1j * 2 * PI ** 2 * bphi) < 0.0, \
            'c_0(1/2) should be negative on the physical ray'
    print('  [ok] n=0 antisymmetric, c_0(1/2) = 0, closed form verified')
    print('  [ok] n=0 refuses y(0)=0 where qbar(0)=0 (branches s = 0, -1)')


def check_closed_form():
    """Result 1: the Hartle-Hawking closed form with P = 1/2 and l -> n."""
    worst = 0.0
    for n in (1, 2, 3, 5, 10):
        for qf in (4.0, 10.0, 40.0):
            got = c_n(1.3, qf, n, K=6000)
            pred = -0.5 * n * (n + 1) * (n + 2) * qf / (qf + n * (n + 2))
            worst = max(worst, abs(got - pred) / abs(pred))
    assert worst < 1e-11, 'scalar closed form failed: %.2e' % worst
    print('  [ok] c_n^HH = -(1/2) n(n+1)(n+2) q_f/(q_f+n(n+2)), worst %.1e' % worst)
    print('       verified at n = 1,2,3,5,10 and q_f = 4,10,40 (n=1 is new)')


def check_quadrupole_structure():
    """Result 4: three sign changes, and the last one is the threshold."""
    bphi = -0.025j
    grid = [0.15 + 0.002 * k for k in range(106)]
    vals = [c_n(r, QF, 2, bphi=bphi, K=6000) for r in grid]
    sign_changes = [k for k in range(len(vals) - 1) if vals[k] * vals[k + 1] < 0]
    assert len(sign_changes) == 3, \
        'expected 3 sign changes in [0.15,0.36] at bphi=-0.025i, got %d' % len(sign_changes)
    locs = [0.5 * (grid[k] + grid[k + 1]) for k in sign_changes]
    # the lowest is a near-pole: |y(1)| has a local minimum and |c| is large
    yl, ratio = y1_of(locs[0], QF, 2, bphi=bphi, K=6000)
    assert yl < 2e-3 and ratio > 1.5, \
        'lowest crossing does not look like a near-pole: |y|=%.2e ratio=%.2f' % (yl, ratio)
    assert max(abs(vals[sign_changes[0]]), abs(vals[sign_changes[0] + 1])) > 10.0, \
        'near-pole should swing through large |c|'
    # the upper two are genuine zeros: |c| small and the ratio regular
    for k in sign_changes[1:]:
        assert max(abs(vals[k]), abs(vals[k + 1])) < 1.0, 'expected a small-|c| zero'
    # and the stability threshold is the LAST crossing, above rstar
    lc, nch = last_crossing(2, bphi, step=2e-3, K=2000)
    assert lc is not None and lc > RSTAR, \
        'quadrupole last crossing %.4f is not above rstar %.4f' % (lc, RSTAR)
    print('  [ok] c_2 on the ray at |bphi|=0.025 has 3 sign changes:')
    print('       near-pole %.4f, zero %.4f, zero %.4f' % tuple(locs))
    print('  [ok] for l=2 at THIS width the threshold is the last one, %.4f,'
          % lc)
    print('       which is above rstar %.4f.  two_param_scan.py reports' % RSTAR)
    print('       min(zeros) = 0.195, a return to instability, not a')
    print('       stabilisation threshold.  Other harmonics and other widths do')
    print('       cross below rstar; see scan_ray().')


def scan_ray(ns=(1, 2, 3, 5, 10, 20),
             widths=(0.0, 0.01, 0.025, 0.026, 0.042, 0.1, 1.0, 10.0)):
    """Result 4 at large: the all-harmonic threshold, correct definition.

    WHAT IS ASSERTED, AND WHAT IS NOT.  Individual harmonics DO cross below
    betatilde_*: the dipole reaches 0.137 at |beta_phi| = 0.042, and the lower
    the harmonic the further it travels, which is what the WKB scaling
    l|1-2r| >~ 1 predicts.  So there is no per-mode bound to assert here.

    The quantity the conclusion rests on is the threshold for ALL harmonics at
    once, sup_n r_n, since smoothness is a condition on every mode.  Adding
    harmonics can only raise a supremum, so a finite set underestimates it.
    That is what is asserted here: sup_n r_n stays clear of betatilde_* by a
    wide margin at every width, and approaches 1/2 from below.
    """
    print()
    print('  all-harmonic threshold on the physical ray, q_f = %g' % QF)
    print('  %-10s %-4s %-12s %-9s %s' % ('|bphi|', 'n', 'last cross',
                                          '#changes', '< rstar?'))
    sups = {}
    below_star = []
    for bphi in widths:
        sup = 0.0
        for n in ns:
            lc, nch = last_crossing(n, -1j * bphi)
            below = 'YES' if (lc is not None and lc < RSTAR) else 'no'
            if lc is not None and lc < RSTAR:
                below_star.append((bphi, n, lc))
            print('  %-10g %-4d %-12s %-9d %s'
                  % (bphi, n, ('%.5f' % lc) if lc is not None else 'none', nch, below))
            if lc is not None:
                sup = max(sup, lc)
        sups[bphi] = sup
        assert sup > 2.0 * RSTAR, (
            'the ALL-harmonic threshold fell to %.5f at |bphi|=%g, within a '
            'factor 2 of rstar = %.4f; the paper\'s conclusion needs revisiting'
            % (sup, bphi, RSTAR))
        assert sup <= 0.5 + 1e-6, (
            'sup_n r_n = %.5f exceeds 1/2 at |bphi|=%g; every crossing is '
            'supposed to approach 1/2 from below' % (sup, bphi))
        print('    -> sup_n r_n = %.5f   (rstar = %.4f, ratio %.2f)'
              % (sup, RSTAR, sup / RSTAR))
    print()
    if below_star:
        print('  harmonics that individually cross BELOW rstar = %.4f:' % RSTAR)
        for bphi, n, lc in below_star:
            print('    |bphi| = %-8g n = %-3d r_n = %.5f' % (bphi, n, lc))
        print('  These do not lower sup_n r_n, which is the threshold that')
        print('  smoothness requires.  Lower harmonics travel further, as the')
        print('  WKB scaling l|1-2r| >~ 1 predicts.')
    else:
        print('  no harmonic crossed below rstar in this scan')
    print('  sup_n r_n over the whole scan: min %.5f, max %.5f'
          % (min(sups.values()), max(sups.values())))


def main():
    print('=' * 74)
    print('Scalar perturbations on the Robin family')
    print('=' * 74)
    print('(1) the action and the mode equation, symbolically')
    check_action()
    print('(2) the scalar harmonic problem is the tensor problem')
    check_scalar_equals_tensor()
    print('(3) antisymmetry, massless and massive')
    check_antisymmetry()
    print('(3b) the crossing at r = 1/2 is the only one on the V-branch')
    check_unique_crossing()
    print('(4) the homogeneous mode n = 0')
    check_n0()
    print('(5) the Hartle-Hawking closed form')
    check_closed_form()
    print('(6) the quadrupole on the physical ray, and the correction')
    check_quadrupole_structure()
    if '--scan' in sys.argv:
        print('(7) the all-harmonic threshold')
        scan_ray()
    print()
    print('ASSERTIONS PASSED.')
    print('Conclusion: the flip at betatilde_c/2 is a property of the background,')
    print('not of the tensor sector.  It holds for scalar harmonics of any mass,')
    print('including n = 0 and n = 1, which lie outside the tensor range.')


if __name__ == '__main__':
    main()
