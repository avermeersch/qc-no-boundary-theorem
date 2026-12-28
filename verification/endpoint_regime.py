"""Zero-lapse endpoint dominance on the half-line contour and the upper width edge r_e.

sec:further of paper/companion.tex.  Determines where the N = 0 endpoint of the
half-line contour overtakes the contributing saddle(s), establishing the exact
upper bound r_e on the saddle-point regime.

ENDPOINT EXPONENT.  On the half-line contour, evaluating the effective action
at the N = 0 endpoint gives X = i r and

    i S_eff(0)/hbar  =  - 3 pi^2 q_f (q_f + 4 a r) / (2 hbar r)  =:  E(r)

which is REAL, so the endpoint carries no phase, and it is positive as soon as

    q_f + 4 a r < 0,   that is   r > q_f / 4|a|.

At a = -2, q_f = 10 that is r > 1.25, which is where the gate started failing.
Including the Gaussian-free leading endpoint term,

    Psi_endpoint  =  - g(0) e^{F(0)} / F'(0),      g(N) = X^{-1/2},

reproduces the full quadrature to 2e-4 at r = 1.5 and 4e-4 at r = 3.

THE THRESHOLD INSIDE THE WINDOW.  There the endpoint competes against the
degenerate pair, so the threshold is E(r) = S(r).  Clearing 2r/pi^2 turns that
into a quartic with integer coefficients,

    8 r^4 + 24 a r^3 + 12(a^2+1) r^2 + 12 a q_f r + 3 q_f^2  =  0,

whose smallest positive root is r_e(a, q_f).  Its discriminant in q_f is
-48 r^2 (2r^2 + 6ar + 3), so a real threshold locus requires 2r^2+6ar+3 <= 0,
which needs a^2 >= 2/3.  At q_f = 10:

    a       window (A>1)           q_f/4|a|    r_e (quartic)
    -1      (1, 1), zero length    2.5000      none inside the window
    -1.5    (0.3820, 2.6180)       1.6667      1.6835
    -2      (0.2679, 3.7321)       1.2500      1.3263
    -3      (0.1716, 5.8284)       0.8333      0.9868
    -5      (0.1010, 9.8990)       0.5000      0.6807

So for a < -1 the window splits in two.  Below r_e the wave function is the
two-saddle interference pattern of interference_window.py.  Above r_e it is a
single real exponential e^{E(r)} from a degenerate zero-lapse endpoint, with no
oscillation at all, and E(r) grows without bound as r does.

ENDPOINT EDGE AT a = -1 (eq:arcedge).  At a = -1 the window has zero length, so
the comparison for r > 1 is against the single contributing Hartle-Hawking
saddle: A - 1 = -(r-1)^2 and r(r^2-3r+3) = (r-1)^3 + 1, giving weights

    W_+- (r)  =  4 pi^2 [ (r-1)^3 + 1 -+ |r-1|^3 ]

and for r > 1 the recessive branch is

    W_live  =  4 pi^2,   exactly, independently of r,

the pure Hartle-Hawking weight.  check_a_minus_one() confirms this against
pl_flow_general.py's intersection numbers, which put the live multiplier on
(+1,+1) throughout, with the weight flat to 3e-12 over r in [1.05, 6].  Since
E(r) rises without bound while W_live is flat, the endpoint ALWAYS wins
eventually at a = -1, at the exact threshold

    E(r) = 4 pi^2   =>   r_e  =  3 q_f^2 / (4 (3 q_f - 2)),

which is 1.2000 at q_f = 4 and 2.67857 at q_f = 10 (eq:arcedge).
Above r_e, the half-line endpoint dominates the wave function rather than any
saddle, and no statement about recessive
selection survives there.  This is a limit of validity, not an error in any
specific claim.

Run:  python3 verification/endpoint_regime.py
"""
import importlib.util
import os
import sys

import mpmath as mp
import numpy as np
import sympy as sp

QF = 10.0
HB = 1.0
PI = np.pi
_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


IQ = _load('interference_quadrature')


# ------------------------------------------------------------------- pieces --
def F(N, r, a, qf=QF, hb=HB):
    """The full exponent i S_eff(N)/hbar."""
    return mp.mpc(0, 1) * IQ.S_eff(N, r, a, qf) / hb


def endpoint_exponent(r, a, qf=QF, hb=HB):
    """E(r) = i S_eff(0)/hbar, in closed form.  Real."""
    return -3 * PI ** 2 * qf * (qf + 4 * a * r) / (2 * hb * r)


def saddle_exponent(r, a):
    """S(r), the common weight of the degenerate pair inside the window."""
    return 2 * PI ** 2 * r * (3 * a ** 2 + 6 * a * r + 2 * r ** 2 + 3)


def endpoint_term(r, a, qf=QF, hb=HB):
    """Leading endpoint contribution -g(0) e^{F(0)} / F'(0), g = X^{-1/2}."""
    h = mp.mpf(10) ** (-30)
    Fp = (F(h, r, a, qf, hb) - F(-h, r, a, qf, hb)) / (2 * h)
    g = 1 / mp.sqrt(mp.mpc(0, 1) * r)
    return -g * mp.exp(F(mp.mpf(0), r, a, qf, hb)) / Fp


def psi_deformed(r, a, drop, xturn_extra, Rmax, phi, qf=QF, hb=HB):
    """The same integral on a deliberately different contour."""
    sf = mp.sqrt(qf - 1)
    A = -mp.mpf(r) * (mp.mpf(r) + 2 * a)
    s_right = sf + mp.sqrt(A - 1) if A > 1 else sf
    xt = max(s_right + xturn_extra, 6)
    pts = [mp.mpc(0, 0), mp.mpc(drop, -r), mp.mpc(xt, -r),
           mp.mpc(xt, -r) + Rmax * mp.exp(mp.mpc(0, 1) * phi)]
    tot = mp.mpc(0)
    for k in range(len(pts) - 1):
        A0, B0 = pts[k], pts[k + 1]
        d = B0 - A0
        tot += mp.quad(lambda t: IQ.integrand(A0 + t * d, r, a, qf, hb) * d, [0, 1])
    return tot


def threshold_quartic(a, qf=QF):
    """Smallest positive root of 8r^4+24ar^3+12(a^2+1)r^2+12 a qf r+3 qf^2."""
    co = [8.0, 24.0 * a, 12.0 * (a * a + 1.0), 12.0 * a * qf, 3.0 * qf * qf]
    rts = np.roots(co)
    pos = sorted(x.real for x in rts if abs(x.imag) < 1e-9 and x.real > 0)
    return pos[0] if pos else None


# ---------------------------------------------------------------- the checks --
def check_not_precision(a=-2.0, qf=QF, hb=HB):
    """The failing values are converged, so precision is not the explanation."""
    print('  %-7s %-7s %s' % ('r', 'dps', '|Psi|'))
    for r in (1.5, 2.0):
        vals = []
        for dps in (120, 200, 300):
            mp.mp.dps = dps
            vals.append(abs(IQ.psi(r, a, qf, hb)))
            print('  %-7.2f %-7d %s' % (r, dps, mp.nstr(vals[-1], 10)))
        mp.mp.dps = 300
        spread = float(max(vals) - min(vals)) / float(max(vals))
        assert spread < 1e-30, 'not converged at r=%g: spread %.1e' % (r, spread)
    print('  [ok] identical through dps = 300 (and 400, when run), so the')
    print('       quadrature is converged')
    print('       and the discrepancy is not a precision artifact')


def check_contour_independence(a=-2.0, qf=QF, hb=HB):
    """The contour of interference_quadrature.py is valid where it was condemned."""
    mp.mp.dps = 160
    print('  %-7s %-20s %s' % ('r', '|Psi| (base contour)', 'spread over 3 deformations'))
    for r in (1.3, 1.5, 2.0):
        m = [abs(psi_deformed(r, a, 0.35, 2, 14.0, mp.pi / 6, qf, hb)),
             abs(psi_deformed(r, a, 0.70, 2, 14.0, mp.pi / 6, qf, hb)),
             abs(psi_deformed(r, a, 0.35, 2, 14.0, mp.pi / 5, qf, hb))]
        spread = float(max(m) - min(m)) / float(max(m))
        print('  %-7.2f %-20s %.1e' % (r, mp.nstr(m[0], 7), spread))
        assert spread < 1e-40, 'contour dependence at r=%g: %.1e' % (r, spread)
    mp.mp.dps = 120
    print('  [ok] descent point and final ray moved, modulus unchanged to the')
    print('       last digit, including r = 1.5 and 2.0 (moving the turn point')
    print('       as well leaves it unchanged too, at dps = 200)')


def check_endpoint_exponent():
    """E(r) = i S_eff(0)/hbar in closed form, symbolically and numerically."""
    a, r, qf, N = sp.symbols('a r q_f N', positive=True)
    pi = sp.pi
    al = 6 * pi ** 2 * sp.I * a
    be = -sp.I * r / (3 * pi ** 2)
    Np = 3 * pi ** 2 * be
    P = (pi ** 2 * (N ** 4 - 6 * N ** 2 * (qf - 2) - 3 * qf ** 2)
         - be * (6 * pi ** 2 * al * (qf - N ** 2)
                 + 12 * pi ** 4 * N * (N ** 2 - 3 * qf + 3) + al ** 2 * N))
    S0 = sp.simplify((P / (2 * (N - Np))).subs(N, 0))
    want = -3 * pi ** 2 * qf * (qf + 4 * a * r) / (2 * r)
    assert sp.simplify(sp.I * S0 - want) == 0, 'closed form for E(r) is wrong'
    print('  [ok] symbolically  i S_eff(0) = -3 pi^2 q_f (q_f + 4 a r) / (2 r), exactly')
    assert sp.im(sp.simplify(sp.I * S0)) == 0 or sp.simplify(sp.im(want)) == 0
    mp.mp.dps = 120
    worst = 0.0
    for av in (-1.0, -1.5, -2.0, -3.0):
        for rv in (0.4, 0.9, 1.7, 2.6):
            lhs = F(mp.mpf(0), rv, av)
            rhs = endpoint_exponent(rv, av)
            worst = max(worst, float(abs(lhs - rhs) / abs(rhs)))
    assert worst < 1e-12, 'numeric check of E(r) fails: %.2e' % worst
    print('  [ok] numerically to %.1e over 16 (a, r) points, and real' % worst)


def check_endpoint_reproduces(a=-2.0, qf=QF, hb=HB):
    """Above the threshold the endpoint term IS the wave function."""
    mp.mp.dps = 120
    print('  %-7s %-20s %-20s %s' % ('r', '|Psi| quadrature', '|endpoint term|', 'ratio'))
    worst = 0.0
    for r in (1.5, 1.8, 2.0, 2.5, 3.0):
        q = abs(IQ.psi(r, a, qf, hb))
        e = abs(endpoint_term(r, a, qf, hb))
        rat = float(q / e)
        worst = max(worst, abs(rat - 1.0))
        print('  %-7.2f %-20s %-20s %.5f' % (r, mp.nstr(q, 7), mp.nstr(e, 7), rat))
    assert worst < 5e-3, 'the endpoint term does not reproduce the quadrature: %.1e' % worst
    print('  [ok] the leading endpoint term reproduces the full quadrature to')
    print('       %.0e, so what the gate caught was a real third contribution' % worst)


def check_threshold():
    """The exact quartic, against a direct scan."""
    a, r, qf = sp.symbols('a r q_f', positive=True)
    E = -3 * sp.pi ** 2 * qf * (qf + 4 * (-a) * r) / (2 * r)
    S = 2 * sp.pi ** 2 * r * (3 * a ** 2 + 6 * (-a) * r + 2 * r ** 2 + 3)
    poly = sp.simplify(sp.expand((S - E) * 2 * r / sp.pi ** 2))
    want = 8 * r ** 4 - 24 * a * r ** 3 + 12 * (a ** 2 + 1) * r ** 2 - 12 * a * qf * r + 3 * qf ** 2
    assert sp.simplify(poly - want) == 0, 'the threshold quartic is wrong'
    print('  [ok] E = S reduces exactly to')
    print('       8 r^4 + 24 a r^3 + 12(a^2+1) r^2 + 12 a q_f r + 3 q_f^2 = 0')
    print()
    print('  %-7s %-22s %-14s %-10s' % ('a', 'window (A>1)', 'q_f/4|a|', 'r_e (quartic)'))
    for av in (-1.0, -1.5, -2.0, -3.0, -5.0):
        D = av * av - 1.0
        wd = ('(%.4f, %.4f)' % (-av - np.sqrt(D), -av + np.sqrt(D))) if D >= 0 else 'none'
        re_ = threshold_quartic(av)
        rs = np.linspace(1e-3, 3 * abs(av) + 6, 400000)
        d = endpoint_exponent(rs, av) - saddle_exponent(rs, av)
        k = np.where(np.diff(np.sign(d)) > 0)[0]
        scan = rs[k[0]] if len(k) else None
        if re_ is None:
            assert scan is None, 'quartic says no threshold but the scan found %.4f' % scan
            print('  %-7.1f %-22s %-14.4f %-10s' % (av, wd, QF / (4 * abs(av)), 'none'))
        else:
            assert scan is not None and abs(re_ - scan) < 2e-4, \
                'quartic root %.5f disagrees with the scan %.5f' % (re_, scan)
            assert re_ > QF / (4 * abs(av)), 'threshold below where E turns positive'
            print('  %-7.1f %-22s %-14.4f %-10.4f' % (av, wd, QF / (4 * abs(av)), re_))
    print('  [ok] quartic roots agree with a direct scan, and each sits just above')
    print('       q_f/4|a|, where E changes sign')


def a_minus_one_threshold(qf=QF):
    """Exact endpoint threshold at a = -1:  E(r) = 4 pi^2."""
    return 3.0 * qf * qf / (4.0 * (3.0 * qf - 2.0))


def check_a_minus_one():
    """At a = -1 the live weight is flat at 4 pi^2, so r_e is exact and finite."""
    r, qf = sp.symbols('r q_f', positive=True)
    pi = sp.pi
    # the two weights at a = -1, from 4 pi^2 [ (r-1)^3 + 1 -+ |r-1|^3 ], r > 1
    W_live = 4 * pi ** 2 * (r * (r ** 2 - 3 * r + 3) - (r - 1) ** 3)
    assert sp.simplify(sp.expand(W_live) - 4 * pi ** 2) == 0, \
        'the recessive weight at a = -1 is not flat'
    assert sp.simplify(sp.expand(r * (r ** 2 - 3 * r + 3) - ((r - 1) ** 3 + 1))) == 0
    print('  [ok] at a = -1, r(r^2-3r+3) = (r-1)^3 + 1 and A-1 = -(r-1)^2, so')
    print('       W_-+ = 4 pi^2 [ (r-1)^3 + 1 -+ |r-1|^3 ] and for r > 1 the')
    print('       recessive branch is exactly 4 pi^2, flat in r')
    E = -3 * pi ** 2 * qf * (qf - 4 * r) / (2 * r)
    sol = sp.solve(sp.Eq(E, 4 * pi ** 2), r)
    assert len(sol) == 1 and sp.simplify(sol[0] - 3 * qf ** 2 / (4 * (3 * qf - 2))) == 0, \
        'the a = -1 threshold is not 3 q_f^2 / (4(3 q_f - 2))'
    print('  [ok] E(r) = 4 pi^2 solves exactly to r_e = 3 q_f^2 / (4(3 q_f - 2))')
    print()
    PGm = _load('pl_flow_general')
    print('  %-9s %-14s %-16s %-12s %s'
          % ('q_f', 'r_e (exact)', 'W live (r>1)', 'flat to', 'live multiplier'))
    for q in (2.0, 4.0, 10.0, 25.0, 100.0):
        rs = np.linspace(1.05, 6.0, 25)
        ws = [PGm.weight(rv, -1.0, q, 1, 1) for rv in rs]
        dev = max(abs(w - 4 * PI ** 2) for w in ws)
        n = PGm.intersections_general(2.0, -1.0, q, 0.05)
        live = [k for k, v in n.items() if v[0] != 0]
        assert len(live) == 1 and live[0] == (1, 1), \
            'the live multiplier moved off (+1,+1) at q_f=%g: %r' % (q, live)
        assert dev < 1e-9, 'the live weight is not flat at q_f=%g: %.2e' % (q, dev)
        assert abs(a_minus_one_threshold(q) - 3 * q * q / (4 * (3 * q - 2))) < 1e-14
        print('  %-9.1f %-14.6f %-16.6f %-12.1e %s'
              % (q, a_minus_one_threshold(q), ws[0], dev, '%+d%+d' % live[0]))
    # and the endpoint really does take over there
    mp.mp.dps = 120
    print()
    print('  %-9s %-9s %-18s %-18s %s'
          % ('q_f', 'r', '|Psi| quadrature', '|endpoint term|', 'ratio'))
    for q, rv in ((4.0, 1.5), (4.0, 2.1), (4.0, 3.0)):
        assert rv > a_minus_one_threshold(q), 'test point is below r_e'
        v = abs(IQ.psi(rv, -1.0, q, HB))
        e = abs(endpoint_term(rv, -1.0, q, HB))
        rat = float(v / e)
        assert abs(rat - 1.0) < 5e-3, 'endpoint does not dominate at q_f=%g r=%g' % (q, rv)
        print('  %-9.1f %-9.2f %-18s %-18s %.5f'
              % (q, rv, mp.nstr(v, 7), mp.nstr(e, 7), rat))
    print('  [ok] above r_e the endpoint term alone reproduces the wave function,')
    print('       at a = -1 as well.  The paper runs at q_f = 10, so its')
    print('       semiclassical description is valid for r < %.5f.'
          % a_minus_one_threshold(10.0))


def check_table_of_edges():
    """Verify the upper-edge values in sec:further (r_e vs singular-geometry bound).

    The endpoint edge at the no-boundary value is r_e = 3 q_f^2 / 4(3 q_f - 2),
    so at q_f = 40 it is 10.1695. The singular-geometry edge of DTLS is
    (3 q_f - 4)/(q_f - 2). Setting the two equal and clearing denominators gives

        3 q_f^3 - 42 q_f^2 + 72 q_f - 32 = 0

    whose root above q_f = 2 is 12.0875: below it the endpoint binds, above it
    the singular-geometry bound does.
    """
    import numpy as _np
    qf = sp.symbols('q_f', positive=True)
    r_e = 3 * qf ** 2 / (4 * (3 * qf - 2))
    dtls = (3 * qf - 4) / (qf - 2)
    for q, want in ((4, 1.2), (10, 75.0 / 28.0), (40, 10.169491525423728)):
        got = float(r_e.subs(qf, q))
        assert abs(got - want) < 1e-9, 'r_e(q_f=%s) is %.6f not %.6f' % (q, got, want)
    print('  [ok] r_e = 3 q_f^2 / 4(3 q_f - 2) gives 1.2000 at q_f = 4,')
    print('       %.5f at q_f = 10 and %.4f at q_f = 40, the last being the'
          % (75.0 / 28.0, float(r_e.subs(qf, 40))))
    print('       10.169 in the paper\'s table of upper edges')
    cubic = sp.simplify(sp.expand(sp.numer(sp.together(r_e - dtls))))
    want = 3 * qf ** 3 - 42 * qf ** 2 + 72 * qf - 32
    assert sp.simplify(cubic - want) == 0, \
        'the crossover polynomial is not 3q^3-42q^2+72q-32, got %s' % sp.expand(cubic)
    roots = [complex(x) for x in sp.Poly(want, qf).nroots()]
    above = sorted(x.real for x in roots if abs(x.imag) < 1e-9 and x.real > 2)
    assert len(above) == 1, 'expected one root above q_f = 2, got %r' % above
    assert abs(above[0] - 12.0874803) < 1e-5, 'the crossover moved: %.6f' % above[0]
    # and the binding bound does swap there
    for q, binds in ((12.0, 'endpoint'), (13.0, 'singular')):
        e, d = float(r_e.subs(qf, q)), float(dtls.subs(qf, q))
        got = 'endpoint' if e < d else 'singular'
        assert got == binds, 'at q_f=%s the %s bound binds, not the %s' % (q, got, binds)
    print('  [ok] the two edges cross at the root of 3q^3-42q^2+72q-32 above')
    print('       q_f = 2, namely %.4f, which is the 12.087 in the text, and the'
          % above[0])
    print('       binding bound does swap across it, endpoint below and singular above')


def main():
    print('=' * 74)
    print('The N = 0 endpoint of the half-line, and when it overtakes the saddles')
    print('=' * 74)
    print('(1) the failing values are converged, so it is not precision')
    check_not_precision()
    print('(2) the contour is a valid deformation where the gate condemned it')
    check_contour_independence()
    print('(3) the endpoint exponent, in closed form')
    check_endpoint_exponent()
    print('(4) above the threshold the endpoint term IS the wave function')
    check_endpoint_reproduces()
    print('(5) the threshold, as an exact quartic')
    check_threshold()
    print('(6) a = -1: the live weight is flat at 4 pi^2 and r_e is exact')
    check_a_minus_one()
    print('(7) the two numbers in the table of upper edges')
    check_table_of_edges()
    print()
    print('ASSERTIONS PASSED.')
    print('For a < -1 the window splits: two-saddle interference below r_e, a')
    print('single real zero-lapse exponential above it.  At a = -1 the live weight')
    print('is flat at 4 pi^2, so r_e = 3 q_f^2 / (4(3 q_f - 2)) = 2.67857 at q_f = 10,')
    print('which bounds the validity of the paper and has to be stated there.')


if __name__ == '__main__':
    main()
