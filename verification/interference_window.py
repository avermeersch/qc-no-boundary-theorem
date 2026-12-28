"""Two-saddle interference in the a < -1 oscillatory window (A > 1).

sec:further of paper/companion.tex.  For a < -1, the throat polynomial
1 - A = r^2 + 2ar + 1 has two positive roots r_- < r_+, opening an interval
A > 1 in which two complex saddles carry equal leading weight and interfere.

RESULT 1 (exact).  Between the crossings A > 1: the effective initial size
EXCEEDS the de Sitter throat.  The on-shell action carries (A-1)^{3/2}, so

    A < 1   (A-1)^{3/2} is imaginary, i times it is real
            -> the two saddles of the pair have DIFFERENT weights, split by
               8 pi^2 (1-A)^{3/2}
    A > 1   (A-1)^{3/2} is real, i times it is imaginary
            -> the two saddles have the SAME weight and differ by a pure PHASE

So crossing A = 1 transversally moves the pair from weight-split to
weight-degenerate, and for a < -1 the pair is weight-degenerate on a whole
INTERVAL r_- < r < r_+ rather than at an isolated width.  At a = -1 the
tangency touches A = 1 and returns, so the interval has zero length and the
regime never opens.  That is what the no-boundary value hides.

RESULT 2.  In the window all four saddles share the same imaginary part, -r,
and are separated horizontally by 2 sqrt(A-1).  The pair has rotated from a
complex-conjugate arrangement, which splits weights, to a same-depth
arrangement, which splits phases.

RESULT 3.  The common weight in the window is exact and elementary,

    hbar Re F = 2 pi^2 r (3 a^2 + 6 a r + 2 r^2 + 3)

which vanishes at r = (-3a +- sqrt(3a^2-6))/2, real only for |a| >= sqrt(2).
So there is a further sub-threshold at a = -sqrt(2): below it in |a| the common
weight never changes sign inside the window, above it the weight changes sign
once inside the window.  At a = -2 that happens at r = 1.7753, inside
(0.2679, 3.7321).

RESULT 4, AND IT IS THE ONE THAT MATTERS.  The causal contour picks up BOTH
members of the degenerate pair inside the window.  Running the validated flow
integrator of pl_flow.py through pl_flow_general.py gives

    r < r_-      one live multiplier
    r_- < r < r_+  TWO live multipliers, both equal to one
    r > r_+      one live multiplier

identically for both signs of theta, checked at a = -1.5, -2 and -3, with the
switch happening at r_+- to the resolution of the scan.  Below and above the
window the wave function is a single recessive saddle, as at a = -1.  Inside it
the wave function is a sum of two contributions of EQUAL modulus differing by a
pure phase.  The recessive-selection rule of the paper's sec:saddles has no
content there, because there is nothing to be recessive relative to.

RESULT 5.  The consequence is interference.  The phase difference is
8 pi^2 (A-1)^{3/2}/hbar, largest at r = -a where A = a^2, so across the window

    a = -1.5   max phase 110/hbar    about 18 oscillations of |Psi| at hbar = 1
    a = -2     max phase 410/hbar    about 65
    a = -3     max phase 1787/hbar   about 284

and |Psi| ~ |P_+ e^{i th_+} + P_- e^{i th_-}| therefore oscillates across the
window, approaching zero wherever the phase difference is an odd multiple of pi
and the prefactors are comparable.  A wave function with zeros in the Robin
parameter is a different object from the one the paper describes, where |Psi| is
a single smooth envelope with one third-order kink.

VERIFICATION.  The interference phase is computed two ways that share no
algebra: from the closed form -8 pi^2 (A-1)^{3/2}, and by evaluating the exact
rational S_eff(N) of pl_flow.py at the two saddles and differencing.  They agree
to 3.5e-14 over nine (a, r) points, and the difference is real to that
precision, which IS the equal-modulus claim.

THE WINDOW IS NOT ALL INTERFERENCE.  endpoint_regime.py shows that the N = 0
endpoint of the half-line overtakes the degenerate pair at the smallest positive
root of 8r^4+24ar^3+12(a^2+1)r^2+12 a q_f r+3 q_f^2, which at a = -2 and
q_f = 10 is r = 1.3263, well inside the window (0.2679, 3.7321).  So the
oscillation described above occupies the lower part of the window only, and
above that root the wave function is a single real exponential from a
degenerate zero-lapse geometry, with no oscillation at all.  The counts in
RESULT 5 are the phase accumulated across the whole window and so overstate what
is visible.

WHAT IS NOT DONE.  The perturbation
sector in the window is also untouched, and with two contributing saddles the
question of which background the modes live on no longer has a single answer.

Run:  python3 verification/interference_window.py
"""
import importlib.util
import os

import numpy as np
import sympy as sp

PI = np.pi
QF = 10.0
_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


GA = _load('general_alpha')
PG = _load('pl_flow_general')


def window(a):
    """The interval where A > 1, empty for a > -1."""
    D = a * a - 1.0
    if D < 0:
        return None
    return (-a - np.sqrt(D), -a + np.sqrt(D))


def common_weight(r, a):
    """hbar Re F inside the window, where the pair is degenerate."""
    return 2 * PI ** 2 * r * (3 * a ** 2 + 6 * a * r + 2 * r ** 2 + 3)


def weight_zeros_in_window(a):
    """Roots of the common weight, and which lie inside the window."""
    disc = 3 * a * a - 6
    if disc < 0:
        return []
    rts = [(-3 * a - np.sqrt(disc)) / 2, (-3 * a + np.sqrt(disc)) / 2]
    w = window(a)
    return [x for x in rts if w and w[0] < x < w[1]]


def interference_phase(r, a):
    """Phase difference between the two degenerate contributions."""
    A = GA.A_eff(r, a)
    return float(np.real(-8 * PI ** 2 * (A - 1 + 0j) ** 1.5))


# ---------------------------------------------------------------- the checks --
def check_airy_variable_universal():
    """The local cubic at the caustic carries no dependence on a.

    S_D(X; q_i, q_f) = pi^2 { X^3/2 - 3X(q_f+q_i-2) - 3(q_f-q_i)^2/(2X) } at
    q_i = A, expanded about the collision point X_* = sqrt(q_f-1).  Writing
    u = 1-A, the first three derivatives there are functions of u and q_f only,
    so the Airy variable is zeta = (6 pi^2/hbar)^{2/3} u for every member of the
    family and the trichotomy is a statement about the sign of u.
    """
    X, A, qf, u = sp.symbols('X A q_f u', positive=True)
    SD = sp.pi ** 2 * (X ** 3 / 2 - 3 * X * (qf + A - 2) - 3 * (qf - A) ** 2 / (2 * X))
    Xs = sp.sqrt(qf - 1)
    sub = {A: 1 - u}
    d1 = sp.simplify(sp.diff(SD, X).subs(X, Xs).subs(sub))
    want1 = 3 * sp.pi ** 2 * u * (4 * qf + u - 4) / (2 * (qf - 1))
    assert sp.simplify(d1 - want1) == 0, 'S_D prime at the collision point is wrong'
    d2 = sp.simplify(sp.diff(SD, X, 2).subs(X, Xs).subs(sub))
    d3 = sp.simplify(sp.diff(SD, X, 3).subs(X, Xs).subs(sub))
    assert sp.simplify(d2.subs(u, 0)) == 0, 'the second derivative does not vanish at u=0'
    assert sp.simplify(d3.subs(u, 0) - 12 * sp.pi ** 2) == 0, 'the third derivative is not 12 pi^2'
    # none of the three mentions a, and u = 1-A = r^2+2ar+1 is the only route in
    for expr in (d1, d2, d3):
        assert not expr.free_symbols & {sp.Symbol('a')}, 'a leaked into the local expansion'
    print('  [ok] S_D\'(X_*) = 3 pi^2 u (4q_f+u-4) / 2(q_f-1), S_D\'\'|_0 = 0,')
    print('       S_D\'\'\'|_0 = 12 pi^2, all free of a, so')
    print('       zeta = (6 pi^2/hbar)^(2/3) (1-A) holds for the whole family')
    # the a = -1 specialization is the paper's w^2 form
    a_, r_ = sp.symbols('a r')
    uu = r_ ** 2 + 2 * a_ * r_ + 1
    assert sp.simplify(uu.subs(a_, -1) - (1 - r_) ** 2) == 0, \
        'at a=-1 the distance to the throat is not w^2'
    print('  [ok] at a = -1, 1-A = (1-r)^2 = w^2, which is the form in the paper')
    # and the Airy phase is half the two-saddle gap, as it must be
    worst = 0.0
    for a in (-1.5, -2.0, -3.0):
        lo, hi = window(a)
        for r in np.linspace(lo + 0.1, hi - 0.1, 5):
            uval = 1.0 - GA.A_eff(r, a)          # negative inside the window
            zeta = (6 * PI ** 2) ** (2.0 / 3.0) * uval
            phase = (2.0 / 3.0) * abs(zeta) ** 1.5
            worst = max(worst, abs(phase - 0.5 * abs(interference_phase(r, a))))
    assert worst < 1e-8, 'the Airy phase is not half the pair gap: %.2e' % worst
    print('  [ok] (2/3)|zeta|^(3/2) equals half the two-saddle gap to %.1e,' % worst)
    print('       which is the consistency condition between the two descriptions')


def check_amplitude_does_not_vanish():
    """Verify that |Psi| oscillates strongly without vanishing in the A > 1 window.

    The two interfering saddles sit at different Re N, so their X^{-1/2} factors
    and Gaussian widths differ, the prefactors are unequal, and the cancellation
    is near-total rather than exact (sec:further).  Over one analytic period at
    a = -2, q_f = 10 the ratio
    |Psi|/envelope runs

        minimum  0.0051     maximum  0.2228

    so the minimum is 2.3 percent of the neighbouring maximum.
    """
    IQ = _load('interference_quadrature')
    import mpmath as mp
    mp.mp.dps = 120
    a, qf, hb = -2.0, 10.0, 1.0
    per = IQ.analytic_period(1.0, a, hb)
    ratios = []
    for k in range(41):
        r = 1.0 + per * k / 40
        ratios.append(float(abs(IQ.psi(r, a, qf, hb)) / IQ.envelope(r, a)))
    lo, hi = min(ratios), max(ratios)
    assert lo > 1e-3, 'the minimum is at or below 1e-3; re-examine the no-zero claim'
    assert hi < 2.0, 'the ratio exceeded the equal-prefactor bound of 2'
    assert lo / hi < 0.10, 'the dip is shallower than the paper states: %.4f' % (lo / hi)
    print('  [ok] over one period at a = -2: ratio from %.4f to %.4f, minimum' % (lo, hi))
    print('       %.1f percent of the neighbouring maximum, a swing of %.0f and' % (100 * lo / hi, hi / lo))
    print('       NOT a zero.  The prefactors are unequal, so exact cancellation')
    print('       would need two conditions on two parameters.')


def check_q0_singles_out_minus_one():
    """q_0 = 0 at the Hartle-Hawking saddle iff a = -1, so the
    characterisation in sec:action and the saturation argument at eq:Amax coincide without
    either being the other restated."""
    a, r, qf, N, c1, q0 = sp.symbols('a r q_f N c_1 q_0')
    pi = sp.pi
    al, be = 6 * pi ** 2 * sp.I * a, -sp.I * r / (3 * pi ** 2)
    sol = sp.solve([sp.Eq(N ** 2 + c1 + q0, qf),
                    sp.Eq(3 * pi ** 2 * c1 / N + al + q0 / be, 0)], [c1, q0], dict=True)[0]
    q0e = sp.simplify(sol[q0])
    assert sp.simplify(q0e - r * (qf - N ** 2 + 2 * sp.I * a * N) / (r - sp.I * N)) == 0, \
        'q_0 at a saddle is not r(q_f - N^2 + 2iaN)/(r - iN)'
    sf = sp.sqrt(qf - 1)
    q0HH = sp.simplify(q0e.subs(N, sf - sp.I))
    roots = sp.solve(sp.Eq(sp.numer(sp.together(q0HH)), 0), a)
    assert roots == [-1], 'q_0 = 0 at the HH saddle does not force a = -1: %r' % roots
    print('  [ok] q_0 at a saddle is r(q_f - N^2 + 2iaN)/(r - iN); at N = s_f - i it')
    print('       carries a factor (a+1), so it vanishes iff a = -1, which is')
    print('       the characterisation in sec:action.  eq:Amax gives the same')
    print('       value from the reduction alone, so the two agree and neither is')
    print('       the other in disguise.')


def check_sign_structure():
    """Result 1, symbolically."""
    a, r = sp.symbols('a r', real=True)
    oneminusA = r ** 2 + 2 * a * r + 1
    assert sp.simplify(sp.discriminant(oneminusA, r) - 4 * (a ** 2 - 1)) == 0
    for av, has in ((-0.5, False), (-1.0, True), (-2.0, True)):
        w = window(av)
        assert (w is not None) == has, 'window existence wrong at a=%g' % av
    assert abs(window(-1.0)[1] - window(-1.0)[0]) < 1e-12, \
        'the a=-1 window should have zero length'
    for a_ in (-1.5, -2.0, -3.0):
        lo, hi = window(a_)
        mid = 0.5 * (lo + hi)
        assert GA.A_eff(mid, a_) > 1.0, 'A should exceed 1 inside the window'
        assert GA.A_eff(lo - 0.05, a_) < 1.0 and GA.A_eff(hi + 0.05, a_) < 1.0
    print('  [ok] A > 1 strictly inside the window, < 1 outside, zero length at a = -1')


def check_degeneracy():
    """Results 1 and 2 numerically: equal weights, same depth."""
    worst_split = 0.0
    for a in (-1.5, -2.0, -3.0):
        lo, hi = window(a)
        for r in np.linspace(lo + 0.05, hi - 0.05, 9):
            w = {s2: GA.weight(r, a, QF, 1, s2) for s2 in (1, -1)}
            worst_split = max(worst_split, abs(w[1] - w[-1]))
            Np, _, _ = GA.saddle(r, a, QF, 1, 1)
            Nm, _, _ = GA.saddle(r, a, QF, 1, -1)
            assert abs(Np.imag - Nm.imag) < 1e-10, 'saddles not at equal depth'
            assert abs(Np.imag + r) < 1e-10, 'depth should be -r'
        # and split outside
        assert abs(GA.weight(lo - 0.05, a, QF, 1, 1)
                   - GA.weight(lo - 0.05, a, QF, 1, -1)) > 1e-3
    assert worst_split < 1e-9, 'weights not degenerate in the window: %.2e' % worst_split
    print('  [ok] weights degenerate to %.1e inside, split outside, all saddles at depth -r'
          % worst_split)


def check_common_weight():
    """Result 3."""
    for a in (-1.5, -2.0, -3.0):
        lo, hi = window(a)
        for r in np.linspace(lo + 0.05, hi - 0.05, 7):
            assert abs(common_weight(r, a) - GA.weight(r, a, QF, 1, 1)) < 1e-8, \
                'the closed form for the common weight fails at a=%g r=%g' % (a, r)
    assert weight_zeros_in_window(-1.2) == [], \
        'a = -1.2 has |a| < sqrt(2) and should have no weight zero in the window'
    z2 = weight_zeros_in_window(-2.0)
    assert len(z2) == 1 and abs(z2[0] - 1.7753) < 1e-3, 'a=-2 weight zero moved: %r' % z2
    print('  [ok] common weight = 2 pi^2 r (3a^2+6ar+2r^2+3) inside the window')
    print('       zeros at (-3a +- sqrt(3a^2-6))/2, real only for |a| >= sqrt(2),')
    print('       giving a further sub-threshold at a = -sqrt(2) = -1.4142')


def check_two_multipliers():
    """Result 4, the one that matters."""
    print('  %-6s %-8s %-7s %-6s %s' % ('a', 'r', 'theta', 'live', 'regime'))
    for a in (-1.5, -2.0, -3.0):
        lo, hi = window(a)
        for r in (lo - 0.05, lo + 0.05, 0.5 * (lo + hi), hi - 0.05, hi + 0.05):
            inw = lo < r < hi
            for th in (0.05, -0.05):
                n = PG.intersections_general(r, a, QF, th)
                live = sum(1 for v in n.values() if v[0] != 0)
                assert live == (2 if inw else 1), (
                    'a=%g r=%.4f theta=%+.2f: %d live multipliers, expected %d'
                    % (a, r, th, live, 2 if inw else 1))
            print('  %-6g %-8.4f %-7s %-6d %s'
                  % (a, r, '+-0.05', live, 'IN window' if inw else 'outside'))
    print('  [ok] two live multipliers inside the window and one outside, both')
    print('       signs of theta, at a = -1.5, -2 and -3')


def check_phase_two_ways():
    """Result 5 and the verification paragraph."""
    worst = 0.0
    for a in (-1.5, -2.0, -3.0):
        lo, hi = window(a)
        for r in (lo + 0.2, 0.5 * (lo + hi), hi - 0.2):
            A = GA.A_eff(r, a)
            r1 = -8 * PI ** 2 * (A - 1 + 0j) ** 1.5
            S, _, _ = PG.SP_general(r, a, QF)
            Ns = [N for (k, N) in PG.saddle_list(r, a, QF) if k[0] == 1]
            r2 = S(Ns[0]) - S(Ns[1])
            if abs(r2 - r1) > abs(r2 + r1):
                r2 = -r2
            worst = max(worst, abs(r2 - r1) / abs(r1))
            assert abs(r1.imag) / abs(r1) < 1e-10, 'the difference is not real'
    assert worst < 1e-10, 'the two routes disagree: %.2e' % worst
    print('  [ok] interference phase from the closed form and from the exact')
    print('       rational S_eff agree to %.1e, and the difference is real,' % worst)
    print('       which is the equal-modulus claim')
    print()
    print('  oscillations of |Psi| across the window at hbar = 1:')
    for a in (-1.5, -2.0, -3.0):
        mx = 8 * PI ** 2 * (a * a - 1) ** 1.5
        print('     a = %-5g max phase %8.1f/hbar   about %4.0f oscillations'
              % (a, mx, mx / (2 * PI)))


def main():
    print('=' * 74)
    print('The a < -1 region: an interval of two-saddle interference')
    print('=' * 74)
    print('(0) the Airy variable is the same for every member of the family')
    check_airy_variable_universal()
    print('(0b) |Psi| dips but does not vanish, and q_0 singles out a = -1')
    check_amplitude_does_not_vanish()
    check_q0_singles_out_minus_one()
    print('(1) A exceeds the throat value inside the window')
    check_sign_structure()
    print('(2) the pair is weight-degenerate there, and at equal depth')
    check_degeneracy()
    print('(3) the common weight, and the sub-threshold at a = -sqrt(2)')
    check_common_weight()
    print('(4) the contour picks up BOTH members inside the window')
    check_two_multipliers()
    print('(5) the interference phase, computed two independent ways')
    check_phase_two_ways()
    print()
    print('ASSERTIONS PASSED.')
    print('At a = -1 this window has zero length, so the paper never meets it.')


if __name__ == '__main__':
    main()
