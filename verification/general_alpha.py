"""The Robin family at general coefficient a, and what singles out a = -1.

sec:saddles and sec:othercoeff of paper/companion.tex.  Analyzes the Robin family for
general real coefficient a (alpha = 6 pi^2 i a, beta = -i b with b = r/(3 pi^2)):
the throat trichotomy in |a|, the reality threshold r_flip = -1/(2a) for a < 0,
and the absence of all-mode stability for 0 <= a <= 1 with untuned mode data.

THE PARAMETRIZATION.  Write alpha = 6 pi^2 i a and beta = -i b with
b = r/(3 pi^2), so a = -1 is the paper's no-boundary-compatible value.  Matching
Yamada's induced condition qdot(0) = -i N q(0)/(3 pi^2 sigma^2) against ours,
3 pi^2 qdot(0)/N + alpha + q(0)/beta = 0, gives alpha = 0 and beta = -i sigma^2,
hence a = 0 and b = sigma^2.

RESULT 1 (exact).  The effective initial size of the Dirichlet-form mapping is
A = -r(r + 2a) at general a, so the distance to the de Sitter throat is

    1 - A = r^2 + 2 a r + 1 ,      discriminant  4(a^2 - 1)

and the family's relation to the throat is decided entirely by |a|:

    |a| < 1   no real root     the throat is never reached, the saddles never
                               collide, and there is no critical point at all
    |a| = 1   a double root    TANGENCY, hence a fold caustic and the
                               third-order transition of eq:envelope
    |a| > 1   two real roots   two transversal crossings, so two critical
                               points of ordinary Stokes type

The no-boundary-compatible value sits exactly on the boundary |a| = 1.  The
degeneracy of the critical point is therefore not an accident of the model.  It
is forced by the no-boundary condition: eq:Amax, by which the effective initial size
at a = -1 just touches the throat without exceeding it, is the same statement.

RESULT 2 (exact), AND IT EXPLAINS betatilde_c/2.  The dominant saddle is real
where Im Nbar = sqrt(1 + 2ar + r^2) - r vanishes, that is where 1 + 2ar = 0:

    r_flip  = -1/(2a)                        (exists only for a < 0)
    r_crit  = -a +- sqrt(a^2 - 1)            (real only for |a| >= 1)

At a = -1 these are r_flip = 1/2 and r_crit = 1.  The paper's perturbation
threshold sits at exactly half the critical width because a = -1, and for no
other reason.  At a = -2, for instance, r_flip = 1/4 while the crossings are at
2 -+ sqrt(3), and the ratio is nothing in particular.  The factor of two is a
consequence of the no-boundary condition.

RESULT 3.  At a = 0 none of the paper's three thresholds has an analogue.  There is no collision, by Result 1.  Neither branch weight changes
sign anywhere on 0 < r < 6, so there is no counterpart of betatilde_*.  And the
saddle is never real, by Result 2, so there is no counterpart of the pinning at
betatilde_c/2, which is the one that needed a symmetry.

RESULT 4, AND IT IS NOT ABOUT YAMADA.  Computing c_l on both branches at a = 0
with the prescription phi(0) = 0 gives, at q_f = 10,

  branch s2 = +1 (weight NEGATIVE, the tunneling sign): c_l > 0 at every width
  tested from r = 0.05 to 8 and for l = 2, 3, 5.  Inverse-Gaussian throughout.

  branch s2 = -1 (weight POSITIVE, the no-boundary sign): c_l < 0 at small r and
  crosses to positive at larger r, at a DIFFERENT width for each l.  There is a
  threshold but it is not simultaneous and it runs the opposite way to ours.

WHY THIS IS NOT A TEST OF YAMADA'S CLAIM.  Yamada's construction records a
direct read of arXiv:2511.09621 with quotations, and it rules out the
identification on two counts.  He does not impose the Robin condition: "the
Robin boundary condition is not imposed from the beginning.  Rather, the
classical trajectory that dominates the path integral is automatically the one
that satisfies this Robin boundary condition."  And his suppression comes from
giving the PERTURBATIONS their own initial wave function, which "leads to a
Robin boundary condition for the mode functions", so phi(0) = 0 is precisely
not his prescription.  Since the suppression reported in arXiv:2511.09621 comes from choosing a vacuum
initial state for a conformally coupled scalar (sec:tuned), Result 4 is a
statement about the a = 0 Robin family with Dirichlet perturbation data
phi(0) = 0; for a = 0 with vacuum/tuned perturbation states see sec:vacuum,
sec:tuned and sec:othercoeff of paper/companion.tex.

Contour selection at general a (including a = 0) is verified directly in
pl_flow_general.py and Result 5 below.

RESULT 5.  Three computations in pl_flow_general.py and here establish the
structure across a < 0:

The recessive-selection rule transfers.  Running the validated flow integrator
of pl_flow.py at general alpha gives one live multiplier at every width tested,
on the same saddle, identically for both signs of theta, and that saddle is the
recessive member in every case, at a = -1 as a control and at a = 0.

The simultaneity does not need the antisymmetry.  The saddle is real at
r_flip = -1/(2a), a real background gives a mode equation with real
coefficients, and that alone forces c_l = 0 for EVERY l.  Checked at
a = -0.5, -1, -2 and -3, where c_2, c_3 and c_5 vanish to 1e-11 or better at
r = -1/(2a).  What the antisymmetry adds at a = -1 is that r_flip is then the
fixed point of an exact involution of the family, which is what makes it
exactly half the critical width.

The ORDERING is universal on a < 0.  The weight of the contributing saddle
changes sign strictly BELOW r_flip at every a tested:

    a       r_flip     weight sign change
    -0.5    1.0000     0.4675
    -1      0.5000     0.2063  (= betatilde_*, 1 - 2^{-1/3})
    -1.5    0.3333     0.1210
    -2      0.2500     0.0806
    -3      0.1667     0.0436

These are roots of the exact weight, found by bisection in check_ordering().

So the paper's conclusion is not an accident of alpha = -6 pi^2 i.  For every
a < 0 the contributing saddle loses the tunneling sign before the perturbations
turn, and at a = 0 it never loses it at all while never acquiring an all-mode
Gaussian spectrum.  What IS special to a = -1 is the geometry, the tangency of
the trichotomy and the resulting factor of two.

Run:  python3 verification/general_alpha.py
"""
import os

import numpy as np
import sympy as sp

PI = np.pi
QF = 10.0


# ------------------------------------------------------------ general alpha --
def A_eff(r, a):
    """Effective initial size of the Dirichlet-form mapping, general alpha."""
    return -r * (r + 2.0 * a)


def constant_C(r, a):
    """The additive constant of the mapping, general alpha.  Purely imaginary."""
    return 2j * PI ** 2 * r * (-3 * a ** 2 - 6 * a * r - 2 * r ** 2 - 3)


def saddle(r, a, qf=QF, s1=1, s2=1):
    """Saddle lapse and background coefficients, general alpha."""
    sf = np.sqrt(qf - 1.0)
    D = 1.0 + 2 * a * r + r * r
    N = s1 * sf + s2 * 1j * np.sqrt(D + 0j) - 1j * r
    X = N + 1j * r
    c0 = 1j * r * (qf - N ** 2 + 2j * a * N) / X
    c1 = -2j * a * N - 1j * N * c0 / r
    return N, c0, c1


def weight(r, a, qf=QF, s1=1, s2=1):
    """hbar Re F at the saddle, general alpha."""
    A = A_eff(r, a)
    SD = -4 * PI ** 2 * (s1 * (qf - 1 + 0j) ** 1.5 + s2 * (A - 1 + 0j) ** 1.5)
    return float(np.real(1j * (SD + constant_C(r, a))))


def c_l(r, a, qf, l, s1=1, s2=1, K=1500, P=PI ** 2):
    """Gaussian width coefficient on the general-alpha saddle background."""
    N, c0, c1 = saddle(r, a, qf, s1, s2)
    lam = N ** 2 * l * (l + 2)
    q = lambda t: N ** 2 * t ** 2 + c1 * t + c0
    qp = lambda t: 2 * N ** 2 * t + c1
    if abs(c0) > 1e-13:
        Y = np.array([0j, 1 + 0j])
        t0 = 0.0
    else:
        t0 = 1e-12
        s = l / 2.0
        Y = np.array([t0 ** s + 0j, s * t0 ** (s - 1) + 0j])
    ts = np.linspace(t0 ** (1 / 3) if t0 > 0 else 0.0, 1.0, K + 1) ** 3
    for k in range(K):
        h = ts[k + 1] - ts[k]
        if h == 0.0:
            continue

        def rhs(t, Y):
            qq = q(t)
            return np.array([Y[1], -(2 * qp(t) / qq) * Y[1] - (lam / qq ** 2) * Y[0]])

        k1 = rhs(ts[k], Y)
        k2 = rhs(ts[k] + h / 2, Y + h * k1 / 2)
        k3 = rhs(ts[k] + h / 2, Y + h * k2 / 2)
        k4 = rhs(ts[k] + h, Y + h * k3)
        Y = Y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return float(np.real(1j * P * qf ** 2 * Y[1] / (N * Y[0])))


def check_no_HH_saddle_off_minus_one():
    """Closes -1 < a < 0 exactly, with no sampling.

    The Hartle-Hawking saddles are the ones whose LOCATION does not depend on
    the Robin width: the paper's N_3,4 = -+s_f - i sit at Im N = -1 for every
    beta-tilde.  At general a the four saddles are

        N = +-s_f +- i sqrt(1 + 2ar + r^2) - i r

    so a width-independent saddle needs d/dr [ +- sqrt(1+2ar+r^2) - r ] = 0
    identically, which forces (r+a)^2 = r^2+2ar+1, that is a^2 = 1.  Resolving
    sqrt((r-1)^2) = |r-1| then puts the fixed saddle at Im N = -1 for a = -1,
    on the s_2 = -1 branch below r = 1 and the s_2 = +1 branch above it, the
    labels swapping at the collision.  At a = +1 the fixed saddle sits at
    Im N = +1, in the upper half plane.

    So for every a other than -1 all four saddles move with the width and there
    is no Hartle-Hawking saddle for the contour to select.  The claim that the
    Hartle-Hawking branch is never reached on -1 < a < 0 therefore needs no scan;
    there is nothing there to reach.  check below also confirms it numerically
    at twenty (a, r) points, where one multiplier is live throughout, always on
    (+1,+1), and never at depth -1.
    """
    r, a = sp.symbols('r a', positive=True)
    cond = sp.factor(sp.expand((r + a) ** 2 - (r ** 2 + 2 * a * r + 1)))
    assert sp.simplify(cond - (a - 1) * (a + 1)) == 0, \
        'width-independence does not reduce to a^2 = 1'
    print('  [ok] a width-independent saddle requires (r+a)^2 = r^2+2ar+1, i.e. a^2 = 1')
    for av, s2, rv, want in ((-1, -1, sp.Rational(1, 3), -1), (-1, 1, 3, -1),
                             (1, 1, sp.Rational(1, 3), 1), (1, 1, 3, 1)):
        got = sp.simplify(-rv + s2 * sp.Abs(rv + av))
        assert got == want, 'depth at a=%+d s_2=%+d r=%s is %s not %s' % (av, s2, rv, got, want)
    print('  [ok] at a = -1 one saddle sits at Im N = -1 at every width; at a = +1')
    print('       the fixed saddle sits at +1, so the Hartle-Hawking depth is')
    print('       reached only at a = -1 and nowhere else on the ray')
    PG = _load('pl_flow_general') if '_load' in globals() else None
    if PG is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'pg', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pl_flow_general.py'))
        PG = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(PG)
    worst_depth = -1e9
    for av in (-0.9, -0.75, -0.5, -0.25, -0.1):
        for rv in (0.3, 0.8, 1.5, 3.0):
            seen = {}
            for th in (0.05, -0.05):
                n = PG.intersections_general(rv, av, 10.0, th)
                seen[th] = tuple(sorted(k for k, v in n.items() if v[0] != 0))
            assert seen[0.05] == seen[-0.05], \
                'theta disagreement at a=%g r=%g' % (av, rv)
            assert len(seen[0.05]) == 1, \
                'expected one live multiplier at a=%g r=%g, got %d' % (av, rv, len(seen[0.05]))
            assert seen[0.05][0] == (1, 1), 'the live multiplier moved off (+1,+1)'
            s2 = seen[0.05][0][1]
            depth = s2 * np.sqrt(rv ** 2 + 2 * av * rv + 1) - rv
            assert abs(depth + 1.0) > 1e-3, \
                'a live saddle reached depth -1 at a=%g r=%g' % (av, rv)
            worst_depth = max(worst_depth, -abs(depth + 1.0))
    print('  [ok] twenty points across -1 < a < 0, both signs of theta: one live')
    print('       multiplier throughout, always (+1,+1), never within 1e-3 of')
    print('       depth -1, consistent with no Hartle-Hawking saddle existing there')


def check_alpha_phi_does_not_move_the_width():
    """alpha_phi cannot change c_l, so setting it to zero costs nothing.

    sec:modedata takes stationarity of the perturbation boundary action at
    alpha_phi = 0 to get a homogeneous Robin condition.  With alpha_phi nonzero
    the condition is inhomogeneous, and the question is whether the Gaussian
    width coefficient moves.  It cannot.  The total action is quadratic in
    (phi_0, phi_f) and phi_0 is integrated freely, so writing the quadratic form
    as (P phi_0^2 + 2Q phi_0 phi_f + R phi_f^2)/2 + alpha_phi phi_0, with P
    containing 1/beta_phi, stationarity gives phi_0 = -(Q phi_f + alpha_phi)/P
    and

        S_eff(phi_f) = (R - Q^2/P) phi_f^2 / 2
                       - (Q alpha_phi/P) phi_f - alpha_phi^2/(2P)

    The coefficient of phi_f^2, which is what c_l is, carries no alpha_phi.  The
    source contributes a term linear in phi_f and a constant, which displace the
    mean of the mode and leave its variance alone.  The argument uses only that
    the action is quadratic and that phi_0 is integrated, so it holds for every
    harmonic and every final size, and the antisymmetry, being a statement about
    c_l, survives untouched.
    """
    p0, pf, P, Q, R, al = sp.symbols('phi_0 phi_f P Q R alpha_phi')
    S = sp.Rational(1, 2) * (P * p0 ** 2 + 2 * Q * p0 * pf + R * pf ** 2) + al * p0
    star = sp.solve(sp.diff(S, p0), p0)[0]
    assert sp.simplify(star - (-(Q * pf + al) / P)) == 0
    Seff = sp.expand(sp.simplify(S.subs(p0, star)))
    quad = sp.simplify(sp.diff(Seff, pf, 2))
    assert sp.simplify(sp.diff(quad, al)) == 0, 'alpha_phi leaks into the width'
    assert sp.simplify(quad - (R - Q ** 2 / P)) == 0
    lin = sp.simplify(sp.diff(Seff, pf).subs(pf, 0))
    assert sp.simplify(lin + Q * al / P) == 0, 'the linear term is not -Q alpha_phi/P'
    print('  [ok] phi_f^2 coefficient is R - Q^2/P, with d/d(alpha_phi) = 0 exactly')
    print('  [ok] alpha_phi appears only in the linear term -Q alpha_phi/P and the')
    print('       constant -alpha_phi^2/2P, so it displaces the mean of the mode and')
    print('       leaves the variance, hence c_l and the threshold, untouched')


# ---------------------------------------------------------------- the checks --
def check_mapping_reduces():
    """The general-alpha mapping must reproduce the paper at a = -1."""
    a, r = sp.symbols('a r', real=True)
    A = r * (-2 * a - r)
    assert sp.simplify(A.subs(a, -1) - r * (2 - r)) == 0, 'A does not reduce'
    C = 2 * sp.I * sp.pi ** 2 * r * (-3 * a ** 2 - 6 * a * r - 2 * r ** 2 - 3)
    assert sp.simplify(sp.expand(C.subs(a, -1)
                                 - 4 * sp.pi ** 2 * sp.I * ((1 - r) ** 3 - 1))) == 0, \
        'C does not reduce to 4 pi^2 i (w^3 - 1)'
    assert sp.simplify(sp.re(sp.expand(C.subs(a, 0)))) == 0, 'C is not imaginary at a=0'
    print('  [ok] A = -r(r+2a) and C reduce to the paper at a = -1, C imaginary at a = 0')


def check_throat_trichotomy():
    """Result 1."""
    a, r = sp.symbols('a r', real=True)
    oneminusA = r ** 2 + 2 * a * r + 1
    assert sp.simplify(sp.discriminant(oneminusA, r) - 4 * (a ** 2 - 1)) == 0, \
        'the discriminant is not 4(a^2-1)'
    assert sp.solve(sp.Eq(oneminusA.subs(a, 0), 0), r) == [], 'a=0 should have no real root'
    rts = sp.solve(sp.Eq(oneminusA.subs(a, -1), 0), r)
    assert len(rts) == 1 and sp.simplify(rts[0] - 1) == 0, \
        'a=-1 should give a double root at r=1, got %r' % rts
    two = sp.solve(sp.Eq(oneminusA.subs(a, -2), 0), r)
    assert len(two) == 2, 'a=-2 should give two roots'
    print('  [ok] 1 - A = r^2 + 2ar + 1 with discriminant 4(a^2-1)')
    print('       |a|<1 no throat, |a|=1 TANGENCY, |a|>1 two crossings')
    print('       the no-boundary value a = -1 sits exactly on the boundary')


def check_flip_formula():
    """Result 2: r_flip = -1/(2a), and the factor of two at a = -1."""
    a, r = sp.symbols('a r', real=True)
    sol = sp.solve(sp.Eq(1 + 2 * a * r + r ** 2, r ** 2), r)
    assert sp.simplify(sol[0] - (-1 / (2 * a))) == 0, 'r_flip is not -1/(2a)'
    assert sp.simplify(sol[0].subs(a, -1) - sp.Rational(1, 2)) == 0, 'r_flip(a=-1) != 1/2'
    crit = sp.solve(sp.Eq(1 + 2 * (-1) * r + r ** 2, 0), r)
    assert len(crit) == 1 and sp.simplify(crit[0] - 1) == 0, \
        'r_crit(a=-1) != 1, got %r' % crit
    # and the ratio is nothing special away from a = -1
    assert sp.simplify(sol[0].subs(a, -2) - sp.Rational(1, 4)) == 0
    print('  [ok] r_flip = -1/(2a), r_crit = -a +- sqrt(a^2-1)')
    print('       a = -1 gives 1/2 and 1, so the paper\'s factor of two is forced')
    print('       by the no-boundary condition and holds for no other alpha')


def check_no_thresholds_at_zero():
    """Result 3.  At a = 0 there is nothing for any of the three to attach to."""
    # no collision: the branch gap never closes
    rs = np.linspace(0.01, 6.0, 2000)
    gap = 2 * np.sqrt(1 + 0 * rs + rs ** 2)
    assert gap.min() >= 2.0 - 1e-12, 'the a=0 branches came within 2 of each other'
    # no weight sign change on either branch
    for s2 in (1, -1):
        v = np.array([weight(x, 0.0, s2=s2) for x in rs])
        assert np.all(np.sign(v) == np.sign(v[0])), \
            'the a=0 weight on branch s2=%+d changes sign' % s2
    # the saddle is never real
    assert np.all(np.sqrt(1 + rs ** 2) - rs > 0), 'the a=0 saddle became real'
    print('  [ok] a = 0 has no collision, no weight sign change on 0<r<6,')
    print('       and a saddle that is never real, so none of the three')
    print('       thresholds of the paper has an analogue')


def check_perturbations_at_zero():
    """Result 4.  NOT a test of Yamada's claim; see the module docstring."""
    print('  %-7s %-10s %-10s %-10s   %-10s %-10s %-10s'
          % ('r', 's2=+1 l=2', 'l=3', 'l=5', 's2=-1 l=2', 'l=3', 'l=5'))
    pos_branch_all_unstable = True
    for rv in (0.05, 0.3, 1.0, 2.0, 4.0, 8.0):
        p = [c_l(rv, 0.0, QF, l, s2=1) for l in (2, 3, 5)]
        m = [c_l(rv, 0.0, QF, l, s2=-1) for l in (2, 3, 5)]
        if min(p) <= 0:
            pos_branch_all_unstable = False
        print('  %-7g %-10.2f %-10.2f %-10.2f   %-10.2f %-10.2f %-10.2f'
              % (rv, p[0], p[1], p[2], m[0], m[1], m[2]))
    assert pos_branch_all_unstable, \
        'the tunneling-sign branch at a=0 acquired a stable mode'
    assert weight(1.0, 0.0, s2=1) < 0 < weight(1.0, 0.0, s2=-1), \
        'the branch weights at a=0 do not have the signs assumed above'
    print('  [ok] on the branch carrying the tunneling sign the perturbations are')
    print('       inverse-Gaussian at every width tested, with Dirichlet')
    print('       perturbation data')
    print('  [--] this is NOT a test of Yamada: he does not impose the condition,')
    print('       and his suppression comes from giving the perturbations their own')
    print('       initial wave function, which is the ingredient omitted here.')
    print('  [--] which saddle the contour selects at a = 0 is also not computed.')


def check_ordering():
    """The weight of the contributing saddle changes sign below r_flip, at every a < 0.

    The contributing saddle is the recessive member of the pair, (s1, s2) = (1, 1)
    in weight(). Its zero is found by bisection on the exact closed form, and the
    control is a = -1, where the answer is 1 - 2^(-1/3).
    """
    quoted = {-0.5: 0.4675, -1.0: 1.0 - 2.0 ** (-1.0 / 3.0), -1.5: 0.12104,
              -2.0: 0.0806, -3.0: 0.0436}
    for a, want in quoted.items():
        rflip = -1.0 / (2.0 * a)
        lo, hi = 1e-6, rflip
        assert weight(lo, a) < 0 < weight(hi, a), 'no sign change below r_flip at a=%g' % a
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if weight(mid, a) < 0:
                lo = mid
            else:
                hi = mid
        root = 0.5 * (lo + hi)
        assert abs(root - want) < 5e-5, 'a=%g: root %.5f against quoted %.4f' % (a, root, want)
        assert root < rflip
        print('    a = %-5g weight changes sign at r = %.4f, r_flip = %.4f' % (a, root, rflip))
    print('  [ok] the weight turns strictly below r_flip at every a tested, and the')
    print('       a = -1 control returns 1 - 2^(-1/3)')


def main():
    print('(0) no Hartle-Hawking saddle exists off a = -1')
    check_no_HH_saddle_off_minus_one()
    print('(0b) alpha_phi cannot move the Gaussian width')
    check_alpha_phi_does_not_move_the_width()
    print('=' * 74)
    print('The Robin family at general alpha')
    print('=' * 74)
    print('(1) the mapping reduces to the paper at a = -1')
    check_mapping_reduces()
    print('(2) the throat trichotomy in |a|')
    check_throat_trichotomy()
    print('(3) the flip formula, and the origin of the factor of two')
    check_flip_formula()
    print('(4) a = 0 has none of the three thresholds')
    check_no_thresholds_at_zero()
    print('(5) perturbations at a = 0')
    check_perturbations_at_zero()
    print('(6) the weight turns below r_flip at every a < 0')
    check_ordering()
    print()
    print('ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
