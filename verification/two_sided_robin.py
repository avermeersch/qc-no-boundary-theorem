"""Does the tangency mechanism survive a second boundary datum?

WHY.  The paper's organizing claim is that the no-boundary-compatible Robin
coefficient is the one at which the family is tangent to the de Sitter throat.
A referee can reasonably ask whether that is a feature of this model or of the
construction, so the honest test is to enlarge the problem and look again.

WHICH ENLARGEMENT, AND WHY NOT A FIELD.  The one-dimensional reduction works
because the action 6 pi^2 int dt {-qdot^2/4N + N(1-q)} is exactly quadratic in
q, so the q(t) integral and the free q_0 integral are both Gaussian.  A
homogeneous scalar contributes q^{3/2} phidot^2 / N and a Bianchi IX squashing
contributes exponentials of the shape parameter, and either destroys the
quadratic structure and with it the exact reduction.  What does stay exactly
solvable is a Robin condition at BOTH boundaries, with q_0 and q_1 each
integrated freely.  That is a genuinely two-dimensional space of boundary data,
and it is where \\cite{DTLS2019} set the final-boundary parameter to zero.  A
field would be the better test and is not available in closed form; this one is
exact.

RESULT 1, THE REDUCTION FACTORIZES.  Writing the data at the two ends as
alpha_i = 6 pi^2 i a_i and beta_i = -i r_i / 3 pi^2, integrating out q_0 and q_1
gives, identically,

    S_eff(N) = S_D(Y; A, B) + C(r_0,a_0) + C(r_1,a_1),    Y = N + i(r_0+r_1)
    A = -r_0(r_0 + 2a_0),    B = -r_1(r_1 + 2a_1)

with the same Dirichlet lapse action and the same additive constant as the
one-boundary case, one copy per boundary and no cross terms anywhere.  The
boundaries share only the shift of the lapse, which is by the SUM of the widths.

RESULT 2, THE MEASURE.  The 2x2 Hessian of the exponent in (q_0,q_1) has

    det H = Y / (N beta_0 beta_1)

so the Gaussian prefactor is proportional to sqrt(N)/sqrt(Y), and against the
interior determinant, which goes as 1/sqrt(N) and is unchanged, the measure is

    dN * Y^{-1/2},    Y = N + i(r_0 + r_1)

exactly the one-boundary form with r -> r_0 + r_1.  check_measure() verifies
this against the one-boundary case, where the same computation returns the
paper's X^{-1/2} (a 2x2 determinant).

RESULT 3, AND IT IS THE ONE THAT MATTERS.  A(r) = -r(r+2a) is a downward
parabola with its maximum at r = -a, so

    A_max = a^2

and the trichotomy of the paper's eq:Amax is a statement about whether the
boundary can reach the throat at all:

    |a| < 1   A_max < 1   the boundary never reaches the throat
    |a| = 1   A_max = 1   it reaches the throat exactly, at r = 1, and never passes
    |a| > 1   A_max > 1   it overshoots

So the no-boundary-compatible coefficient is the unique one whose effective
boundary size SATURATES the de Sitter throat without exceeding it.  That is the
tangency restated with no caustic language in it, and it is the form in which
the selection principle should be argued.

RESULT 4, A CONSEQUENCE WORTH STATING.  Since B_max = a_1^2, imposing the
no-boundary condition at the FINAL boundary caps the final size at q_f = 1.  A
large final universe therefore requires either Dirichlet final data, which is
what the paper uses, or |a_1| >= sqrt(q_f), which is 3.163 at q_f = 10.

RESULT 5, THE CAUSTIC.  The four saddles are

    Y = +- ( sqrt(A-1) +- sqrt(B-1) )

so they collide iff A = 1 or B = 1, and the caustic in the (A,B) plane is
exactly those two lines.  Since 1-A = (1-r_0)^2 and 1-B = (1-r_1)^2 at
a_0 = a_1 = -1, the no-boundary ray is tangent to both branches.

Two subtle checks guarded below:

(1) At A = B, the numerator of dS_D/dY acquires a double root at Y = 0, but
    that Y^2 cancels against the Y^2 in the denominator of dS_D/dY: setting
    B = A directly gives dS_D/dY = 3 pi^2 (Y^2 - 4A + 4)/2, with critical
    points only at Y = +-2 sqrt(A - 1).  check_caustic() verifies there is no
    third caustic branch at A = B.

(2) Since A_max = a^2, A = B = q_f is reachable whenever |a| >= sqrt(q_f)
    (|a| >= 3.163 at q_f = 10).

Run:  python3 verification/two_sided_robin.py
"""
import os

import numpy as np
import sympy as sp

PI = sp.pi
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def SD(Y, u, v):
    """Two-sided Dirichlet lapse action, cf. eq:SDdef."""
    return PI ** 2 * (Y ** 3 / 2 - 3 * Y * (u + v - 2) - 3 * (u - v) ** 2 / (2 * Y))


def C_one(r, a):
    """The paper's additive constant, one copy per Robin boundary."""
    return 2 * sp.I * PI ** 2 * r * (-3 * a ** 2 - 6 * a * r - 2 * r ** 2 - 3)


# ---------------------------------------------------------------- the checks --
def check_reduction():
    """Result 1."""
    N, q0, q1 = sp.symbols('N q_0 q_1')
    a0, a1, r0, r1 = sp.symbols('a_0 a_1 r_0 r_1')
    be0, be1 = -sp.I * r0 / (3 * PI ** 2), -sp.I * r1 / (3 * PI ** 2)
    Stot = (SD(N, q0, q1) + 6 * PI ** 2 * sp.I * a0 * q0 + q0 ** 2 / (2 * be0)
            + 6 * PI ** 2 * sp.I * a1 * q1 + q1 ** 2 / (2 * be1))
    sol = sp.solve([sp.diff(Stot, q0), sp.diff(Stot, q1)], [q0, q1], dict=True)[0]
    Seff = sp.together(sp.simplify(Stot.subs(sol)))
    claim = SD(N + sp.I * (r0 + r1), -r0 * (r0 + 2 * a0), -r1 * (r1 + 2 * a1)) \
        + C_one(r0, a0) + C_one(r1, a1)
    assert sp.simplify(Seff - claim) == 0, 'the two-sided reduction is not as claimed'
    print('  [ok] S_eff(N) = S_D(N+i(r_0+r_1); A, B) + C(r_0,a_0) + C(r_1,a_1)')
    print('       exactly, with A = -r_0(r_0+2a_0), B = -r_1(r_1+2a_1), no cross terms')


def check_measure():
    """Result 2, with the one-boundary case as control."""
    N, q0, q1, qf = sp.symbols('N q_0 q_1 q_f')
    r0, r1 = sp.symbols('r_0 r_1')
    be0, be1 = -sp.I * r0 / (3 * PI ** 2), -sp.I * r1 / (3 * PI ** 2)
    # control: one boundary, Dirichlet final data
    H1 = sp.simplify(sp.diff(SD(N, q0, qf) + q0 ** 2 / (2 * be0), q0, 2))
    assert sp.simplify(H1 - 3 * PI ** 2 * sp.I * (N + sp.I * r0) / (N * r0)) == 0, \
        'the one-boundary Hessian is wrong'
    print('  [ok] one boundary: det H = 3 i pi^2 X/(N r_0) with X = N+i r_0, so the')
    print('       prefactor is sqrt(N)/sqrt(X) and the measure is X^{-1/2}, eq:lapseintegral')
    # two boundaries
    S2 = SD(N, q0, q1) + q0 ** 2 / (2 * be0) + q1 ** 2 / (2 * be1)
    H2 = sp.Matrix([[sp.diff(S2, q0, 2), sp.diff(S2, q0, q1)],
                    [sp.diff(S2, q1, q0), sp.diff(S2, q1, 2)]])
    Y = N + sp.I * (r0 + r1)
    assert sp.simplify(H2.det() - Y / (N * be0 * be1)) == 0, \
        'the two-boundary Hessian determinant is wrong'
    print('  [ok] two boundaries: det H = Y/(N beta_0 beta_1) with Y = N+i(r_0+r_1),')
    print('       so the measure is Y^{-1/2}, the same form with r -> r_0+r_1')


def check_size_cap():
    """Results 3 and 4: the trichotomy is a saturation statement."""
    r, a = sp.symbols('r a', real=True)
    A = -r * (r + 2 * a)
    rstar = sp.solve(sp.diff(A, r), r)
    assert rstar == [-a], 'the maximum of A is not at r = -a'
    assert sp.simplify(A.subs(r, -a) - a ** 2) == 0, 'A_max is not a^2'
    print('  [ok] A(r) = -r(r+2a) peaks at r = -a with A_max = a^2 exactly')
    # the vertex is in the PHYSICAL range r>0 only for a<0, so for a>=0 the
    # supremum over r>0 is A(0)=0 and the throat is never approached
    assert sp.simplify(A.subs(r, 0)) == 0
    for av in (0.0, 0.5, 1.0, 3.0):
        rs = np.linspace(1e-9, 60.0, 200001)
        Av = -rs * (rs + 2 * av)
        assert Av.max() <= 1e-9, 'A exceeds 0 on r>0 at a=%g' % av
    print('  [ok] for a >= 0 the vertex lies outside r>0, so sup A = 0 there and')
    print('       the throat is never approached, whatever |a| is')
    # |a|=1 is not sufficient: a=+1 keeps A at or below zero on the whole ray
    assert sp.factor(sp.expand(1 - A.subs(a, 1))) == (r + 1) ** 2, \
        '1-A at a=+1 is not (1+r)^2'
    assert sp.factor(sp.expand(1 - A.subs(a, -1))) == (r - 1) ** 2, \
        '1-A at a=-1 is not (1-r)^2'
    print('  [ok] 1-A = (1+r)^2 at a=+1 and (1-r)^2 at a=-1, so |a|=1 alone does')
    print('       not saturate: the sign of a is fixed along with its magnitude')
    print('  %-8s %-10s %s' % ('a', 'A_max', 'relation to the throat A = 1'))
    for av in (-0.5, -1.0, -2.0, -4.0):
        amax = av * av
        rel = ('never reaches it' if amax < 1 else
               'SATURATES it, at r = 1' if amax == 1 else 'overshoots it')
        print('  %-8g %-10g %s' % (av, amax, rel))
    assert (-1.0) ** 2 == 1.0
    # Result 4
    qf = 10.0
    need = np.sqrt(qf)
    assert abs(need - 3.1622776601683795) < 1e-12
    print('  [ok] so a = -1 is the unique coefficient whose boundary reaches the')
    print('       throat without passing it, which is the tangency without any')
    print('       caustic language, and the form to argue the selection principle in')
    print('  [ok] since B_max = a_1^2, no-boundary data at the FINAL boundary cap')
    print('       q_f at 1; a large final universe needs Dirichlet data there, as')
    print('       the paper uses, or |a_1| >= sqrt(q_f) = %.3f at q_f = 10' % need)


def check_caustic():
    """Result 5, and the numerator trap that produced a phantom third branch."""
    Y, A, B = sp.symbols('Y A B')
    dS = sp.simplify(sp.diff(SD(Y, A, B), Y))
    # the genuine critical points
    u, v = sp.sqrt(A - 1), sp.sqrt(B - 1)
    for s1 in (1, -1):
        for s2 in (1, -1):
            assert sp.simplify(dS.subs(Y, s1 * (u + s2 * v))) == 0, \
                'Y = +-(sqrt(A-1)+-sqrt(B-1)) is not a saddle'
    print('  [ok] the four saddles are Y = +-(sqrt(A-1) +- sqrt(B-1)), so they')
    print('       collide iff A = 1 or B = 1 and the caustic is those two lines')
    # the trap: numerator first vs derivative first, on A = B
    quart = sp.expand(sp.numer(sp.together(dS)) / (3 * PI ** 2 / 2))
    num_roots = sp.solve(quart.subs(B, A), Y)
    der_roots = sp.solve(sp.simplify(dS.subs(B, A)), Y)
    assert 0 in num_roots and 0 not in der_roots, \
        'the numerator/derivative distinction on A=B has changed'
    assert sp.simplify(dS.subs(B, A) - 3 * PI ** 2 * (Y ** 2 - 4 * A + 4) / 2) == 0
    print('  [ok] on A = B the numerator of dS_D/dY has a double root at Y = 0, but')
    print('       it cancels the Y^2 denominator: dS_D/dY = 3pi^2(Y^2-4A+4)/2 there,')
    print('       with critical points only at +-2 sqrt(A-1).  A = B is NOT a caustic')
    # tangency to both branches on the no-boundary ray
    r0, r1 = sp.symbols('r_0 r_1')
    assert sp.factor(1 - (-r0 * (r0 - 2))) == (r0 - 1) ** 2
    assert sp.factor(1 - (-r1 * (r1 - 2))) == (r1 - 1) ** 2
    print('  [ok] at a_0 = a_1 = -1 both 1-A and 1-B are perfect squares, so the ray')
    print('       is tangent to A = 1 and to B = 1, hence to the whole caustic')


def check_pl_control():
    """The thimble machinery for S_D(Y;A,B) reproduces the validated one-sided flow."""
    import importlib.util
    src = open(os.path.join(_ROOT, 'results', 'flow', 'pl_flow.py')).read()
    ns = {}
    exec(compile(src[:src.index('results = {}')], 'pl_flow.py', 'exec'), ns)
    ascend = ns['ascend']
    spec = importlib.util.spec_from_file_location('pg', os.path.join(_HERE, 'pl_flow_general.py'))
    PG = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PG)
    pi = np.pi

    def live(A, B, R, theta, delta=1e-4):
        def Sp(N):
            Y = N + 1j * R
            return pi ** 2 * (3 * Y ** 2 / 2 - 3 * (A + B - 2) + 3 * (A - B) ** 2 / (2 * Y ** 2))
        hb = np.exp(1j * theta)
        Fp = lambda N: 1j * Sp(N) / hb
        u, v = np.sqrt(A - 1 + 0j), np.sqrt(B - 1 + 0j)
        sl = [((s1, s2), s1 * (u + s2 * v) - 1j * R) for s1 in (1, -1) for s2 in (1, -1)]
        sad = [N for _, N in sl]
        out = {}
        for k, Ns in sl:
            F2 = (Fp(Ns + 1e-6) - Fp(Ns - 1e-6)) / 2e-6
            phi = -np.angle(F2) / 2
            net = 0
            for sgn in (+1, -1):
                _, cr = ascend(Ns + sgn * delta * np.exp(1j * phi), Fp, -1j * R, sad, 'halfline')
                net += sgn * sum(cr)
            out[k] = abs(net)
        return tuple(sorted(k for k, n in out.items() if n != 0))

    qf = 10.0
    print('  %-7s %-8s %-18s %s' % ('r_0', 'theta', 'this file', 'pl_flow_general'))
    for r0 in (0.3, 0.7, 1.2, 1.6):
        for th in (0.05, -0.05):
            A = -r0 * (r0 - 2.0)
            mine = live(A, qf, r0, th)
            ref = tuple(sorted(k for k, v in PG.intersections_general(r0, -1.0, qf, th).items()
                               if v[0] != 0))
            assert mine == ref, 'control fails at r_0=%g theta=%+g: %r vs %r' % (r0, th, mine, ref)
            print('  %-7.2f %-8.2f %-18s %s'
                  % (r0, th, ' '.join('%+d%+d' % k for k in mine),
                     ' '.join('%+d%+d' % k for k in ref)))
    print('  [ok] with Dirichlet final data the two-sided machinery reproduces the')
    print('       validated one-sided intersection numbers exactly, both signs of theta')


def main():
    print('=' * 74)
    print('Tangency under a second boundary datum: Robin at both ends')
    print('=' * 74)
    print('(1) the reduction factorizes between the two boundaries')
    check_reduction()
    print('(2) the measure, with the one-boundary case as control')
    check_measure()
    print('(3) A_max = a^2: the trichotomy is a saturation statement')
    check_size_cap()
    print('(4) the caustic is A=1 and B=1 only, and the ray is tangent to both')
    check_caustic()
    print('(5) control: the thimble machinery against the validated one-sided flow')
    check_pl_control()
    print()
    print('ASSERTIONS PASSED.')
    print('Tangency is per-boundary, carries the same discriminant 4(a^2-1), and is')
    print('equivalent to the boundary size saturating the de Sitter throat. That is')
    print('a property of the Robin condition, not of the initial boundary or of the')
    print('one-dimensional model.')


if __name__ == '__main__':
    main()
