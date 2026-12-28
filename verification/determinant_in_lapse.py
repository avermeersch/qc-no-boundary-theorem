"""The one-loop determinant inside the lapse integral: branch locus and zeros.

sec:detlapse and app:determinant of paper/companion.tex.  Away from the saddle, the
fluctuation determinant y_l(1;N) enters the one-loop lapse integrand as
y_l(1;N)^{-g_l/2} with g_l = 2(l+3)(l-1).  This script maps its singular-background
branch locus and locates representative determinant zeros and causal-contour
crossings in the complex lapse plane.

THE BACKGROUND AT GENERAL LAPSE.  Solving qddot = 2N^2 with q(1) = q_f and the
Robin condition at general complex N, rather than at a saddle, gives
q = N^2 t^2 + c1 t + c0 with

    c0 = i r [ s_f^2 - (N+i)^2 ] / X ,    X = N + i r ,
    c1 = i N ( 2 - c0/r )

verified against the known saddle backgrounds to 1e-15.  Note that
c0 = i r (s_f - N - i)(s_f + N + i)/X vanishes identically in r at N = +-s_f - i,
the Hartle-Hawking saddles.  That is the no-boundary compatibility of
alpha = -6 pi^2 i, seen as a statement in the lapse plane rather than at a
saddle, and it is why the Dirichlet mode normalisation degenerates on that
branch.

RESULT 1 (exact).  Multiplying through by X turns the condition qbar(t;N) = 0
into a CUBIC in N at each t,

    t(t-1) N^3 + i r (t^2-1) N^2 + [t(q_f-2r)+2r] N + i r q_f = 0

whose t-sweep is the locus where the determinant loses analyticity, because the
mode equation then has a singular point inside the integration interval.  The
endpoints are already special: t -> 0 gives N^2 + 2iN - q_f = 0, the
Hartle-Hawking saddles, and t -> 1 gives N = -i r, the pole of the effective
action.  This locus is the same object as the singular-geometry bound of
DTLS Eq. (68) (eq:dtlsedge) that sets an upper edge of the family, now
resolved in the lapse plane.

RESULT 2 (asymptotic, exact coefficient).  Setting t = 1 - delta and
M = q_f/delta, the escaping root is N = +-sqrt(M) + B with the O(M) balance
3B + 2 i r - B - i r = 0, the four terms coming from N^3, from 2 i r N^2, from
-M N and from the constant -i r M.  Hence B = -i r/2 and the locus asymptotes to

    Im N -> -r/2

confirmed to twelve digits.  For r <= 2 that asymptote is the highest point of
the locus, so sup Im N = -r/2 exactly.  For r > 2 the highest point moves to an
interior t near 0.2 and sits just above -1, reaching -0.949 at r = 3.25 and
q_f = 10.  Either way the locus is strictly in the lower half-plane, so the
causal contour is clear of it with margin min(r/2, ~0.95).  The margin vanishes
only as r -> 0, which is the Dirichlet limit where the Robin construction
degenerates anyway.

RESULT 3.  The determinants have genuine zeros in the lapse plane, conjugate
points of the mode problem, and they sit close to the causal contour.  At
q_f = 10 they are found near N ~ 3, which is to say near s_f, at distances
between 0.01 and 0.5 below the contour over 0.3 <= r <= 1.9.  Each enters the
integrand as a square-root branch point, not a pole, since the determinant
appears to the power -d_l/2.

RESULT 4, AND THE COMPLICATION.  Tracking a zero by continuation in r, with
steps small enough that the Newton seed is always the previous root, each zero
family crosses the contour Im N = 0 at its own Robin parameter.  There is MORE
THAN ONE FAMILY PER HARMONIC, and the crossings do not respect any bound we
have been able to establish:

    l = 2, family A (continued from r = 0.5)      crosses at r = 0.1594
    l = 2, family B (seeded at 3.162 - 0.150i)    crosses at r = 0.4600
    l = 3, family A                               crosses at r = 0.2854
    l = 3, family B (seeded at 3.615 - 0.509i)    crosses at r = 0.1467
    l = 5, family A                               crosses at r = 0.3153
    l = 5, family B (seeded at 3.030 - 0.059i)    crosses at r = 0.5920

Below its crossing a family's branch point sits ABOVE the contour, so the
one-loop integrand has branch points on the wrong side of the causal contour
and a one-loop treatment there needs a prescription that the leading-order
treatment does not.

The l = 5 B crossing at 0.5920 lies inside the stabilised window
betatilde_c/2 < betatilde < betatilde_c.  Multiple zero families exist per
harmonic, spanning both sides of r = 1/2 (see determinant_zero_census.py for
the systematic grid census).

This does not alter the saddle-point fluctuation exponents c_l, which are
evaluated on the nonsingular contributing saddle, but shows that deforming the
causal contour onto the steepest-descent thimble encounters determinant zeros
away from the saddle (sec:detlapse).

RESULT 5.  In the convention t_b = i[S_eff(Nbar) - S_eff(N_b)], the induced
Borel singularities are generically complex, and none of those sampled lies on
the positive real axis.  At r = 0.7 the l = 2 singularity sits at |t_b| = 1.93
against |t_0| = 2.13 for the partner saddle; at r = 1.2 the partner saddle
remains closer (|t_0| = 0.63 against |t_b| = 9.07).

SCOPE.  This script establishes the cubic branch locus, its -r/2 asymptote, and
seeded continuation of representative zero families.  For the systematic
grid census of causal-contour crossings across l = 2, 3, 5, 10 see
determinant_zero_census.py; for enclosed zeros between the half-line and the
thimble see thimble_zero_defence.py and swept_zeros.py; for direct one-loop
quadrature see direct_one_loop.py.

Run:  python3 verification/determinant_in_lapse.py
"""
import numpy as np

PI = np.pi
QF = 10.0


# ------------------------------------------------- background at general lapse --
def background_general(Nv, r, qf):
    """c0, c1 for qbar = N^2 t^2 + c1 t + c0 at general complex lapse."""
    sf = np.sqrt(qf - 1.0)
    X = Nv + 1j * r
    c0 = 1j * r * (sf ** 2 - (Nv + 1j) ** 2) / X
    return c0, 1j * Nv * (2.0 - c0 / r)


def y_of_lapse(Nv, r, qf, l, K=2200):
    """y_l(1;N) on the general-N background, Gelfand-Yaglom data (0, 1)."""
    c0, c1 = background_general(Nv, r, qf)
    lam = Nv ** 2 * l * (l + 2)
    q = lambda t: Nv ** 2 * t ** 2 + c1 * t + c0
    qp = lambda t: 2.0 * Nv ** 2 * t + c1

    def rhs(t, Y):
        qq = q(t)
        return np.array([Y[1], -(2.0 * qp(t) / qq) * Y[1] - (lam / qq ** 2) * Y[0]])

    Y = np.array([0j, 1 + 0j])
    ts = np.linspace(0.0, 1.0, K + 1) ** 3
    for k in range(K):
        h = ts[k + 1] - ts[k]
        if h == 0.0:
            continue
        k1 = rhs(ts[k], Y)
        k2 = rhs(ts[k] + h / 2, Y + h * k1 / 2)
        k3 = rhs(ts[k] + h / 2, Y + h * k2 / 2)
        k4 = rhs(ts[k] + h, Y + h * k3)
        Y = Y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return Y[0]


def newton_zero(N0, r, qf, l, steps=30, h=1e-7, cap=0.08, K=2200):
    N = N0
    for _ in range(steps):
        f = y_of_lapse(N, r, qf, l, K)
        fp = (y_of_lapse(N + h, r, qf, l, K)
              - y_of_lapse(N - h, r, qf, l, K)) / (2 * h)
        if fp == 0:
            break
        st = f / fp
        if abs(st) > cap:
            st *= cap / abs(st)
        N = N - st
        if abs(st) < 1e-13:
            break
    return N, abs(y_of_lapse(N, r, qf, l, K))


# ------------------------------------------------------------- the branch locus --
def locus_roots(t, r, qf):
    return np.roots([t * (t - 1), 1j * r * (t * t - 1),
                     t * (qf - 2 * r) + 2 * r, 1j * r * qf])


def sup_im_locus(r, qf, nt=40000):
    ts = np.concatenate([np.linspace(1e-9, 0.999, nt),
                         1 - np.logspace(-12, -3, 4000)])
    best, arg = -1e9, None
    for t in ts:
        for z in locus_roots(t, r, qf):
            if z.imag > best:
                best, arg = z.imag, t
    return best, arg


def Seff(Nv, r, qf):
    X = Nv + 1j * r
    A = r * (2.0 - r)
    w = 1.0 - r
    SD = PI ** 2 * (X ** 3 / 2 - 3 * X * (qf + A - 2) - 3 * (qf - A) ** 2 / (2 * X))
    return SD + 4 * PI ** 2 * 1j * (w ** 3 - 1.0)


def contributing_saddle(r, qf):
    sf = np.sqrt(qf - 1.0)
    return (sf + 1j * (1 - 2 * r)) if r < 1 else (sf - 1j)


# ---------------------------------------------------------------- the checks --
def check_background():
    worst = 0.0
    for qf in (4.0, 10.0):
        sf = np.sqrt(qf - 1.0)
        for r in (0.3, 0.5, 0.7, 1.3):
            u = 1 - 2 * r
            c0, c1 = background_general(sf + 1j * u, r, qf)
            worst = max(worst, abs(c0 - 4 * r * (1 - r)), abs(c1 + 2j * u * (sf + 1j * u)))
        for r in (0.3, 1.3):
            c0, c1 = background_general(sf - 1j, r, qf)
            assert abs(c0) < 1e-13, 'c0 should vanish at the HH saddle: %.2e' % abs(c0)
            worst = max(worst, abs(c1 - 2j * (sf - 1j)))
    assert worst < 1e-12, 'general-N background disagrees with the saddles: %.2e' % worst
    print('  [ok] general-lapse background matches the saddle backgrounds, %.1e' % worst)
    print('  [ok] c0 vanishes identically in r at N = +-s_f - i')


def check_locus_cubic():
    import sympy as sp
    N, t, r, qf = sp.symbols('N t r q_f')
    X = N + sp.I * r
    Q = qf - N ** 2 - 2 * sp.I * N
    c0 = sp.I * r * Q / X
    c1 = sp.I * N * (2 - c0 / r)
    lhs = sp.expand(sp.simplify(X * (N ** 2 * t ** 2 + c1 * t + c0)))
    cub = sp.expand(t * (t - 1) * N ** 3 + sp.I * r * (t ** 2 - 1) * N ** 2
                    + (t * (qf - 2 * r) + 2 * r) * N + sp.I * r * qf)
    assert sp.simplify(lhs - cub) == 0, 'X qbar is not that cubic'
    # the asymptotic coefficient B = -i r/2
    M, B, sg = sp.symbols('M B sigma')
    Nn = sg * sp.sqrt(M) + B
    F = sp.expand((1 - qf / M) * Nn ** 3 + sp.I * r * (2 - qf / M) * Nn ** 2
                  - (M - (qf - 2 * r)) * Nn - sp.I * r * M)
    F = sp.expand(F.subs(sg ** 2, 1).subs(sg ** 3, sg).subs(sg ** 4, 1))
    sol = sp.solve(sp.Eq(sp.simplify(F.coeff(M, 1)), 0), B)
    assert sp.simplify(sol[0] - (-sp.I * r / 2)) == 0, 'B is not -i r/2: %r' % sol
    print('  [ok] X qbar(t;N) is the stated cubic, endpoints at the HH saddles and the pole')
    print('  [ok] the escaping root has B = -i r/2, so the locus asymptotes to Im N = -r/2')


def check_locus_bound():
    print('  %-6s %-6s %-14s %-14s %s' % ('q_f', 'r', 'sup Im N', '-r/2', 'set by'))
    for qf in (4.0, 10.0, 40.0):
        for r in (0.3, 1.0, 1.8, 2.0, 3.0):
            b, argt = sup_im_locus(r, qf)
            assert b < 0.0, \
                'the branch locus reaches Im N = %.4f >= 0 at r=%g, q_f=%g' % (b, r, qf)
            src = ('t->1 asymptote' if argt > 0.99 else
                   't->0 (HH)' if argt < 0.01 else 'interior t=%.2f' % argt)
            if r <= 2.0:
                assert abs(b - (-r / 2)) < 1e-6, \
                    'sup Im should be -r/2 for r<=2: got %.8f at r=%g' % (b, r)
            print('  %-6g %-6g %-14.8f %-14.8f %s' % (qf, r, b, -r / 2, src))
    print('  [ok] the locus is strictly in the lower half-plane at every r tested,')
    print('       so the causal contour is clear with margin min(r/2, ~0.95)')


def check_zeros_exist():
    print('  %-5s %-3s %-26s %-11s %s' % ('r', 'l', 'zero N_b', '|y_l(1)|', 'Im N_b'))
    seeds = {2: 3.499369 - 0.313694j, 3: 3.273071 - 0.166228j, 5: 3.229222 - 0.137342j}
    found = 0
    for r in (0.5, 0.7, 1.2):
        for l in (2, 3, 5):
            N, res = newton_zero(seeds[l], r, QF, l)
            assert res < 1e-8, \
                'Newton did not converge to a zero for l=%d, r=%g: %.2e' % (l, r, res)
            assert N.real > 0, 'zero is not in the right half-plane'
            found += 1
            print('  %-5g %-3d %-26s %-11.1e %+.6f'
                  % (r, l, '%+.8f%+.8fj' % (N.real, N.imag), res, N.imag))
    assert found == 9
    print('  [ok] the determinants have genuine zeros near N ~ s_f, close to the contour')


def _crossing_from(seed, l, r0, step=0.02, K=1400):
    """Continue a zero family downward in r and bracket Im N_b = 0."""
    N = seed
    prev = None
    for k in range(200):
        r = r0 - step * k
        if r <= 0.03:
            return None
        N, res = newton_zero(N, r, QF, l, K=K)
        if res > 1e-8:
            return None
        if prev is not None and prev[1].imag < 0.0 <= N.imag:
            a, b = prev[0], r
            for _ in range(22):
                m = 0.5 * (a + b)
                Nm, _ = newton_zero(N, m, QF, l, K=K)
                if Nm.imag < 0.0:
                    a = m
                else:
                    b = m
            return 0.5 * (a + b)
        prev = (r, N)
    return None


def check_contour_crossings():
    """Result 4: the crossings, and the absence of any bound on them.

    NOTHING is asserted about where the crossings lie, deliberately.  An
    # crossings may fall inside (0.5, 1.0) or outside it; check the window for each family.
    tracked one family per harmonic, and the l = 5 second family falsified it
    at 0.5920.  What is asserted is only that each tracked family does cross,
    at the value recorded, and that at least one crossing lands inside the
    stabilised window, since that is the fact the paper has to carry.
    """
    families = [
        ('l=2 A', 2, 0.5, 3.499369 - 0.313694j, 0.1594),
        ('l=2 B', 2, 0.7, 3.161595 - 0.150121j, 0.4600),
        ('l=3 A', 3, 0.5, 3.273071 - 0.166228j, 0.2854),
        ('l=3 B', 3, 0.7, 3.614794 - 0.508903j, 0.1467),
        ('l=5 A', 5, 0.5, 3.229222 - 0.137342j, 0.3153),
        ('l=5 B', 5, 0.7, 3.030430 - 0.059239j, 0.5920),
    ]
    print('  %-8s %-4s %-14s %-14s %s' % ('family', 'l', 'crossing r', 'expected', 'window'))
    got = []
    for lab, l, r0, seed, expect in families:
        cross = _crossing_from(seed, l, r0)
        assert cross is not None, 'no contour crossing found for %s' % lab
        assert abs(cross - expect) < 0.01, \
            '%s crossing moved: %.4f against %.4f' % (lab, cross, expect)
        got.append((lab, cross))
        where = ('STABILISED (0.5,1)' if 0.5 < cross < 1.0
                 else 'inverse-Gaussian (<0.5)')
        print('  %-8s %-4d %-14.4f %-14.4f %s' % (lab, l, cross, expect, where))
    hi = max(c for _, c in got)
    assert hi > 0.5, 'no crossing lands in the stabilised window (0.5, 1)'
    print('  [ok] six families tracked, crossings from %.4f to %.4f'
          % (min(c for _, c in got), hi))
    print('  [ok] at least one lands inside the stabilised window (l=5 B at %.4f),'
          % hi)
    print('       so the complication is NOT confined to the unstable region')
    print('  [--] no bound on the crossings is established: more than one family')
    print('       exists per harmonic and the census is not exhaustive')


def check_borel_locations():
    """Result 5: the new singularities, and whether any sits on R_+."""
    zeros = {(0.3, 2): 3.32792659 - 0.12981069j, (0.3, 3): 3.08925050 - 0.01132580j,
             (0.7, 2): 3.16159487 - 0.15012061j, (0.7, 3): 3.61479427 - 0.50890314j,
             (1.2, 2): 3.26391690 - 0.41412990j, (1.2, 5): 3.16835735 - 0.30141331j}
    print('  %-5s %-3s %-24s %-10s %-10s %s' % ('r', 'l', 't_b', '|t_b|', '|t_0|', 'on R_+?'))
    for (r, l), Nb in sorted(zeros.items()):
        tb = 1j * (Seff(contributing_saddle(r, QF), r, QF) - Seff(Nb, r, QF))
        t0 = 8 * PI ** 2 * abs(1 - r) ** 3
        on_axis = tb.real > 0 and abs(tb.imag) < 1e-3
        assert not on_axis, \
            'a determinant branch point sits on the positive Borel axis at r=%g, l=%d' % (r, l)
        print('  %-5g %-3d %-24s %-10.3f %-10.3f %s'
              % (r, l, '%+.4f%+.4fj' % (tb.real, tb.imag), abs(tb), t0, 'no'))
    # and the one case where the new singularity is the nearest one
    Nb = zeros[(0.7, 2)]
    tb = 1j * (Seff(contributing_saddle(0.7, QF), 0.7, QF) - Seff(Nb, 0.7, QF))
    assert abs(tb) < 8 * PI ** 2 * abs(1 - 0.7) ** 3, \
        'the l=2 branch point at r=0.7 is no longer nearer than the partner'
    print('  [ok] none of the singularities LOCATED lies on the positive Borel')
    print('       axis, which is evidence for summability at one loop and not a')
    print('       proof, the census being incomplete')
    print('  [ok] but at r = 0.7 the l=2 branch point is NEARER than the partner,')
    print('       |t_b| = %.2f against |t_0| = %.2f, so it would set n_*'
          % (abs(tb), 8 * PI ** 2 * 0.3 ** 3))


def main():
    print('=' * 74)
    print('The one-loop determinant inside the lapse integral')
    print('=' * 74)
    print('(1) the background at general lapse')
    check_background()
    print('(2) the branch locus is a cubic, and its asymptote')
    check_locus_cubic()
    print('(3) the locus stays in the lower half-plane')
    check_locus_bound()
    print('(4) the determinants have zeros near the contour')
    check_zeros_exist()
    print('(5) each harmonic crosses the contour at its own r')
    check_contour_crossings()
    print('(6) where the new Borel singularities sit')
    check_borel_locations()
    print()
    print('ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
