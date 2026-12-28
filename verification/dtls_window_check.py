#!/usr/bin/env python3
"""Compare DTLS Eq. (69) with the endpoint dominance bound r_e (sec:further).

THE TWO BOUNDS ARE DIFFERENT PHENOMENA.

DTLS (arXiv:1911.06701) Sec. V, Eq. (69) give, for beta_1 = 0,

    2/H^2 < |beta_0| < 2 (3 H^2 q_f - 4) / (H^2 (H^2 q_f - 2))  ,

described there as the range in which the HH saddles are the only relevant
ones AND the thimbles are free of singular geometries.  The LOWER edge is the
Stokes value (V saddles pulled below HH).  The UPPER edge is DTLS Eq. (68), derived
by requiring tan(theta) > tan(phi), i.e. that the steepest-descent direction
at the saddle not cross the "curve of zeroes" -- the locus of geometries with
q(t) = 0 for some real t in (0,1).  It is a SINGULARITY-AVOIDANCE bound.

Our endpoint edge r_e (eq:arcedge) is a different object: the endpoint ("arc") sector of
the half-line contour overtaking the saddle, which CN (arXiv:2407.17724) Sec. 3
locate at q_f < q_c(beta~).  It is a DOMINANCE bound, and it says nothing about
singular geometries on the thimble.

So the two are compatible rather than conflicting -- they constrain different
things -- but BOTH apply to our setup, and the binding one is whichever is
smaller.  This script does the conversion and determines which binds.

Run from the repository root:  python3 verification/dtls_window_check.py
"""
import sys

import sympy as sp


def main():
    H, qf, bt, r = sp.symbols('H q_f betatilde r', positive=True)

    print('Conversion of DTLS Eq. (69) into our r')
    print('=' * 72)
    # DTLS beta_0 = 6 pi^2 beta_CN (their footnote 4: alphas and betas rescaled
    # by 3 V_3 = 6 pi^2), and beta_CN = -i beta~, r = 3 pi^2 beta~.
    beta_CN = -sp.I * bt
    beta0 = 6 * sp.pi**2 * beta_CN
    abs_beta0 = sp.simplify(sp.Abs(beta0).rewrite(sp.Abs).subs(sp.Abs(bt), bt))
    print('  beta_0      =', sp.simplify(beta0))
    print('  |beta_0|    =', sp.simplify(6 * sp.pi**2 * bt), '  (beta~ > 0)')
    # r = 3 pi^2 beta~  =>  6 pi^2 beta~ = 2r
    expr_in_r = sp.simplify((6 * sp.pi**2 * bt).subs(bt, r / (3 * sp.pi**2)))
    assert sp.simplify(expr_in_r - 2 * r) == 0, '|beta_0| != 2r'
    print('  |beta_0|    = 2r                                   [asserted]')

    # ---- lower edge: the Stokes value ----
    lower_r = sp.solve(sp.Eq(2 * r, 2 / H**2), r)[0]
    print()
    print('  DTLS lower edge  |beta_0| > 2/H^2   ->  r >', sp.simplify(lower_r))
    assert sp.simplify(lower_r.subs(H, 1) - 1) == 0, 'lower edge is not r = 1'
    print('  at H^2 = 1 (tilde units):  r > 1  =  beta~_c             [asserted]')

    # ---- upper edge: singularity avoidance ----
    upper_beta0 = 2 * (3 * H**2 * qf - 4) / (H**2 * (H**2 * qf - 2))
    upper_r = sp.simplify(sp.solve(sp.Eq(2 * r, upper_beta0), r)[0])
    upper_r1 = sp.simplify(upper_r.subs(H, 1))
    print()
    print('  DTLS upper edge  |beta_0| < 2(3H^2 q_f - 4)/(H^2(H^2 q_f - 2))')
    print('                   ->  r <', upper_r)
    print('  at H^2 = 1:      r <', upper_r1)
    assert sp.simplify(upper_r1 - (3 * qf - 4) / (qf - 2)) == 0, \
        'upper edge != (3q_f-4)/(q_f-2)'
    at10 = sp.Rational(3 * 10 - 4, 10 - 2)
    assert sp.simplify(upper_r1.subs(qf, 10) - at10) == 0
    print('  at q_f = 10:     r <', at10, '=', float(at10), '          [asserted]')

    # ---- our endpoint bound ----
    # For r > 1 the contributing Hartle-Hawking saddle weight is flat at 4 pi^2,
    # so the crossover solves hbar Re F(0) = 4 pi^2:
    #
    #     r_e = 3 q_f^2 / 4(3 q_f - 2),
    #
    # which is 75/28 = 2.679 at q_f = 10, smaller than the DTLS bound 13/4 = 3.25.
    # The two bounds cross at the root above q_f = 2 of
    # 3 q_f^3 - 42 q_f^2 + 72 q_f - 32 = 0, namely 12.0875.
    print()
    print('Our upper edge: endpoint dominance, exact rather than estimated')
    print('=' * 72)
    r_e = 3 * qf ** 2 / (4 * (3 * qf - 2))
    assert sp.simplify(r_e.subs(qf, 10) - sp.Rational(75, 28)) == 0, \
        'r_e at q_f = 10 is not 75/28'
    print('  r_e = 3 q_f^2 / 4(3 q_f - 2)  ->  at q_f = 10:  r_e =',
          sp.Rational(75, 28), '=', float(sp.Rational(75, 28)))

    print()
    print('Which bound binds first?')
    print('=' * 72)
    print('   %-8s %-22s %-18s %s' % ('q_f', 'DTLS singularity', 'endpoint r_e', 'binding'))
    for q in (4, 6, 10, 12, 13, 20, 40, 100):
        d = float(upper_r1.subs(qf, q))
        e = float(r_e.subs(qf, q))
        print('   %-8d %-22.4f %-18.4f %s'
              % (q, d, e, 'DTLS' if d < e else 'endpoint'))
    # the endpoint binds below the crossover, DTLS above it
    cross = 3 * qf ** 3 - 42 * qf ** 2 + 72 * qf - 32
    roots = [complex(x) for x in sp.Poly(cross, qf).nroots()]
    above = sorted(x.real for x in roots if abs(x.imag) < 1e-9 and x.real > 2)
    assert len(above) == 1 and abs(above[0] - 12.0874803) < 1e-5, \
        'the crossover moved: %r' % above
    for q in (4, 10, 12):
        assert float(r_e.subs(qf, q)) < float(upper_r1.subs(qf, q)), \
            'expected the endpoint bound to bind at q_f=%d' % q
    for q in (13, 20, 40, 100):
        assert float(upper_r1.subs(qf, q)) < float(r_e.subs(qf, q)), \
            'expected the DTLS bound to bind at q_f=%d' % q
    print()
    print('  -> at q_f = 10 the ENDPOINT bound (75/28 = 2.679) is more')
    print('     restrictive than the DTLS bound (13/4 = 3.25).')
    print('  -> they exchange roles at q_f = %.4f, the root of' % above[0])
    print('     3 q_f^3 - 42 q_f^2 + 72 q_f - 32 above q_f = 2.')
    print('  -> the two are not in conflict: they constrain different things')
    print('     (thimble hitting a singular geometry vs endpoint sector')
    print('     overtaking the saddle), and both apply.')
    print()
    print('  CAVEAT: DTLS derive Eq. (69) for beta_1 = 0 (their final-boundary')
    print('  Robin parameter). Our setup has a Dirichlet final condition, which')
    print('  is the beta_1 -> 0 limit, so the comparison is apt; but DTLS also')
    print('  use an initial NEUMANN-type condition alpha_0 = -i in their Sec. V,')
    print('  matching our alpha = -6 pi^2 i after their 3V_3 rescaling.')
    print()
    print('ASSERTIONS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
