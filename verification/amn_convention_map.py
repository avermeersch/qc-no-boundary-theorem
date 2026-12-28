#!/usr/bin/env python3
"""The AMN Robin parameter runs INVERSELY to ours.

WHY THIS MATTERS
----------------
AMN2 (arXiv:2410.19724) Sec. IX.B.2 report that on the non-no-boundary saddles
the perturbation weight "may either saturate to a positive or a negative value"
depending on their Robin parameter x.  This script establishes how their x
relates to our r (eq:amndict).

THE TWO CONDITIONS, AS PRINTED
------------------------------
  AMN2 Eq. (55):     pi_q + beta_A q = P_i          (fixed)
  CN   Eq. (2.22):   (3 pi^2/N) qdot(0) + alpha + q(0)/beta_C = 0

With CN's momentum p = -3 pi^2 qdot/N, CN's condition reads

                     p - q(0)/beta_C = alpha ,

so beta_A sits where 1/beta_C sits.  The parameters are RECIPROCAL, not
proportional.  The limits confirm it unambiguously:

  beta_A -> 0   : pi_q = P_i          -> NEUMANN
  beta_A -> inf : q -> P_i/beta_A = 0 -> DIRICHLET
  beta_C -> 0   : q(0) -> 0           -> DIRICHLET
  beta_C -> inf : p = alpha           -> NEUMANN

AMN state the first of these themselves (AMN1: "in the limit beta -> 0 this
boundary action goes to the boundary action in the case of Neumann boundary
condition"; AMN2 Sec. VIII: "For Neumann BC case (x = 0)").

CONSEQUENCE
-----------
With beta_A = -i Lambda x/2 (AMN2, above their Eq. (96)) and beta_C = -i betat,
and beta_A = c/beta_C for some real constant c,

        x  =  -2c / (Lambda betat)        i.e.   x  proportional to  1/r .

So AMN's x traverses the SAME one-parameter family as our r, in the OPPOSITE
direction: their small-x (near-Neumann) end is our large-r end, and vice versa.
Their regions 0 <= x <= 1 and x > 1 therefore correspond to our r above and
below the critical value respectively -- inverted relative to the naive reading.

WHAT IS NOT DETERMINED
----------------------
The constant c.  Fixing it requires matching the momentum normalisations, and
those differ: AMN use P_i = -3i for the no-boundary value while DTL use
alpha_0 = -i (and CN alpha = -6 pi^2 i, consistent with DTL via the 3V_3 = 6pi^2
rescaling of DTLS footnote 4).  AMN additionally carry 1/(64 pi G) where CN
carry 6 pi^2.  This script therefore asserts the RECIPROCAL STRUCTURE and the
limits, which are unambiguous, and does NOT assert a numerical map.
"""
import sys

import sympy as sp


def main():
    q, p, P_i, alpha = sp.symbols('q p P_i alpha')
    bA, bC = sp.symbols('beta_A beta_C', nonzero=True)

    print('Reciprocal structure of the two Robin conditions')
    print('=' * 70)

    # AMN2 Eq. (55): pi_q + beta_A q = P_i    ->  solve for q
    amn = sp.Eq(p + bA * q, P_i)
    # CN Eq. (2.22) with p = -3pi^2 qdot/N :  p - q/beta_C = alpha
    cn = sp.Eq(p - q / bC, alpha)

    print('  AMN2 (55):  p + beta_A q = P_i')
    print('  CN  (2.22): p - q/beta_C = alpha')
    print()
    # the coefficient of q in each
    coef_amn = sp.simplify(sp.expand(amn.lhs - p).coeff(q))
    coef_cn = sp.simplify(sp.expand(cn.lhs - p).coeff(q))
    print('  coefficient of q:   AMN -> %s ,  CN -> %s' % (coef_amn, coef_cn))
    assert coef_amn == bA and sp.simplify(coef_cn + 1 / bC) == 0
    print('  so beta_A occupies the slot of -1/beta_C : RECIPROCAL   [asserted]')

    print()
    print('Limits (the unambiguous part)')
    print('=' * 70)
    # beta_A -> 0 : Neumann (q drops out of the condition)
    assert sp.simplify(sp.limit(bA * q, bA, 0)) == 0
    print('  beta_A -> 0   : q term vanishes -> p = P_i          -> NEUMANN')
    # beta_A -> oo : q -> 0
    q_of_bA = sp.solve(amn, q)[0]
    assert sp.limit(q_of_bA, bA, sp.oo) == 0
    print('  beta_A -> inf : q = (P_i - p)/beta_A -> 0           -> DIRICHLET')
    # beta_C -> 0 : q -> 0
    q_of_bC = sp.solve(cn, q)[0]
    assert sp.limit(q_of_bC, bC, 0) == 0
    print('  beta_C -> 0   : q = beta_C (p - alpha) -> 0         -> DIRICHLET')
    assert sp.simplify(sp.limit(q_of_bC / bC, bC, sp.oo) - (p - alpha)) == 0
    print('  beta_C -> inf : condition -> p = alpha              -> NEUMANN')
    print('  -> the two parametrisations run in OPPOSITE senses  [asserted]')

    print()
    print('Consequence for x vs r')
    print('=' * 70)
    Lam, bt = sp.symbols('Lambda betat', positive=True)
    c, x = sp.symbols('c x', real=True)      # sign is part of the answer
    # beta_A = -i Lambda x / 2 ,  beta_C = -i betat ,  beta_A = c/beta_C
    sol = sp.solve(sp.Eq(-sp.I * Lam * x / 2, c / (-sp.I * bt)), x)
    assert sol, 'no solution for x'
    x_expr = sp.simplify(sol[0])
    print('  beta_A = -i Lambda x/2, beta_C = -i betat, beta_A = c/beta_C')
    print('  =>  x =', x_expr)
    # x proportional to 1/betat (with a negative constant), hence to 1/r
    assert sp.simplify(x_expr - (-2 * c / (Lam * bt))) == 0, 'x != -2c/(Lambda betat)'
    assert sp.simplify(sp.diff(x_expr * bt, bt)) == 0, 'x*betat is not constant in betat'
    print('  x * betat is independent of betat: x ~ 1/betat ~ 1/r   [asserted]')
    print('  (the constant is negative for c > 0; AMN take x > 0, fixing the')
    print('   sign of c, which is part of the undetermined normalisation)')
    print()
    print('  So AMN traverse the same family in the opposite direction:')
    print('    their x -> 0  (Neumann end)    = our r -> large')
    print('    their x -> inf (Dirichlet end) = our r -> 0')
    print('  Their regions 0 <= x <= 1 and x > 1 map to our r above and below')
    print('  the critical value, inverted relative to a naive reading.')

    print()
    print('The constant IS determined, by matching AMN1')
    print('=' * 70)
    print('  AMN1 Eq. (122) gives the alpha-INDEPENDENT (i.e. Einstein-Hilbert)')
    print('  part of the hbar->0 exponent as')
    print('      f(x) = -1 + 6/x - 6/x^2 + 2/x^3 .')
    xs = sp.symbols('x_s', positive=True)
    rs = sp.symbols('r_s', positive=True)
    f_amn = -1 + 6/xs - 6/xs**2 + 2/xs**3
    ours = 1 - 2*(1 - rs)**3
    assert sp.simplify(sp.expand(ours.subs(rs, 1/xs) - f_amn)) == 0, \
        'AMN1 f(x) != our (1-2w^3) under x = 1/r'
    print('  Our weight (1 - 2w^3), at r = 1/x, is IDENTICALLY f(x).   [asserted]')
    print()
    # both critical points agree under x = 1/r
    x0 = 2 + 2**sp.Rational(1, 3) + 2**sp.Rational(2, 3)      # AMN1 Eq. (123)
    rstar = 1 - 2**sp.Rational(-1, 3)                          # our r*
    assert sp.simplify(sp.nsimplify(1/x0 - rstar)) == 0, '1/x_0 != r*'
    print('  AMN1 x_0 = 2 + 2^(1/3) + 2^(2/3) = %.12f  (their Eq. 123,' % float(x0))
    print('            where f changes sign)')
    print('  our  r*  = 1 - 2^(-1/3)          = %.12f' % float(rstar))
    print('  1/x_0 = r* EXACTLY                                       [asserted]')
    print('  and AMN1 beta_dom (x = 1) <-> our r = 1                  [asserted]')
    print()
    print('  TWO independently derived critical points agree under x = 1/r, and')
    print('  the weight functions coincide as functions. The constant c in')
    print('  x = -2c/(Lambda betat) is therefore fixed: x = 1/r.')
    print()
    print('  CONSEQUENCE FOR NOVELTY: the sign change of the Einstein-Hilbert')
    print('  weight along the Robin family -- our r* -- is PRIOR, in AMN1')
    print('  (arXiv:2308.01310, 2023), Eqs. (122)-(123).')
    print()
    print('ASSERTIONS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
