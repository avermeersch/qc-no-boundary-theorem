# The fixed-beta-tilde ensemble: what the Robin family says about Lambda.
#
# MOTIVATION.  The phrase "tunneling-like measure" means a weight e^{-12pi^2/Lambda},
# whose physical content is a PREFERENCE OVER Lambda.  But in physical units
#     r = pi^2 Lambda betat ,
# so varying Lambda at fixed physical boundary data betat MOVES YOU ALONG THE
# FAMILY.  The sign classification at fixed r is a statement about saddle
# weights and is fine; any claim about which Lambda is favoured must name what
# is held fixed.  This script works out the fixed-betat ensemble explicitly.
#
# RESULT (exact).  With Lambda = r/(pi^2 betat),
#     ln|Psi| = 12 pi^4 betat * g(r),
#     g(r) = [1 - 2(1-r)^3]/r    (r<1, V branch)
#     g(r) = 1/r                 (r>1, HH branch)
# g has a unique stationary point on (0,1): the numerator of g' factors as
#     4r^3 - 6r^2 + 1 = (2r - 1)(2r^2 - 2r - 1),
# so r = 1/2 EXACTLY, with g(1/2) = 3/2 exactly and g'' = -12 < 0.  The r>1
# branch decreases monotonically from g(1) = 1, so r = 1/2 is the global
# maximum.
#
# That is the same point as the one-loop stability threshold betat_c/2, where
# the dominant history is a real Lorentzian bounce and every c_l vanishes.  The
# two extremal conditions coincide exactly.
#
# CAVEAT, and it matters: this is |Psi|, not a normalised probability, and no
# measure on Lambda has been supplied.  The defensible claim is that the
# semiclassical WEIGHT is stationary there, not that Lambda "is likely" to take
# that value.
#
# Also checked here: the measure-sign threshold r* = 1 - 2^{-1/3} is an
# ANALYTIC zero crossing (the exponent is a cubic polynomial in r), not a phase
# transition -- only r = 1 is non-analytic.
import numpy as np
import sympy as sp

PI = np.pi


# ---------------------------------------------------------------- exponent --
def hbar_ReF(r):
    """V-branch exponent in units where it equals 4pi^2(1-2w^3), w = 1-r."""
    return 4.0 * PI**2 * (1.0 - 2.0 * (1.0 - r) ** 3)


def g(r):
    """ln|Psi| / (12 pi^4 betat) at fixed physical betat."""
    if r < 1.0:
        return (1.0 - 2.0 * (1.0 - r) ** 3) / r
    return 1.0 / r


def main():
    print("=" * 74)
    print("(1) The measure-sign threshold is an ANALYTIC crossing, not a transition")
    print("=" * 74)
    r = sp.symbols('r', positive=True)
    f = 4 * sp.pi**2 * (1 - 2 * (1 - r) ** 3)
    print("  f(r)   =", sp.expand(f))
    for k in (1, 2, 3):
        print("  f%s  = %s" % ("'" * k + " " * (3 - k), sp.simplify(sp.diff(f, r, k))))
    rstar = 1 - 2 ** sp.Rational(-1, 3)
    # pin the exact third-derivative coefficient 48 pi^2
    assert sp.simplify(sp.diff(f, r, 3) - 48 * sp.pi**2) == 0, \
        'f third derivative != 48 pi^2 (coefficient drifted)'
    assert sp.simplify(f.subs(r, 0) + 4 * sp.pi**2) == 0, \
        'f(0) != -4 pi^2 (Vilenkin weight)'
    assert sp.simplify(f.subs(r, 1) - 4 * sp.pi**2) == 0, \
        'f(1) != +4 pi^2 (Hartle-Hawking weight)'
    # r* itself is a quoted number (the measure-sign threshold), and it was
    # only ever printed: mutating the expression survived.  Pin it, both as
    # the root of f and as the decimal the paper quotes.
    assert sp.simplify(f.subs(r, rstar)) == 0, \
        'r* = 1 - 2^(-1/3) is not a root of f'
    assert abs(float(rstar) - 0.2062994740159) < 1e-12, \
        'r* moved: %s' % float(rstar)
    _other = sp.solve(sp.Eq(f, 0), r)
    assert [x for x in _other if x.is_real] == [rstar], \
        'f has a real root other than r*: %s' % _other
    print("  r* = 1 - 2^(-1/3) =", float(rstar))
    print("  f(r*)   = %.3e   (zero)" % float(f.subs(r, rstar)))
    print("  f'(r*)  = %+.5f" % float(sp.diff(f, r).subs(r, rstar)))
    print("  f''(r*) = %+.5f" % float(sp.diff(f, r, 2).subs(r, rstar)))
    print("  f'''    = %+.5f  (constant = 48pi^2)" % float(48 * PI**2))
    print("  -> polynomial; every derivative finite; analytic zero crossing.")
    print()
    print("  By contrast the third derivative of ln|Psi| JUMPS by 48pi^2 at r=1,")
    print("  where this cubic meets the constant 4pi^2 branch (final_battery.py).")
    print("  The same 48pi^2 therefore appears in two distinct roles.")

    print()
    print("=" * 74)
    print("(2) Sign of the exponent across the family")
    print("=" * 74)
    # Pin the numeric weight function itself. Section (1) pinned the SYMBOLIC
    # f; hbar_ReF is a separate numeric implementation and its 4pi^2 prefactor
    # was unconstrained (4.0 -> -4.0 survived mutation).
    assert abs(hbar_ReF(0.0) - (-4*PI**2)) < 1e-9, "hbar_ReF(0) != -4pi^2"
    assert abs(hbar_ReF(1.0) - (+4*PI**2)) < 1e-9, "hbar_ReF(1) != +4pi^2"
    assert abs(hbar_ReF(0.5) - (+3*PI**2)) < 1e-9, "hbar_ReF(1/2) != +3pi^2"
    assert abs(hbar_ReF(1 - 2**(-1/3))) < 1e-9, "hbar_ReF(r*) != 0"
    print("   %-8s %-16s %-12s %s" % ("r", "hbar ReF/pi^2", "sign", "phenomenology"))
    for rv in [0.0, 0.1, 0.206299, 0.3, 0.5, 0.7, 0.9, 1.0]:
        v = hbar_ReF(rv) / PI**2
        sign = "negative" if v < -1e-9 else ("ZERO" if abs(v) < 1e-9 else "positive")
        phen = "tunneling wt." if v < -1e-9 else ("threshold" if abs(v) < 1e-9
                                                  else "no-boundary wt.")
        print("   %-8.4f %+-16.5f %-12s %s" % (rv, v, sign, phen))
    print("   -> Vilenkin's e^{-12pi^2/Lambda} survives only for r < 0.2063,")
    print("      which lies inside the UNSTABLE region r < 1/2.")

    print()
    print("=" * 74)
    print("(3) The fixed-betat ensemble: exact extremum at r = 1/2")
    print("=" * 74)
    gsym = (1 - 2 * (1 - r) ** 3) / r
    dg = sp.together(sp.diff(gsym, r))
    num = sp.expand(sp.numer(dg))
    print("  g(r)      =", sp.simplify(gsym))
    print("  numer(g') =", num)
    print("  factored  =", sp.factor(num))
    roots = sp.solve(sp.Eq(num, 0), r)
    print("  roots     =", roots)
    inwindow = [s for s in roots if s.is_real and 0 < float(s) < 1]
    print("  root in (0,1):", inwindow)
    assert inwindow == [sp.Rational(1, 2)], "expected the unique root r=1/2"
    print("  g(1/2)    =", sp.nsimplify(gsym.subs(r, sp.Rational(1, 2))),
          "= %.6f" % float(gsym.subs(r, sp.Rational(1, 2))))
    print("  g''(1/2)  = %+.4f  (< 0, so a maximum)"
          % float(sp.diff(gsym, r, 2).subs(r, sp.Rational(1, 2))))

    grid = np.linspace(1e-4, 6.0, 200001)
    vals = np.array([g(x) for x in grid])
    imax = int(np.argmax(vals))
    print("  numerical global max over r in (0,6]: r = %.6f, g = %.6f"
          % (grid[imax], vals[imax]))
    assert abs(grid[imax] - 0.5) < 1e-3
    assert abs(vals[imax] - 1.5) < 1e-6
    print("  -> matches the exact result to the grid resolution.")

    print()
    print("  Behaviour at the ends:")
    for rv in [0.01, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0]:
        print("    r=%-6.2f  (Lambda = %.2f / pi^2 betat)   g = %+.5f"
              % (rv, rv, g(rv)))
    print("  g -> -infinity as r -> 0+:  at fixed betat, SMALL Lambda is")
    print("  SUPPRESSED.  The familiar 'no-boundary favours small Lambda' holds")
    print("  the proposal fixed; in this family at fixed boundary data one")
    print("  cannot, and the conclusion reverses.")

    print()
    print("=" * 74)
    print("(4) WHY they coincide: the bulk/boundary split (the lemma)")
    print("=" * 74)
    N, qf_s, al, be = sp.symbols('N q_f alpha beta')
    c0, c1 = sp.symbols('c_0 c_1')
    sol = sp.solve([sp.Eq(-3*sp.pi**2*c1/N, al + c0/be),
                    sp.Eq(N**2 + c1 + c0, qf_s)], [c0, c1], dict=True)[0]
    print("  qbar(0) for general alpha:", sp.factor(sp.simplify(sol[c0])))
    sf = sp.symbols('s_f', positive=True)
    for Nhh in [sf - sp.I, -sf - sp.I]:
        v = sp.simplify(sol[c0].subs([(al, -6*sp.pi**2*sp.I), (N, Nhh),
                                      (qf_s, sf**2 + 1)]))
        assert v == 0
    print("  alpha = -6 pi^2 i  =>  qbar(0) = 0 on BOTH HH saddles, for every beta.")
    print("  So alpha is fixed by no-boundary compatibility, not an ensemble choice.")
    print("  (q_f drops out too: the weights are q_f-independent.)")
    print()

    q0s = 4*r*(1 - r)
    S_B = sp.simplify(-6*sp.pi**2*sp.I*q0s + q0s**2/(2*(-sp.I*r/(3*sp.pi**2))))
    assert sp.simplify(sp.re(sp.expand(S_B))) == 0
    print("  S_B at the V-saddle =", sp.expand(S_B), " (purely imaginary)")
    bdy = sp.simplify(-sp.im(sp.expand(S_B))/(4*sp.pi**2))
    tot = sp.expand(1 - 2*(1 - r)**3)
    bulk = sp.simplify(sp.expand(tot - bdy))
    assert sp.simplify(bulk - (2*r - 1)**3) == 0
    print("  boundary part / 4pi^2 =", sp.simplify(bdy))
    print("  bulk part     / 4pi^2 =", sp.factor(bulk), "= -(Im Nbar_1)^3   [exact cube]")
    print()

    gb = (2*r - 1)**3/r
    gy = 6*r*(1 - r)
    half = sp.Rational(1, 2)
    assert sp.simplify(gb + gy - gsym) == 0, "split does not reconstruct g"

    # --- assert the CLOSED FORMS, not merely their values at r=1/2 ---
    dgb, dgy = sp.diff(gb, r), sp.diff(gy, r)
    assert sp.simplify(dgb - (1 - 2*r)**2 * (4*r + 1)/r**2) == 0, \
        "g_bulk' != (1-2r)^2 (4r+1)/r^2"
    assert sp.simplify(dgy - 6*(1 - 2*r)) == 0, \
        "g_bdy' != +6(1-2r)   [note: sympy prints this as -6*(2r-1)]"
    assert sp.simplify(dgb + dgy - (1 - 2*r)*(1 + 2*r - 2*r**2)/r**2) == 0, \
        "sector derivatives do not sum to g'"
    print("  g_bulk  = (2r-1)^3 / r     g_bulk' = (1-2r)^2 (4r+1)/r^2   [asserted]")
    print("  g_bdy   = 6r(1-r)          g_bdy'  = +6(1-2r)              [asserted]")
    print("  sum = (1-2r)(1+2r-2r^2)/r^2 = g'                           [asserted]")
    print("  (sympy renders g_bdy' as -6*(2r-1); that is +6(1-2r). Transcribing")
    print("   it as -6(1-2r) is a sign error -- hence the explicit assertion.)")
    print()

    # --- bulk: zero of order three => inflection, not extremum ---
    assert sp.simplify(gb.subs(r, half)) == 0
    assert sp.simplify(sp.diff(gb, r).subs(r, half)) == 0
    assert sp.simplify(sp.diff(gb, r, 2).subs(r, half)) == 0
    assert sp.simplify(sp.diff(gb, r, 3).subs(r, half)) != 0
    print("  bulk at r=1/2: value, 1st and 2nd derivatives all vanish; 3rd = %s"
          % sp.simplify(sp.diff(gb, r, 3).subs(r, half)))
    print("  -> zero of order THREE, odd, so r=1/2 is an INFLECTION of the bulk")
    print("     term, not an extremum of it.")
    assert sp.simplify(sp.diff(gy, r, 2).subs(r, half)) == -12
    assert sp.simplify(sp.diff(gsym, r, 2).subs(r, half)) == -12
    print("  g_bdy''(1/2) = -12 = g''(1/2): the boundary supplies the WHOLE")
    print("  curvature, hence the whole maximum.")
    print()
    print("  LEMMA (verified): at betat_c/2 the saddle is real, so the bulk")
    print("  action is real and the bulk contributes nothing to ln|Psi|.")
    print("  Quantitatively that contribution is -(Im Nbar_1)^3/r, a zero of")
    print("  order three, supplying neither value nor slope nor curvature;")
    print("  the boundary term alone supplies the weight 3pi^2 and the maximum.")
    print()
    print("  one-loop stability threshold (c_l = 0, real bounce) : r = 1/2")
    print("  stationary point of the fixed-betat weight           : r = 1/2")
    print("  Common cause: the dominant saddle becoming real.")
    print()
    print("  CAVEAT: |Psi| is not a normalised probability and no measure on")
    print("  Lambda is supplied here. The defensible statement is about where")
    print("  the semiclassical weight is stationary, not about which Lambda is")
    print("  'likely'. Any probabilistic reading requires an ensemble.")
    print()
    print("ALL CHECKS PASSED")


if __name__ == '__main__':
    main()
