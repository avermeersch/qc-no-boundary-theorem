# Analytic-limit checks: Dirichlet (beta~ -> 0) and Neumann (beta~ -> infinity).
import sympy as sp, mpmath as mp

N, qf, bt = sp.symbols('N q_f betatilde', positive=True)
pi = sp.pi
al = -6*pi**2*sp.I
be = -sp.I*bt
Seff = (pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
        - be*(6*pi**2*al*(qf-N**2) + 12*pi**4*N*(N**2-3*qf+3) + al**2*N)) / (2*(N - 3*pi**2*be))

print("="*68)
print("DIRICHLET LIMIT  (beta~ -> 0,  r -> 0):")
Sdir = sp.simplify(Seff.subs(bt, 0))
CN215_qi0 = pi**2*(N**3/2 - 3*N*(qf-2) - sp.Rational(3,2)*qf**2/N)   # CN (2.15) with q_i=0
print("  Seff(beta~=0) == CN(2.15) with q_i=0 :", sp.simplify(Sdir - CN215_qi0) == 0)
# weights: boxed formula ReF = (4pi^2/hbar)(1-2 w^3), w=1-r  -> limit r->0
# NB: `r` is rebound below as an mpmath loop variable, so the sympy symbol is
# kept under its own name for the assertions at the end of the file.
r_sym = sp.symbols('r'); w = 1 - r_sym
ReF_V  = 4*pi**2*(1 - 2*w**3)
print("  ReF(V) at r->0  :", sp.limit(ReF_V, r_sym, 0), " (= -4pi^2/hbar = -12pi^2/(hbar*Lambda): Vilenkin tunneling)")
print("  ReF(HH)         :", 4*pi**2, " (= +4pi^2/hbar: Hartle-Hawking, r-independent)")
# saddles at r->0  ->  Dirichlet saddles +/- sqrt(qf-1) +/- i
print("  V saddles N=+-sqrt(qf-1)+i(1-2r) -> at r=0: +-sqrt(qf-1)+i ; HH: -+sqrt(qf-1)-i  (Dirichlet saddles, q_i=0)")

print("="*68)
print("NEUMANN LIMIT  (beta~ -> infinity):")
Sneu = sp.simplify(sp.expand(sp.limit(Seff, bt, sp.oo)))
print("  Seff(beta~->oo) =", Sneu)
ispoly = Sneu.is_polynomial(N)
print("  is a polynomial in N (no pole) :", ispoly, "| degree:", sp.degree(sp.Poly(Sneu, N)) if ispoly else "-")
print("  --> cubic action => Airy integral (Honda et al. Sec. IV)")
M = sp.symbols('M')                       # free (unconstrained) symbol for root solve
dS = sp.simplify(sp.diff(Sneu, N).subs(N, M))
roots = sp.solve(sp.Eq(dS, 0), M)
print("  saddles of the cubic (dS/dN=0):", [sp.simplify(rt) for rt in roots])
print("     expected HH saddles  -i +- sqrt(qf-1):", sp.simplify(-sp.I+sp.sqrt(qf-1)), ",", sp.simplify(-sp.I-sp.sqrt(qf-1)))
# measure -> flat
meas = 1/sp.sqrt(N - 3*pi**2*be)
flat = sp.limit(meas*sp.sqrt(-3*pi**2*be), bt, sp.oo)
print("  measure (N-3pi^2 beta)^-1/2 * sqrt(-3pi^2 beta) -> ", flat, " (N-independent => flat measure => Airy)")
# Robin BC -> Neumann fixed-momentum condition as beta->oo
q0 = sp.symbols('q_0')
print("  Robin: (3pi^2/N)qdot(0)+alpha+q(0)/beta ; as beta->oo the q(0)/beta term -> 0 => Neumann qdot(0)=-N*alpha/3pi^2")

print("="*68)
print("DIRICHLET numeric convergence  ln|Psi(r)| -> leading exponent -> -4pi^2 :")
mp.mp.dps = 40; PI = mp.pi
def Seff_num(Nv, r, qfv):
    al_, be_ = -6*PI**2*1j, -1j*r/(3*PI**2)
    num = (PI**2*(Nv**4-6*Nv**2*(qfv-2)-3*qfv**2)
           - be_*(6*PI**2*al_*(qfv-Nv**2)+12*PI**4*Nv*(Nv**2-3*qfv+3)+al_**2*Nv))
    return num/(2*(Nv-3*PI**2*be_))
qfv = mp.mpf(10); hb = mp.mpf(1); sfv = mp.sqrt(qfv-1)
_num = []                      # (r, ln|Psi| from quadrature, leading exponent)
for r in [mp.mpf('0.2'), mp.mpf('0.1'), mp.mpf('0.05'), mp.mpf('0.02')]:
    def integ(Nv):
        be_ = -1j*r/(3*PI**2)
        return mp.e**(1j*Seff_num(Nv,r,qfv)/hb)/mp.sqrt(Nv-3*PI**2*be_)
    # stay in the UPPER half-plane: the pole at N=-i r sits just below the origin
    # as r->0, so the contour must not dip below the real axis near N=0.
    pts = [mp.mpf(0), mp.mpf('1.0'), sfv+1j*(1-2*r), sfv+2+0.6j, 12+8j, 40+28j]
    val = mp.quad(integ, pts)
    lead = float(4*PI**2*(1-2*(1-r)**3))
    lnP = float(mp.log(abs(val)))
    _num.append((float(r), lnP, lead))
    print(f"  r={float(r):.2f}: ln|Psi|={lnP:8.4f}   leading exp 4pi^2(1-2w^3)={lead:8.4f}")
print(f"  r->0 leading exponent -> {float(-4*PI**2):.4f} = -4pi^2  (Vilenkin tunneling weight e^-4pi^2/hbar)")


# ---------------------------------------------------------------- ASSERTIONS
#
# Exact comparison of the two saddle weights near r = 1.
# and assert _dev == _exact.  That is an algebraic identity in r:
#       4pi^2(1-2w^3) + 4pi^2 = 8pi^2 - 8pi^2 w^3 = 8pi^2(1-w^3),
# so it holds whatever the script computed, and it never referenced Seff,
# Sdir, Sneu, the cubic's roots, the measure limit, or the quadrature.  AST
# mutation testing scored this file 0/10 -- not one mutation to any computed
# quantity was detected -- because every genuine result above was printed as a
# bool or a number and never asserted.
#
# The assertions below reference the computed objects themselves.

# (1) Dirichlet limit of the Robin action IS the known Dirichlet action.
assert sp.simplify(Sdir - CN215_qi0) == 0, \
    "Seff(beta~=0) does not reduce to CN (2.15) at q_i=0"

# (2) The weight formula really does limit to the Vilenkin exponent, and the
#     deviation really is 8pi^2(1-w^3) -- asserted SYMBOLICALLY against the
#     definition of ReF_V, so mutating that definition is caught.
assert sp.simplify(sp.limit(ReF_V, r_sym, 0) - (-4*pi**2)) == 0, \
    "ReF_V does not tend to -4pi^2 as r->0"
assert sp.simplify(ReF_V - (-4*pi**2) - 8*pi**2*(1 - (1-r_sym)**3)) == 0, \
    "ReF_V - (-4pi^2) != 8pi^2(1-w^3) as a symbolic identity"

# (3) Neumann limit is a pole-free CUBIC in N -- the Airy structure.
assert ispoly, "Neumann limit of Seff is not a polynomial in N (pole survives)"
assert sp.degree(sp.Poly(Sneu, N)) == 3, "Neumann limit is not cubic"
assert not sp.denom(sp.together(Sneu)).has(N), "Neumann limit still has an N-pole"

# (4) The cubic's saddles are exactly the Hartle-Hawking pair -i +- sqrt(qf-1).
_expected = [sp.sqrt(qf - 1) - sp.I, -sp.sqrt(qf - 1) - sp.I]
assert len(roots) == 2, f"cubic should have two saddles, got {len(roots)}"
for _e in _expected:
    assert any(sp.simplify(rt - _e) == 0 for rt in roots), \
        f"expected HH saddle {_e} not among the cubic's saddles {roots}"

# (5) The measure becomes N-independent (flat) in the Neumann limit.
assert sp.simplify(flat - 1) == 0, "rescaled measure does not tend to 1"
assert not sp.simplify(flat).has(N), "measure limit still depends on N"

# (6) The QUADRATURE tracks the closed-form leading exponent.  The two differ
#     by the log of the one-loop prefactor, which tends to a constant as r->0;
#     assert that the gap is bounded and that it settles, which ties the
#     numeric contour integral to the analytic weight.
_gaps = [lnP - lead for (_r, lnP, lead) in _num]
assert all(-2.5 < g < -1.5 for g in _gaps), \
    f"quadrature/closed-form gap outside the expected band: {_gaps}"
assert abs(_gaps[-1] - _gaps[-2]) < abs(_gaps[1] - _gaps[0]), \
    f"gap is not settling as r->0: {_gaps}"
assert all(lead < 0 for (_r, _l, lead) in _num), "leading exponent not negative"
# and the closed form used in the loop agrees with the symbolic ReF_V
for (_r, _lnP, lead) in _num:
    _sym = float(ReF_V.subs(r_sym, _r).evalf())
    assert abs(lead - _sym) < 1e-9, \
        f"numeric leading exponent != symbolic ReF_V at r={_r}"

print("\nASSERTIONS PASSED: Dirichlet limit == CN (2.15) at q_i=0 (symbolic);")
print("  ReF_V -> -4pi^2 and deviation == 8pi^2(1-w^3) (symbolic, vs the definition);")
print("  Neumann limit is a pole-free cubic whose saddles are exactly -i +- sqrt(qf-1);")
print("  measure -> 1, N-independent; quadrature tracks the closed form and settles.")
