#!/usr/bin/env python3
r"""
Traces the factor 2*pi^2 between our c_l^HH and the leading on-shell tensor
action printed by Di Tucci-Lehners (DTL), arXiv:1903.06757.

THE DISCREPANCY:

  ours, q_f -> oo :            c_l = -pi^2 * l(l+1)(l+2)
  DTL printed leading term:    Re[i S2]/phi_1^2 = -l(l+1)(l+2)/(2 H^2)
  ratio at H = 1:              2 pi^2

Both papers display the same quadratic action:

  DTL:  S2 = pi^2 \int dt N [ qbar^2 phidot^2 / N^2 - l(l+2) phi^2 ]
  ours: eq:modeaction in paper/companion.tex, identical.

STRATEGY.  The quadratic action is homogeneous of degree one in its overall
prefactor, so c_l is strictly proportional to it.  We therefore redo the
closed-form Gelfand-Yaglom computation with the prefactor kept SYMBOLIC (P),
obtaining c_l(P), and then ask which P reproduces each paper's printed number.
If the two papers differ only in P, the discrepancy is a normalisation
convention and not an error in either calculation.

For unit S^3, V_3 = 2 pi^2, and the prefactor in the displayed action is
V_3 / 2 = pi^2.  The candidate explanation to test is V_3 -> 1 in DTL's
on-shell expression, which would give P = 1/2.

Run:  python3 verification/dtl_normalization.py
"""

import sympy as sp

# ---------------------------------------------------------------------------
# 1.  Closed-form c_l with a SYMBOLIC overall prefactor P.
# ---------------------------------------------------------------------------
# On the HH background qbar = Nbar^2 t^2 + 2 i Nbar t, the substitution
# z = Nbar t + i gives qbar = z^2 + 1 and turns the mode equation into
#       d/dz[ (1+z^2)^2 Y' ] + l(l+2) Y = 0,
# with t in [0,1] mapping to z in [i, -s_f], s_f = sqrt(q_f - 1).
# The branch regular at z = i (selected by y(0) = 0) is Y_-.
#
#       c_l = Re[ i P q_f^2 Y_-'(-s_f) / Y_-(-s_f) ]
#
# (eq:zode and eq:generalzsol; the GY normalisation cancels in the
# log-derivative, which is why only P survives as a free constant).

# Parametrise by s_f rather than q_f: with s_f free and positive, q_f = s_f^2+1
# is automatically > 1, which is what lets sympy take the real part without
# stalling on branch conditions for sqrt(q_f - 1).
z, P, sf = sp.symbols('z P s_f', positive=True)
qf = sf ** 2 + 1
I = sp.I


def Y_minus(zz, l):
    """Frobenius branch regular at z = i."""
    expr = (zz - I) ** (l + 1) / (1 + zz ** 2) ** sp.Rational(l, 2)
    return sp.diff(expr, zz)


def c_l_symbolic(l):
    """Return c_l as a function of P and s_f, for integer l."""
    Y = Y_minus(z, l)
    dY = sp.diff(Y, z)
    ratio = sp.simplify((dY / Y).subs(z, -sf))
    # ratio is now a rational function of s_f with real coefficients except
    # for explicit factors of I, so re() resolves cleanly.
    c = sp.re(sp.expand(sp.simplify(I * P * qf ** 2 * ratio)))
    return sp.simplify(c)


print(__doc__.split('Run:')[0])
print("=" * 74)
print("1.  CLOSED FORM WITH SYMBOLIC PREFACTOR P")
print("=" * 74)

predicted = lambda l: -P * l * (l + 1) * (l + 2) * qf / (qf + l * (l + 2))

for l in (2, 3, 4, 5, 10):
    got = c_l_symbolic(l)
    want = sp.simplify(predicted(l))
    diff = sp.simplify(sp.together(got - want))
    assert diff == 0, f"l={l}: closed form mismatch, residual {diff}"
    print(f"  l={l:2d}:  c_l = {sp.nsimplify(want)}   [verified]")

print("\n  => c_l(P) = -P * l(l+1)(l+2) * q_f/(q_f + l(l+2))  for every l tested.")
print("     The prefactor enters linearly and nothing else depends on it.")

# ---------------------------------------------------------------------------
# 2.  Which P does each paper's printed value correspond to?
# ---------------------------------------------------------------------------
print()
print("=" * 74)
print("2.  SOLVING FOR P FROM EACH PRINTED RESULT (large-q_f limit)")
print("=" * 74)

l = sp.symbols('l', positive=True, integer=True)
large_qf = -P * l * (l + 1) * (l + 2)          # c_l as q_f -> oo

# Ours: the large-q_f limit of eq:closedform.
P_ours = sp.solve(sp.Eq(large_qf, -sp.pi ** 2 * l * (l + 1) * (l + 2)), P)[0]

# DTL's printed leading term, at H = 1 (tilde units).
P_dtl = sp.solve(sp.Eq(large_qf, -l * (l + 1) * (l + 2) / 2), P)[0]

print(f"  ours        ->  P = {P_ours}")
print(f"  DTL printed ->  P = {P_dtl}")

ratio = sp.simplify(P_ours / P_dtl)
print(f"\n  ratio P_ours / P_DTL = {ratio}")

V3 = 2 * sp.pi ** 2                             # volume of the unit 3-sphere
assert sp.simplify(ratio - V3) == 0, "ratio is not exactly V_3"
print(f"  V_3 (unit S^3)       = {V3}")
print("  => the ratio is EXACTLY V_3.  Not an accident of l or q_f:")
print("     it is independent of both, as it must be if it is a prefactor.")

# ---------------------------------------------------------------------------
# 3.  The two candidate conventions, stated explicitly.
# ---------------------------------------------------------------------------
print()
print("=" * 74)
print("3.  INTERPRETATION")
print("=" * 74)

assert sp.simplify(P_ours - V3 / 2) == 0, "P_ours is not V_3/2 at V_3 = 2 pi^2"
assert sp.simplify(P_dtl - sp.Rational(1, 2)) == 0, "P_DTL is not 1/2"

print("  The displayed quadratic action carries prefactor V_3/2.  Then:")
print(f"    V_3 = 2 pi^2  (unit S^3)  ->  V_3/2 = {sp.simplify(V3/2)}  = P_ours")
print(f"    V_3 = 1       (unit vol.) ->  V_3/2 = {sp.Rational(1,2)}      = P_DTL")
print()
print("  So OUR normalisation is the one consistent with the action as both")
print("  papers display it, with V_3 = 2 pi^2 for the unit three-sphere.")
print("  DTL's printed on-shell expression corresponds to the same action")
print("  with V_3 set to 1.  The factor is a volume convention carried")
print("  implicitly into their on-shell result, NOT an error in either")
print("  calculation, and NOT a discrepancy in the physics.")

# ---------------------------------------------------------------------------
# 4.  Decisive independent check: DTLS carry V_3 explicitly and agree with us.
# ---------------------------------------------------------------------------
print()
print("=" * 74)
print("4.  CROSS-CHECK AGAINST DTLS (same group, V_3 explicit)")
print("=" * 74)

# DTLS arXiv:1911.06701 give the Bianchi IX anisotropy action with V_3
# explicit; the companion records their on-shell value (sec:bianchi) as
#       Re[ i (-4 V_3 q_f / (3i + sqrt(q_f - 1))) ] = -12 V_3 q_f/(q_f + 8),
# using s_f^2 + 9 = q_f + 8.  Verify that identity, then compare with our
# closed form at l = 2 (Bianchi IX == the l = 2 tensor problem).
sf_sym = sf
V3s = sp.symbols('V_3', positive=True)

dtls_onshell = sp.re(sp.expand(I * (-4 * V3s * qf / (3 * I + sf))))
dtls_closed = -12 * V3s * qf / (qf + 8)
assert sp.simplify(sp.together(dtls_onshell - dtls_closed)) == 0, \
    "DTLS reduction failed"
print(f"  DTLS, reduced:        {dtls_closed}")

ours_l2 = predicted(2).subs(P, V3s / 2)         # our closed form, P = V_3/2
assert sp.simplify(sp.together(ours_l2 - dtls_closed)) == 0, \
    "ours at l=2 does not match DTLS"
print(f"  ours at l=2, P=V_3/2: {sp.simplify(ours_l2)}")
print("  => IDENTICAL, with V_3 left symbolic.")
print()
print("  This settles it.  DTLS, from the same group and in the same model,")
print("  carry V_3 explicitly and agree with our normalisation term by term,")
print("  for arbitrary V_3.  Our prefactor V_3/2 = pi^2 is therefore the")
print("  correct reading of the displayed action; the 2 pi^2 sits between")
print("  DTL's printed on-shell term and DTLS's, not between DTLS and us.")

print()
print("=" * 74)
print("ASSERTIONS PASSED: c_l(P) closed form for l=2,3,4,5,10;")
print("  P_ours/P_DTL = V_3 exactly; P_ours = V_3/2; P_DTL = 1/2;")
print("  DTLS Bianchi IX reduction; ours(l=2, P=V_3/2) == DTLS for free V_3.")
print("=" * 74)
