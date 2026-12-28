#!/usr/bin/env python3
"""
Derives the exact convention dictionary between our Robin parameter and that of
AMN arXiv:2507.10537 (eq:amndict), matching our anti-linear shift
2 i r with their 3/beta_A numerically via the pole position of the lapse integrand.

THE TWO PAIRINGS
----------------
Our pairing (sec:saddles):              Nbar_4 = conj(Nbar_1 + 2 i r)
Their Eq. (128):                         Ntil_+ = conj(N_+   + 3/beta_A)

Both are "conjugation plus a purely imaginary, beta-dependent shift", but
without a dictionary between beta_A and our beta_C the two shifts could not be
compared.

THE OBSERVATION THAT SETTLES IT
-------------------------------
Each paper's lapse integrand has a simple pole, and in BOTH papers the shift is
exactly minus twice the pole position:

  ours   pole at  N_p = 3 pi^2 beta_C          (companion, measure X = N - 3 pi^2 beta_C)
  theirs pole at  N_p = -3/(2 beta_A)          (their Eq. (32), denominator 18(3 + 2 N_c beta_A))

  shift = -2 N_p  in both cases.

So the anti-linear map is, in both papers,

      N  ->  conj(N - 2 N_p),

which for purely imaginary N_p = i p reads N_x + i N_y -> N_x + i(2p - N_y):
REFLECTION OF THE IMAGINARY PART ABOUT THE HEIGHT OF THE POLE, real part fixed.
That statement is convention-independent, which is why the two shifts had to
agree once the poles were identified.

It also explains the two limits AMN report for their Eq. (125):
  * Neumann  (beta_A -> 0):   N_p -> infinity, no map          -- they say it does not exist
  * Dirichlet(beta_A -> oo):  N_p -> 0, map is plain conj(N)   -- they say it is present

MATCHING THE POLES gives the dictionary, and the shifts then agree identically.

Run:  python3 verification/amn_shift_dictionary.py
"""

import sympy as sp

print(__doc__.split('Run:')[0])

# ---------------------------------------------------------------------------
# Symbols.  beta_C is our Robin parameter (CN convention), beta_A is theirs.
# bt = beta-tilde, real and positive; our beta_C = -i bt.  r = 3 pi^2 bt.
# ---------------------------------------------------------------------------
bt, r = sp.symbols('beta_tilde r', positive=True)
beta_A, beta_C = sp.symbols('beta_A beta_C')
I, pi = sp.I, sp.pi

# ---------------------------------------------------------------------------
# 1.  The two pole positions.
# ---------------------------------------------------------------------------
print("=" * 74)
print("1.  POLE OF THE LAPSE INTEGRAND IN EACH CONVENTION")
print("=" * 74)

N_p_ours = 3 * pi ** 2 * beta_C                 # measure X^{-1/2}, X = N - 3 pi^2 beta_C
N_p_theirs = -3 / (2 * beta_A)                  # their Eq. (32), denom 18(3 + 2 N_c beta_A)

print(f"  ours   : N_p = {N_p_ours}")
print(f"  theirs : N_p = {sp.simplify(N_p_theirs)}")

# In tilde units our beta_C = -i*bt, and r = 3 pi^2 bt, so the pole is at -i r.
N_p_ours_tilde = sp.simplify(N_p_ours.subs(beta_C, -I * bt))
assert sp.simplify(N_p_ours_tilde - (-I * 3 * pi ** 2 * bt)) == 0
# express via r
assert sp.simplify(N_p_ours_tilde.subs(bt, r / (3 * pi ** 2)) - (-I * r)) == 0
print(f"  ours, tilde units, via r = 3 pi^2 beta_tilde:  N_p = -i r   [verified]")

# ---------------------------------------------------------------------------
# 2.  The shift is -2 N_p in both papers.
# ---------------------------------------------------------------------------
print()
print("=" * 74)
print("2.  SHIFT = -2 * (POLE POSITION), IN BOTH PAPERS")
print("=" * 74)

shift_ours = 2 * I * r                           # companion: Nbar_4 = conj(Nbar_1 + 2 i r)
shift_theirs = 3 / beta_A                        # their Eq. (128): conj(N_+ + 3/beta_A)

assert sp.simplify(shift_ours - (-2 * (-I * r))) == 0, "ours is not -2 N_p"
assert sp.simplify(shift_theirs - (-2 * N_p_theirs)) == 0, "theirs is not -2 N_p"
print(f"  ours   : 2 i r   == -2 * (-i r)        [verified]")
print(f"  theirs : 3/beta_A == -2 * (-3/(2 beta_A)) [verified]")
print()
print("  => both maps are  N -> conj(N - 2 N_p).  For N_p = i p this is")
print("     N_x + i N_y -> N_x + i(2p - N_y): reflection of Im N about the")
print("     height of the pole, with Re N fixed.  Convention-independent.")

# ---------------------------------------------------------------------------
# 3.  The dictionary, from equating the poles.
# ---------------------------------------------------------------------------
print()
print("=" * 74)
print("3.  THE DICTIONARY")
print("=" * 74)

sol = sp.solve(sp.Eq(N_p_ours, N_p_theirs), beta_A)
assert len(sol) == 1
dict_betaA = sp.simplify(sol[0])
print(f"  equating poles  3 pi^2 beta_C = -3/(2 beta_A)  gives")
print(f"      beta_A = {dict_betaA}")

expected = -1 / (2 * pi ** 2 * beta_C)
assert sp.simplify(dict_betaA - expected) == 0
print(f"      i.e. beta_A = -1/(2 pi^2 beta_C)   -- RECIPROCAL, with a 2 pi^2 = V_3 factor")

# In tilde units: beta_C = -i bt, so |beta_A| = 1/(2 pi^2 bt).
betaA_tilde = sp.simplify(dict_betaA.subs(beta_C, -I * bt))
print(f"\n  in tilde units (beta_C = -i beta_tilde):  beta_A = {betaA_tilde}")
assert sp.simplify(betaA_tilde - (-I / (2 * pi ** 2 * bt))) == 0
print(f"      so |beta_A| = 1/(2 pi^2 beta_tilde)      [verified]")
print("\n  This is the reciprocal structure already established for AMN's earlier")
print("  papers in verification/amn_convention_map.py (beta_A <-> -1/beta_C);")
print("  what is new here is the explicit 2 pi^2, fixed by the pole positions.")

# ---------------------------------------------------------------------------
# 4.  Under the dictionary, do the two shifts agree numerically?
# ---------------------------------------------------------------------------
print()
print("=" * 74)
print("4.  THE SHIFTS, COMPARED UNDER THE DICTIONARY")
print("=" * 74)

theirs_mapped = sp.simplify(shift_theirs.subs(beta_A, dict_betaA).subs(beta_C, -I * bt))
ours_in_bt = sp.simplify(shift_ours.subs(r, 3 * pi ** 2 * bt))

print(f"  ours              2 i r          = {ours_in_bt}")
print(f"  theirs  3/beta_A  under the map  = {theirs_mapped}")
resid = sp.simplify(theirs_mapped - ours_in_bt)
assert resid == 0, f"shifts disagree, residual {resid}"
print(f"  difference                       = {resid}")
print()
print("  => IDENTICAL, not merely equal in form and sign.  Both equal")
print("     6 pi^2 i beta_tilde = 2 i r.  The caveat is closed.")

# ---------------------------------------------------------------------------
# 5.  Consistency: the two limits AMN state for their Eq. (125).
# ---------------------------------------------------------------------------
print()
print("=" * 74)
print("5.  CONSISTENCY WITH THE LIMITS THEY REPORT")
print("=" * 74)

# Their Neumann is beta_A -> 0, which under the dictionary is beta_tilde -> oo.
lim_neumann = sp.limit(sp.Abs(-3 / (2 * beta_A)).rewrite(sp.Abs), beta_A, 0, '+')
print(f"  beta_A -> 0   (their Neumann)  : |N_p| -> {lim_neumann}  -> no map")
print("                                   they state Eq. (125) does not exist there")

lim_dirichlet = sp.limit(-3 / (2 * beta_A), beta_A, sp.oo)
print(f"  beta_A -> oo  (their Dirichlet): N_p -> {lim_dirichlet}  -> map is plain conj(N)")
print("                                   they state Eq. (125) is present there")
assert lim_dirichlet == 0

# And in OUR variables the same two limits, via the dictionary:
print()
print("  Under the dictionary these are our beta_tilde -> oo (Neumann) and")
print("  beta_tilde -> 0 (Dirichlet), which is the correct correspondence:")
print("  our r -> 0 IS Dirichlet, and there the pole sits at the origin and the")
print("  map degenerates to conjugation about the real axis.")
assert sp.simplify(N_p_ours_tilde.subs(bt, 0)) == 0

print()
print("=" * 74)
print("ASSERTIONS PASSED: shift = -2 N_p in both conventions;")
print("  beta_A = -1/(2 pi^2 beta_C), i.e. |beta_A| = 1/(2 pi^2 beta_tilde);")
print("  the two shifts agree identically under that map; Neumann/Dirichlet")
print("  limits reproduce the two statements AMN make about their Eq. (125).")
print("=" * 74)
