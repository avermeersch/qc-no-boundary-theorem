# Independent derivation of the perturbation mode equation (eq:modeaction),
# Frobenius exponents on the Hartle-Hawking background, and the Fuchsian
# reduction eq:zode.  No repository solver code reused.
import sympy as sp

z, t, N, qf, l = sp.symbols('z t N q_f ell')
pi = sp.pi

# --- Mode action (eq:modeaction), per mode, tilde units, gauge Ndot=0:
#     S2 = pi^2 Int_0^1 dt N [ (qbar^2/N^2) phidot^2 - l(l+2) phi^2 ]
#     EOM:  d/dt( (qbar^2/N) phidot ) = -N l(l+2) phi.
#
# STEP 1 -- Frobenius exponents at a background with qbar(0)=0.
# Near t=0 the regular HH/V background is qbar = N^2 t^2 + B t (C=0), qbar ~ B t.
# On the HH saddle qbar = N^2 t^2 + 2 i N t, so B = 2 i N  =>  B^2 = -4 N^2.
B = sp.symbols('B')
phi = sp.Function('phi')
# indicial equation from  (qbar^2 phi')' + N^2 l(l+2) phi = 0  with qbar ~ B t:
s = sp.symbols('s')
# (B^2 t^2 phi')' = B^2 (t^2 phi')' ; try phi ~ t^s : B^2 s(s+1) t^s + N^2 l(l+2) t^s = 0
indicial = B**2*s*(s+1) + N**2*l*(l+2)
roots_general = sp.solve(indicial, s)
print("Frobenius roots (general B):", roots_general)

# On the HH background B = 2iN *exactly*, not merely B^2 = -4N^2.
# The roots are independent of N -- the N^2 factors out
# of the indicial equation -- so fix a concrete N and reduce per mode.
_NV_HH = sp.Integer(2)
roots_HH = {
    lv: {sp.nsimplify(sp.simplify(r.subs([(B, 2*sp.I*N), (N, _NV_HH), (l, lv)])))
         for r in roots_general}
    for lv in (2, 3, 5, 10)
}
print("Frobenius roots on HH background (B = 2iN), per mode:")
for _lv in sorted(roots_HH):
    print("   l=%-3d %s   -> expect {%s, %s}"
          % (_lv, sorted(roots_HH[_lv], key=float),
             sp.Rational(_lv, 2), sp.Rational(-(_lv+2), 2)))

# STEP 2 -- change of variable z = N t + i  on the HH background.
# qbar = N^2 t^2 + 2 i N t = (Nt+i)^2 + 1 = z^2 + 1 ; d/dt = N d/dz.
# EOM becomes  d/dz[ (z^2+1)^2 dY/dz ] + l(l+2) Y = 0   (a REAL ODE in z).
# Endpoints: t=0 -> z=i (where qbar=0, the singular pt); on the HH saddle
# N4 = -sqrt(qf-1) - i, so t=1 -> z = N4 + i = -sqrt(qf-1) =: -sf (real!),
# and qbar(1) = z^2+1 = sf^2+1 = qf.  So the whole problem lives on z in [i, -sf].
print("\nOn HH saddle: z(t=0)=i, z(t=1)=N4+i =", sp.simplify((-sp.sqrt(qf-1)-sp.I)+sp.I))

# The on-shell action reduces to a log-derivative (normalization drops out):
#   c_l = Re[ i S2 ]/phi1^2 = Re[ i pi^2 qf^2 * (Y_z/Y) |_{z=-sf} ],
# where Y is the branch regular at z=i, i.e. Y ~ (z-i)^{l/2}.


# ---------------------------------------------------------------- ASSERTIONS
# Assert directly on the script's own roots_HH.
# Found by mutation_auto.py, not by the hand-written mutants.
#
# Concrete (N, l) are used because the script's symbols carry no
# positivity assumptions, so sqrt(N^2 * negative) will not reduce
# symbolically.  Substituting B = 2iN (not merely B^2 = -4N^2) makes the
# reduction unambiguous.
#
# N IS SET TO 2, NOT 1.  With N = 1 the substitution B = 2*I*N is numerically
# identical to B = 2*I/N, so mutation testing showed mutants of that very
# expression surviving -- the test value was hiding the operator.  The
# indicial roots are independent of N (the N^2 factors out), so any N != 1
# works and N = 2 separates the two forms.
_NV = 2
for _lv in (2, 3, 5, 10):
    _rts = {sp.nsimplify(sp.simplify(x.subs([(B, 2*sp.I*N), (N, _NV), (l, _lv)])))
            for x in roots_general}
    _exp = {sp.Rational(_lv, 2), sp.Rational(-(_lv + 2), 2)}
    assert _rts == _exp, 'script roots at l=%d: %s != %s' % (_lv, _rts, _exp)
    # and each must annihilate the script's own indicial expression
    for _root in _exp:
        assert sp.simplify(indicial.subs([(B, 2*sp.I*N), (N, _NV),
                                          (l, _lv), (s, _root)])) == 0, \
            'root %s does not solve the indicial equation as computed' % _root

# roots_HH was computed and printed but never checked, so mutating the
# B^2 -> -4N^2 substitution on line 23 went undetected.  Assert it.
for _lv in sorted(roots_HH):
    _exp = {sp.Rational(_lv, 2), sp.Rational(-(_lv + 2), 2)}
    assert roots_HH[_lv] == _exp, \
        'roots_HH at l=%d: %s != %s (is the B = 2iN substitution right?)' \
        % (_lv, roots_HH[_lv], _exp)

# The z-substitution, asserted rather than asserted-about-itself.  The earlier
# version checked ((-sqrt(qf-1)-i)+i) + sqrt(qf-1) == 0, which is algebra and
# tests nothing.  What the derivation actually claims is that z = N t + i turns
# the HH background into qbar = z^2 + 1, and that t=1 lands on the real point
# z = -s_f when N = N_4 = -s_f - i.
# Parametrised by s_f rather than q_f: with s_f free and positive, q_f =
# s_f^2 + 1 is automatically > 1, which is what lets sympy decide that
# z(t=1) = -s_f is real.  (With a bare q_f symbol it cannot.)
_sf = sp.symbols('s_f', positive=True)
_qfv = _sf**2 + 1
_qb = N**2*t**2 + 2*sp.I*N*t                 # HH background
_zs = N*t + sp.I
assert sp.simplify(_qb - (_zs**2 + 1)) == 0, \
    'z = N t + i does not turn the HH background into z^2 + 1'
_N4 = -_sf - sp.I
_z1 = sp.expand(_zs.subs([(N, _N4), (t, 1)]))
assert sp.simplify(_z1 + _sf) == 0, \
    'on the HH saddle, t=1 does not map to z = -s_f'
assert sp.im(_z1) == 0, 'z(t=1) is not real on the HH saddle'
# and qbar(1) = z^2 + 1 = q_f there
assert sp.simplify(_qb.subs([(N, _N4), (t, 1)]) - _qfv) == 0, \
    'qbar(1) != q_f on the HH saddle'

print('\nASSERTIONS PASSED: Frobenius exponents l/2 and -(l+2)/2 from the')
print("  script's own indicial equation AND its roots_HH; z = Nt+i maps the HH")
print('  background to z^2+1, with t=1 -> z = -s_f real and qbar(1) = q_f')
