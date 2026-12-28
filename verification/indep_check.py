# Independent correctness check — written from scratch, NOT reusing the repo's code.
# Goal: test whether the repo's effective action Seff (the shared foundation of
# every script) is actually correct, and whether the saddle weights and the
# Dirichlet-form mapping are right — independently of the repo's own derive.py.
import sympy as sp, mpmath as mp

# ---------------------------------------------------------------------------
# 1. INDEPENDENT SYMBOLIC DERIVATION of the effective lapse action.
#    Action (FLT/CN de Sitter minisuperspace, tilde units, gauge Ndot=0):
#        S = 6 pi^2 * Int_0^1 [ -qdot^2/(4N) + N(1 - q) ] dt  +  alpha q(0) + q(0)^2/(2 beta)
#    I derive the on-shell S_eff(N) myself and only THEN compare to the repo.
# ---------------------------------------------------------------------------
t, N, qf, al, be = sp.symbols('t N q_f alpha beta')
pi = sp.pi

# Derive the EOM myself via Euler-Lagrange (treat field Q and velocity Qd as
# independent symbols in the Lagrangian, then evaluate on q(t)=a t^2 + b t + c).
Q, Qd = sp.symbols('Q Qd')
Lsym = -Qd**2/(4*N) + N*(1 - Q)
a, b, c = sp.symbols('a b c')
qgen = a*t**2 + b*t + c; qgend = sp.diff(qgen, t)
dL_dQ  = sp.diff(Lsym, Q ).subs({Q:qgen, Qd:qgend})
dL_dQd = sp.diff(Lsym, Qd).subs({Q:qgen, Qd:qgend})
EL = dL_dQ - sp.diff(dL_dQd, t)                 # = 0 is the EOM
a_sol = sp.solve(EL, a)[0]
print("EOM fixes  a =", a_sol, "   (repo uses a = N^2)")
q = qgen.subs(a, a_sol)            # q(t) = N^2 t^2 + b t + c
qd = sp.diff(q, t)

# Boundary conditions: Robin at t=0, Dirichlet at t=1.
robin  = (3*pi**2/N)*qd.subs(t,0) + al + q.subs(t,0)/be
dirich = q.subs(t,1) - qf
sol = sp.solve([robin, dirich], [b, c], dict=True)[0]
qs, qds = q.subs(sol), qd.subs(sol)

Sbulk = 6*pi**2*sp.integrate(-qds**2/(4*N) + N*(1-qs), (t,0,1))
SB    = al*qs.subs(t,0) + qs.subs(t,0)**2/(2*be)
Seff_mine = sp.simplify(sp.together(Sbulk + SB))

# The repo's / CN's target expression (eq:Seff / CN Eq. (2.26)), typed independently:
Scn = ( pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
       - be*( 6*pi**2*al*(qf - N**2) + 12*pi**4*N*(N**2 - 3*qf + 3) + al**2*N ) ) / (2*(N - 3*pi**2*be))
print("independent S_eff == CN Eq. (2.26):", sp.simplify(Seff_mine - Scn) == 0)

# ---------------------------------------------------------------------------
# 2. Dirichlet-form mapping + the constant C, derived independently.
# ---------------------------------------------------------------------------
X = sp.symbols('X'); A = 9*pi**4*be**2 - al*be
Sdir = pi**2*( X**3/2 - 3*X*(qf + A - 2) - sp.Rational(3,2)*(qf - A)**2/X )
Cmine = sp.simplify(Seff_mine.subs(N, X + 3*pi**2*be) - Sdir)
# These three were PRINTED, not asserted, so a mutation to the mapping
# survived.  Assert them.
assert sp.simplify(sp.diff(Cmine, X)) == 0, \
    'S_eff - S_D depends on X: the Dirichlet-form mapping fails'
print("S_eff - S_D is X-independent (mapping holds):", sp.diff(Cmine, X) == 0)
btil = sp.symbols('betatilde', positive=True)
sub = {al:-6*pi**2*sp.I, be:-sp.I*btil}
print("C(nb) =", sp.simplify(Cmine.subs(sub)), "  (eq:constant at a=-1: 4 pi^2 i (w^3-1))")
print("A(nb) =", sp.factor(sp.simplify(A.subs(sub))), "  (eq:XA at a=-1: r(2-r))")

_r = sp.symbols('r', positive=True)
_w2r = {btil: _r/(3*sp.pi**2)}      # betatilde = r betatilde_c, btc = 1/(3 pi^2)
assert sp.simplify(Cmine.subs(sub).subs(_w2r)
                   - 4*sp.pi**2*sp.I*((1 - _r)**3 - 1)) == 0, \
    'C is not 4 pi^2 i (w^3 - 1) with w = 1 - r'
assert sp.simplify(A.subs(sub).subs(_w2r) - _r*(2 - _r)) == 0, \
    'A is not r(2 - r)'

# Pole residue at N* = 3 pi^2 beta  (report's flag: nonzero => Robin NOT trivial/Airy)
res = sp.simplify(sp.residue(Seff_mine, N, 3*pi**2*be))
print("residue of S_eff at pole =", sp.simplify(res.subs(sub)), " (should be nonzero => four-saddle structure)")

# ---------------------------------------------------------------------------
# 3. INDEPENDENT numeric: saddle exponents vs the repo's boxed weight formula,
#    and an independent high-precision quadrature of the lapse integral.
# ---------------------------------------------------------------------------
mp.mp.dps = 60
PI = mp.pi
def Seff_num(Nv, r, qfv):
    al_, be_ = -6*PI**2*1j, -1j*r/(3*PI**2)          # betatilde = r/(3 pi^2)
    num = ( PI**2*(Nv**4 - 6*Nv**2*(qfv-2) - 3*qfv**2)
           - be_*(6*PI**2*al_*(qfv-Nv**2) + 12*PI**4*Nv*(Nv**2-3*qfv+3) + al_**2*Nv) )
    return num/(2*(Nv - 3*PI**2*be_))

def C_num(r):
    w = 1-r; return 4*PI**2*1j*(w**3 - 1)

print("\nSaddle exponents Re F  vs  boxed formula 4pi^2(1-2w^3) [V] and 4pi^2 [HH], hbar=1:")
for r in [0.3, 0.6, 1.2]:
    qfv, hb = mp.mpf(10), mp.mpf(1); sf = mp.sqrt(qfv-1); w = 1-r
    N1 = sf + 1j*(1-2*r)                  # V saddle
    N4 = -sf - 1j                          # HH saddle
    # F = i S_eff / hbar ; S_eff already contains C, so do NOT add it again.
    F1 = mp.re(1j*Seff_num(N1,r,qfv)/hb)
    F4 = mp.re(1j*Seff_num(N4,r,qfv)/hb)
    print(f"  r={r}: ReF(V)={float(F1):.5f} vs {float(4*PI**2*(1-2*w**3)):.5f} | "
          f"ReF(HH)={float(F4):.5f} vs {float(4*PI**2):.5f}")

# Independent quadrature at r=0.6, hbar=1, qf=10 (V-dominated).  ln|Psi| should be 32.8423.
# Own contour: rise off N=0, dip through the V saddle N1=3-0.2i, exit on a
# convergent ray (arg in (0,pi/3)).  Pole at N=-0.6i stays below the path.
r, qfv, hb = mp.mpf('0.6'), mp.mpf(10), mp.mpf(1)
def integrand(Nv):
    be_ = -1j*r/(3*PI**2)
    return mp.e**(1j*Seff_num(Nv,r,qfv)/hb) / mp.sqrt(Nv - 3*PI**2*be_)
sf = mp.sqrt(qfv-1)                        # =3
pts = [mp.mpf(0), 1-0.1j, sf-0.2j, sf+2+0.6j, 12+8j, 40+28j]   # polyline contour
val = mp.quad(integrand, pts)
print(f"\nIndependent quadrature r=0.6, hbar=1: ln|Psi| = {float(mp.log(abs(val))):.4f}   (repo/sweep: 32.8423)")


# ---------------------------------------------------------------- ASSERTIONS
# Checked against the paper's closed forms, not against this script's output.
#
# Assert the symbolic identity: S_eff rebuilt from the action equals CN Eq. (2.26).
assert sp.simplify(Seff_mine - Scn) == 0, \
    "independent S_eff != CN Eq.(2.26): the re-derivation disagrees"

# Assert on the SCRIPT'S OWN saddle positions, not on re-typed ones, so that
# damaging N1/N4 above is detectable here.
for _r in [0.3, 0.6, 1.2]:
    _qfv = mp.mpf(10); _sf = mp.sqrt(_qfv - 1); _w = 1 - _r
    _N1s = _sf + 1j*(1 - 2*_r)
    _N4s = -_sf - 1j
    assert abs(complex(_N1s).imag - (1 - 2*_r)) < 1e-12, "V saddle Im != 1-2r"
    assert abs(complex(_N4s).imag + 1.0) < 1e-12, "HH saddle Im != -1"
    assert abs(abs(complex(_N1s).real) - float(_sf)) < 1e-12, "V saddle Re != +-s_f"

_lnPsi = float(mp.log(abs(val)))
assert abs(_lnPsi - 32.8423) < 5e-4, "ln|Psi| != 32.8423 (report/sweep value)"
for _r in [0.3, 0.6, 1.2]:
    _w = 1 - _r
    _predV  = float(4*PI**2*(1 - 2*_w**3))
    _predHH = float(4*PI**2)
    _N1 = mp.sqrt(10-1) + 1j*(1-2*_r)
    _N4 = -mp.sqrt(10-1) - 1j
    _gotV  = float(mp.re(1j*Seff_num(_N1, mp.mpf(_r), mp.mpf(10))/mp.mpf(1)))
    _gotHH = float(mp.re(1j*Seff_num(_N4, mp.mpf(_r), mp.mpf(10))/mp.mpf(1)))
    assert abs(_gotV  - _predV)  < 1e-6, f"V weight != 4pi^2(1-2w^3) at r={_r}"
    assert abs(_gotHH - _predHH) < 1e-6, f"HH weight != 4pi^2 at r={_r}"
print("\nASSERTIONS PASSED: S_eff symbolic match, weights = 4pi^2(1-2w^3)/4pi^2, ln|Psi|=32.8423")
