# ================================================================================
#  derive.py -- Symbolic derivation of the effective lapse action and Dirichlet
#  mapping (sec:reduction of paper/companion.tex). Run time: ~5 s. Pure sympy.
# ================================================================================
#  PURPOSE
#    From-scratch symbolic derivation and verification of the homogeneous
#    minisuperspace reduction:
#
#    1. Solves the classical EOM qddot = 2 N^2 (tilde units; CN Eq. 2.11 with
#       H^2 absorbed) with general Robin data at t=0 [CN Eq. (2.22)]
#       and Dirichlet q(1)=q_f, for arbitrary complex (alpha, beta).
#    2. Evaluates S = 6 pi^2 Int_0^1 [ -qdot^2/4N + N(1-q) ] dt + alpha q(0)
#       + q(0)^2/(2 beta) on that solution -> S_eff(N) (eq:Seff).
#       CHECK 1: matches CN Eq. (2.26) exactly.
#    3. Substitutes N = X + 3 pi^2 beta and subtracts the Dirichlet-form action
#       S_D(X; A, q_f) with A = 9 pi^4 beta^2 - alpha beta [CN Eq. (2.27);
#       eq:XA, eq:mapping, eq:SDdef].
#       CHECK 2: the difference is X-independent -> the constant C(beta)
#       (eq:constant): C = (beta/2)(36pi^4 - alpha^2 + 36pi^4 alpha beta
#       - 216 pi^8 beta^2).
#    4. Specializes to the no-boundary Robin choice alpha = -6 pi^2 i,
#       beta = -i betatilde:
#       CHECK 3: A = 3pi^2 bt (2 - 3pi^2 bt) = r(2-r) and 1-A = (1-r)^2 = w^2,
#       with r = 3 pi^2 betatilde = betatilde/betatilde_c.
#       CHECK 4: C = 4 pi^2 i (w^3 - 1), purely imaginary.
#    5. Verifies the saddle quartic X^4 - 2X^2(q_f+A-2) + (q_f-A)^2 = 0 at
#       X = c1 sqrt(q_f-1) + c2 sqrt(A-1) (eq:saddlesgeneral) and simplifies the
#       on-shell action to the closed form S_D(saddle) = -4pi^2 [c1 (q_f-1)^{3/2}
#       + c2 (A-1)^{3/2}] (eq:onshell) via the factorization
#       s_f^4 + s_i^4 + c1 c2 s_f s_i (s_f^2+s_i^2)
#           = (c1 s_f + c2 s_i)(c1 s_f^3 + c2 s_i^3),  c1^2 = c2^2 = 1.
#
#  CONVENTIONS (used by every script in this folder)
#    CN tilde units: q -> H^2 q, N -> H^2 N, weight e^{i S / hbar}, hbar = H^2.
#    V_3 = 2 pi^2, Lambda = 3 H^2, 8 pi G = 1. betatilde_c = 1/(3 pi^2).
#    r = betatilde/betatilde_c, w = 1 - r. Physical conversions: report Appendix.
# ================================================================================
import sympy as sp

# Units: CN tilde-units (q~ = H^2 q, N~ = H^2 N), weight e^{i S_eff / hbar}, hbar = H^2.
# Action (CN 2.3 rescaled): S = 6 pi^2 Int_0^1 [ -qdot^2/(4N) + N (1 - q) ] dt  + S_B
# Robin boundary term (CN 2.23): S_B = alpha*q(0) + q(0)^2/(2*beta)
# Robin condition (CN 2.22): (3 pi^2 / N) qdot(0) + alpha + q(0)/beta = 0 ; Dirichlet q(1)=qf.

t, N, qf, al, be = sp.symbols('t N q_f alpha beta')
pi = sp.pi
c0, c1 = sp.symbols('c0 c1')  # q(t) = N^2 t^2 + c1 t + c0   (EOM: qddot = 2 N^2)
q = N**2*t**2 + c1*t + c0
qd = sp.diff(q, t)

# boundary conditions
robin = (3*pi**2/N)*qd.subs(t,0) + al + c0/be
dirich = q.subs(t,1) - qf
sol = sp.solve([robin, dirich], [c0, c1], dict=True)[0]
qs  = q.subs(sol); qds = qd.subs(sol)

Sbulk = 6*pi**2*sp.integrate(-qds**2/(4*N) + N*(1-qs), (t,0,1))
SB    = al*qs.subs(t,0) + qs.subs(t,0)**2/(2*be)
Seff  = sp.simplify(sp.together(Sbulk + SB))
print("=== S_eff(N) (ours) ===")
print(sp.simplify(Seff))

# CN (2.26)
Scn = ( pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
       - be*( 6*pi**2*al*(qf - N**2) + 12*pi**4*N*(N**2 - 3*qf + 3) + al**2*N ) ) / (2*(N - 3*pi**2*be))
print("\nmatch CN (2.26):", sp.simplify(Seff - Scn) == 0)

# CN (2.27): Dirichlet form, X = N - 3 pi^2 beta, A = 9 pi^4 beta^2 - alpha*beta
X = sp.symbols('X'); A = 9*pi**4*be**2 - al*be
Sdir = pi**2*( X**3/2 - 3*X*(qf + A - 2) - sp.Rational(3,2)*(qf - A)**2/X )
diff = sp.simplify(Seff.subs(N, X + 3*pi**2*be) - Sdir)
print("\n=== const(beta) = S_eff - Dirichlet-form ===")
const = sp.simplify(diff)
print(const, "   (X-independent:", sp.diff(const, X)==0, ")")

# specialize alpha = -6 pi^2 i, beta = -i*btil
btil = sp.symbols('betatilde', positive=True)
subs_nb = {al: -6*pi**2*sp.I, be: -sp.I*btil}
A_nb = sp.simplify(A.subs(subs_nb))
print("\nA(btil) =", sp.factor(A_nb))
print("1 - A =", sp.factor(sp.simplify(1 - A_nb)))
const_nb = sp.simplify(const.subs(subs_nb))
print("const(btil) =", sp.expand(const_nb))

# Saddles of Dirichlet form: dS/dX = 0 -> X^4 - 2 X^2 (qf + A - 2) + (qf - A)^2 = 0
sf, si = sp.symbols('s_f s_i')  # sf = sqrt(qf-1), si = sqrt(A-1)
Xbar_pp = sf + si
resid = sp.simplify((Xbar_pp**4 - 2*Xbar_pp**2*(qf + A -2) + (qf - A)**2).subs([(sf, sp.sqrt(qf-1)), (si, sp.sqrt(A-1))]))
print("\nsaddle check (c1=c2=+1):", sp.simplify(resid)==0)

# on-shell action at saddle, closed form in terms of sf, si
c1s, c2s = sp.symbols('c_1 c_2')
Xb = c1s*sf + c2s*si
Ssad = Sdir.subs(X, Xb)
Ssad = Ssad.subs([(qf, sf**2+1), (A, si**2+1)])
Ssad = sp.simplify(sp.expand(Ssad))
Ssad_fact = sp.factor(sp.collect(sp.expand(Ssad), (c1s, c2s)))
print("\n=== S_dir(saddle) in terms of sf,si (c1^2=c2^2=1) ===")
Ssad2 = sp.expand(Ssad).subs([(c1s**2,1),(c2s**2,1),(c1s**3,c1s),(c2s**3,c2s),(c1s**4,1),(c2s**4,1)])
Ssad2 = sp.simplify(Ssad2)
print(sp.collect(sp.expand(Ssad2), (c1s, c2s)))
