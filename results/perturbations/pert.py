# ================================================================================
#  pert.py -- Tensor-mode fluctuation exponents on the contributing saddle
#  (sec:oneloop and fig:phases of paper/companion.tex). Output: data/pert_sweep.json.
#  Run time: ~2 min.
# ================================================================================
#  PURPOSE
#    Tensor-mode fluctuation problem on the contributing background saddle,
#    as a function of r = betatilde/betatilde_c. Per mode l >= 2:
#      action  S2 = pi^2 Int_0^1 dt N [ qbar^2 phidot^2/N^2 - l(l+2) phi^2 ]
#      EOM     (qbar^2 ydot)' = -N^2 l(l+2) y                     [eq:modeaction]
#      on-shell with phi(0)=0, phi(1)=phi1:
#              S2 = pi^2 q_f^2 phi1^2 y'(1) / (Nbar y(1))
#      stability coefficient  c_l = Re[ i pi^2 q_f^2 y'(1) / (Nbar y(1)) ]
#        c_l < 0: Gaussian-suppressed (stable);  c_l > 0: inverse-Gaussian
#        (the Feldbrugge-Lehners-Turok "no smooth beginning" instability).
#      y(1) = Gelfand-Yaglom determinant in the y(0)=0, y'(0)=1 scheme.
#
#  BACKGROUNDS (function background(); derived from CN 2.30-2.33, verified
#  symbolically):
#    r < 1 (V branch):  Nbar = sqrt(q_f-1) + i(1-2r),
#                       qbar = Nbar^2 t^2 - 2i(1-2r) Nbar t + 4r(1-r)
#                       NOTE qbar(0) = 4r(1-r) is REAL; = 1 (throat) at r = 1/2,
#                       where Nbar is real -> real Lorentzian bounce.
#    r > 1 (HH branch): Nbar = sqrt(q_f-1) - i, qbar = Nbar^2 t^2 + 2i Nbar t,
#                       betatilde-INDEPENDENT (hence all r>1 rows identical).
#
#  BOUNDARY CONDITION SUBTLETY (sec:modes): wherever qbar(0) = 0 the mode
#  equation has a regular singular point with Frobenius exponents l/2 and
#  -(l+2)/2, so phi(0)=0 automatically SELECTS the regular branch -- i.e. the
#  same prescription is honest Dirichlet on the V branch and DTL's regularity
#  condition at r=0 and r>=1. Numerically: if C = qbar(0) != 0, start with
#  y(0)=0, y'(0)=1; if C = 0, Frobenius start y = t0^{l/2} at t0 = 1e-12.
#
#  NUMERICS: complex RK4 on the cubic-graded mesh t = s^3 (dense near the
#  near-singular point t* ~ qbar(0)/|B| when qbar(0) is small). Validations
#  printed by this script:
#    - K-refinement convergence;
#    - mpmath.odefun cross-check (agrees to 10 digits);
#    - EXACT antisymmetry c_l(1-r) = -c_l(r)  [eq:antisym] to 1e-16
#      (analytic reason: r -> 1-r conjugates the background);
#    - endpoints: r=0 reproduces FLT instability (+131.59, +236.87, +460.58 for
#      l=2,3,5 at q_f=10); r>=1 gives the exact negatives = -40 pi^2/3, -24 pi^2,
#      -140 pi^2/3, approaching
#      -pi^2 l(l+1)(l+2) as q_f -> infinity (DTL's stable spectrum).
#    - GY scaling as r -> 1-: |y(1)| ~ [4r(1-r)]^{-(l-2)/2}  [eq:GYscaling];
#      matching argument: y ~ t at t ~ t* decomposes onto t^{l/2} with
#      coefficient ~ t*^{1-l/2}.
#
#  HEADLINE RESULT: stability flips at r = 1/2 (betatilde_c / 2) for ALL modes
#  simultaneously -> the three-phase family of tab:phases (unstable tunneling /
#  STABLE tunneling / no-boundary), and c_l is continuous at r = 1.
#
#  !! FRAGILITY WARNING: downstream scripts may reuse this file's functions by
#     exec()'ing everything above the first line assigning the numeric value of
#     q_f; keep that assignment where it is.
# ================================================================================
import numpy as np, json, sys
pi = np.pi

def background(r, qf):
    """contributing saddle background, tilde units: qbar = Nb^2 t^2 + B t + C"""
    s = np.sqrt(qf-1)
    if r < 1:
        Nb = s + 1j*(1-2*r)            # N1, Vilenkin-type
        B  = -2j*(1-2*r)*Nb
        C  = 4*r*(1-r)
    else:
        Nb = s - 1j                    # N4, HH (beta-independent)
        B  = 2j*Nb
        C  = 0.0
    return Nb, B, C

def solve_mode(r, qf, l, K=6000):
    """RK4 for (qbar^2 y')' + Nb^2 l(l+2) y = 0 on t in [0,1], cubic-graded mesh.
       Init: y(0)=0,y'(0)=1 if qbar(0)!=0; else Frobenius y~t^{l/2}."""
    Nb, B, C = background(r, qf)
    lam = Nb**2*l*(l+2)
    q  = lambda t: Nb**2*t**2 + B*t + C
    qp = lambda t: 2*Nb**2*t + B
    def rhs(t, Y):
        y, v = Y
        qq = q(t)
        return np.array([v, -(2*qq*qp(t)*v + lam*y)/(qq*qq)])
    # mesh: t = s^3 grading near 0
    if abs(C) > 1e-14:
        s0 = 0.0; Y = np.array([0+0j, 1+0j])
    else:
        t0 = 1e-12; s0 = t0**(1/3.)
        Y = np.array([t0**(l/2.), (l/2.)*t0**(l/2.-1)], dtype=complex)
    ss = np.linspace(s0, 1.0, K+1)
    for i in range(K):
        sA, sB2 = ss[i], ss[i+1]
        h = sB2 - sA
        def F(s_, Y_):  # dY/ds = 3 s^2 rhs(t=s^3)
            return 3*s_*s_*rhs(s_**3, Y_)
        k1 = F(sA, Y); k2 = F(sA+h/2, Y+h/2*k1)
        k3 = F(sA+h/2, Y+h/2*k2); k4 = F(sA+h, Y+h*k3)
        Y = Y + h/6*(k1+2*k2+2*k3+k4)
    y1, v1 = Y
    c = np.real(1j*pi**2*qf**2*v1/(Nb*y1))     # stability coefficient (per 1/hbar)
    return y1, v1, c

qf = 10.0
# --- validations ---
print("convergence check (r=0.5, l=2): K=3000 vs 6000 vs 12000:")
for K in (3000, 6000, 12000):
    y1,v1,c = solve_mode(0.5, qf, 2, K)
    print(f"   K={K}: y(1)={y1:.10g}  c={c:.10g}")
print("\nHH side (r>1, background beta-independent) - c_l and DTL scaling -l(l+1)(l+2)/2:")
for l in (2,3,5,10):
    y1,v1,c = solve_mode(1.3, qf, l)
    print(f"   l={l}: c={c:.6g}   c/[pi^2 l(l+1)(l+2)/2] = {c/(pi**2*l*(l+1)*(l+2)/2):.6f}")
print("\nDirichlet endpoint r=0 (FLT tunneling saddle):")
for l in (2,3,5):
    y1,v1,c = solve_mode(0.0, qf, l)
    print(f"   l={l}: c={c:.6g}   c/[pi^2 l(l+1)(l+2)/2] = {c/(pi**2*l*(l+1)*(l+2)/2):.6f}")

print("\nlarge-qf check (HH side, qf=1000) vs -pi^2 l(l+1)(l+2)/2:")
for l in (2,3):
    y1,v1,c = solve_mode(1.3, 1000.0, l)
    print(f"   l={l}: c/[pi^2 l(l+1)(l+2)/2] = {c/(pi**2*l*(l+1)*(l+2)/2):.6f}")

print("\nantisymmetry c(1-r) = -c(r) (l=3, qf=10):")
for r in (0.2, 0.35):
    _,_,ca = solve_mode(r, 10.0, 3); _,_,cb = solve_mode(1-r, 10.0, 3)
    print(f"   r={r}: c={ca:.8g}   c(1-r)={cb:.8g}   sum={ca+cb:.2e}")

# independent cross-check with mpmath odefun
import mpmath as mp
def mp_check(r, qf, l):
    mp.mp.dps = 25
    s = mp.sqrt(qf-1); Nb = s + 1j*(1-2*r); B = -2j*(1-2*r)*Nb; C = 4*r*(1-r)
    q = lambda t: Nb**2*t**2 + B*t + C
    qp = lambda t: 2*Nb**2*t + B
    lam = Nb**2*l*(l+2)
    f = mp.odefun(lambda t, Y: [Y[1], -(2*q(t)*qp(t)*Y[1] + lam*Y[0])/q(t)**2],
                  0, [mp.mpc(0), mp.mpc(1)], tol=1e-18)
    y1, v1 = f(1)
    return complex(1j*mp.pi**2*qf**2*v1/(Nb*y1)).real
print("\nmpmath odefun cross-check (r=0.3, l=2, qf=10):")
_,_,c_np = solve_mode(0.3, 10.0, 2)
print(f"   numpy RK4: {c_np:.10g}   mpmath: {mp_check(0.3,10.0,2):.10g}")

# ---- sweep ----
res = []
grid = [0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.98,0.995,1.05,1.2,1.5]
for r in grid:
    row = dict(r=r)
    for l in (2,3,5,10):
        y1,v1,c = solve_mode(r, 10.0, l)
        row[f'c{l}'] = c; row[f'absy{l}'] = abs(y1)
    res.append(row)
    print({k:(round(v,4) if isinstance(v,float) else v) for k,v in row.items()})
json.dump(res, open('data/pert_sweep.json','w'))

print("\nGY scaling as r->1- : |y(1)| vs eps=4r(1-r)  (expect power law):")
for l in (2,3,5):
    vals = []
    for dr in (0.02, 0.005, 0.00125):
        r = 1-dr; y1,_,_ = solve_mode(r, 10.0, l, K=20000)
        vals.append((4*r*(1-r), abs(y1)))
    p1 = np.log(vals[1][1]/vals[0][1])/np.log(vals[1][0]/vals[0][0])
    p2 = np.log(vals[2][1]/vals[1][1])/np.log(vals[2][0]/vals[1][0])
    print(f"   l={l}: local exponents {p1:.4f}, {p2:.4f}   (candidates: -l/2={-l/2}, others)")
