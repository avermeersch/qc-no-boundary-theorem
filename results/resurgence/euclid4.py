# ================================================================================
#  euclid4.py -- Full-line Wheeler-DeWitt quadrature vs. recessive Borel sum in
#  the Euclidean regime (q_f = 0.5). Requires euclid.py. Run time: ~2 min.
# ================================================================================
#  PURPOSE
#    Establish that the full-line (WdW) wave function in the Euclidean regime
#    equals the PLAIN theta = 0 Borel sum of the series around the MOST
#    RECESSIVE saddle -- i.e. the physical solution is unambiguous:
#        Psi_line / [ e^{F_sigma/hbar} sqrt(hbar) S_0(sum c_n hbar^n) ] - 1
#            =  ~3e-29 (r=0.6, hb=0.4),  ~5e-26 (0.6),
#               ~3e-23 (r=1.3, hb=0.4),  ~9e-21 (0.6).
#    Recessive saddle: N1 = i(f + 1 - 2r) (Vilenkin-type) for r < 1;
#                      N4 = -i(1 - f)     (Hartle-Hawking) for r > 1;
#    its own Borel singularity sits at -8 pi^2 |1-r|^3 (NEGATIVE axis, ratio
#    test printed below) -> summable, side-independent.
#  METHOD: series generator from euclid.py (see notes there); Borel-Pade
#    [14/14] Laplace along the positive real t-axis; WdW-line quadrature with
#    bent wings (orientation: left wing runs FROM infinity TO -4, minus sign).
# ================================================================================
import os
import mpmath as mp
pi = mp.pi
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'euclid.py')).read()
exec(src.split("qf = mp.mpf('0.5')")[0])   # Seff, series_coeffs

def Psi_line(bt, qf, hb):
    def f(N): return mp.exp(1j*Seff(N,bt,qf)/hb)/mp.sqrt(N + 3j*pi**2*bt)
    phR = mp.exp(1j*pi/6); phL = mp.exp(1j*5*pi/6)
    v  = mp.quad(f, [mp.mpf(-4), -2, 0, 2, 4], maxdegree=9)
    v += mp.quad(lambda u: phR*f(mp.mpc(4) + u*phR), [0, 3, 8, 20, mp.inf], maxdegree=8)
    v -= mp.quad(lambda u: phL*f(mp.mpc(-4) + u*phL), [0, 3, 8, 20, mp.inf], maxdegree=8)
    return v

def borel_sum0(cn, hb, nb=29):
    b = [cn[n+1]/mp.factorial(n) for n in range(nb)]
    p, q = mp.pade(b, 14, 14)
    R = lambda t: mp.polyval(p[::-1], t)/mp.polyval(q[::-1], t)
    I = mp.quad(lambda t: mp.exp(-t/hb)*R(t), [0,1,3,6,12,25,60,mp.inf], maxdegree=8)
    return cn[0] + I

qf = mp.mpf('0.5'); f = mp.sqrt(1-qf)
for r in [mp.mpf('0.6'), mp.mpf('1.3')]:
    bt = r/(3*pi**2); w = 1-r
    N0 = 1j*(f + 1 - 2*r) if r < 1 else -1j*(1 - f)
    lbl = 'N1 (Vilenkin-type)' if r < 1 else 'N4 (Hartle-Hawking)'
    mp.mp.dps = 50
    F0 = 1j*Seff(N0, bt, qf)
    cn = series_coeffs(N0, bt, qf, 30)
    Ds = [complex(n*cn[n]/cn[n+1]) for n in (24, 29)]
    print(f"r={float(r)}: recessive saddle {lbl} at N={complex(N0):.5g}, F*hb={float(mp.re(F0)):.6f}")
    print(f"   Borel sing. of ITS series (ratio test): {[f'{d.real:.5f}' for d in Ds]}  (pred {float(-8*pi**2*abs(w)**3):.5f})")
    for hbf in ['0.4','0.6']:
        hb = mp.mpf(hbf)
        S0 = borel_sum0(cn, hb)
        pred = mp.exp(F0/hb)*mp.sqrt(hb)*S0
        mp.mp.dps = 90
        psi = Psi_line(bt, qf, hb)
        mp.mp.dps = 50
        print(f"   hb={hbf}: |Psi_line/BorelSum - 1| = {float(abs(psi/pred-1)):.2e}")
