# ================================================================================
#  euclid6.py -- Sector-wide theta-rigidity and magnitude exclusion of deep
#  saddles in the Euclidean regime. Run time: ~2 min.
# ================================================================================
#  PURPOSE
#    Verify that deep-saddle multipliers on the WdW line vanish identically:
#    (a) theta-rigidity: at arg hbar = -0.15, -0.08, +0.08, +0.15 the quadrature
#        equals the LATERAL Borel sum S_theta of the recessive series to
#        1e-26 (r=0.6) and 9e-20 (r=1.3) on BOTH sides of theta = 0
#        -> no multiplier jump anywhere in the sector; by analyticity of both
#        sides in hbar, the one-saddle decomposition holds throughout.
#    (b) magnitude exclusion: all four Euclidean-regime weights are DISTINCT,
#        so pairwise cancellation between deep saddles is
#        impossible; a nonzero deep multiplier would give ln|Psi| ~ 133.6
#        (r=0.6, hbar=0.4) vs the measured 49.9 -- excluded by ~84 e-folds.
# ================================================================================
import os
import mpmath as mp, json
pi = mp.pi
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'euclid.py')).read()
exec(src.split("qf = mp.mpf('0.5')")[0])

def Psi_line(bt, qf, hb):
    def f(N): return mp.exp(1j*Seff(N,bt,qf)/hb)/mp.sqrt(N + 3j*pi**2*bt)
    phR = mp.exp(1j*pi/6); phL = mp.exp(1j*5*pi/6)
    v  = mp.quad(f, [mp.mpf(-4), -2, 0, 2, 4], maxdegree=9)
    v += mp.quad(lambda u: phR*f(mp.mpc(4) + u*phR), [0, 3, 8, 20, mp.inf], maxdegree=8)
    v -= mp.quad(lambda u: phL*f(mp.mpc(-4) + u*phL), [0, 3, 8, 20, mp.inf], maxdegree=8)  # contour runs FROM upper-left infinity TO -4
    return v

def borel_lat(cn, hb, ang, nb=23):
    b = [cn[n+1]/mp.factorial(n) for n in range(nb)]
    p, q = mp.pade(b, nb//2, nb//2)
    R = lambda t: mp.polyval(p[::-1], t)/mp.polyval(q[::-1], t)
    ph = mp.exp(1j*ang)
    I = mp.quad(lambda u: ph*mp.exp(-u*ph/hb)*R(u*ph), [0,1,3,6,12,25,60,mp.inf], maxdegree=8)
    return cn[0] + I

qf = mp.mpf('0.5'); f = mp.sqrt(1-qf)
for rf in ['0.6','1.3']:
    r = mp.mpf(rf); bt = r/(3*pi**2)
    N0 = 1j*(f + 1 - 2*r) if r < 1 else -1j*(1 - f)
    mp.mp.dps = 50
    F0 = 1j*Seff(N0, bt, qf)
    cn = series_coeffs(N0, bt, qf, 24)
    print(f"r={rf} (recessive {'V' if r<1 else 'HH'}):")
    for th in ['-0.15','-0.08','0.08','0.15']:
        t = mp.mpf(th); hb = mp.mpf('0.4')*mp.exp(1j*t)
        mp.mp.dps = 90
        psi = Psi_line(bt, qf, hb)
        mp.mp.dps = 50
        S = borel_lat(cn, hb, t)
        pred = mp.exp(F0/hb)*mp.sqrt(hb)*S
        dev = abs(psi/pred - 1)
        print(f"   theta={th}: |Psi(theta)/S_theta - 1| = {float(dev):.2e}")
    # magnitude exclusion of deep saddles
    hb = mp.mpf('0.4')
    Ws = sorted([float(mp.re(1j*Seff(N,bt,qf))) for N in
                 [1j*(f+1-2*r), -1j*(1-f), 1j*(-f+1-2*r), -1j*(1+f)]], reverse=True)
    lq = {'0.6': 49.8615, '1.3': None}
    print(f"   weights*hb (sorted): {[round(w,3) for w in Ws]};  deepest/hb = {Ws[0]/0.4:.1f} vs measured ln|Psi| ~ {float(mp.log(abs(Psi_line(bt,qf,hb)))):.1f}")
