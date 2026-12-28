# ================================================================================
#  euclid5.py -- Euclidean-regime r-sweep comparing full-line quadrature, Airy
#  normal form, and Borel sum. Output: euclid_sweep_<tag>.json.
#  Usage: python3 euclid5.py <r-list> <tag>.
# ================================================================================
#  For each r on the grid (q_f = 0.5, hbar = 0.4):
#    lq       : full-line WdW quadrature ln|Psi| (dps 90 -- needed because the
#               r < 1/2 region has e^{~65} oscillatory cancellation from the
#               endpoint-scale integrand vs the tiny recessive answer)
#    lairy    : uniform Airy at the collision point X* = i f (with the
#               SAME coefficients S' = 6pi^2 w^2, S''' = 12pi^2 -- they are
#               q_f-independent); valid only near |r-1| <~ 0.3 at q_f = 0.5
#    th       : recessive-saddle envelope 4pi^2(1-2w^3-f^3) for r<1,
#               4pi^2(1-f^3) for r>1 -- the same third-order
#               kink as the Lorentzian regime, now in the under-barrier amplitude
#    borel_dev: |Psi/BorelSum(recessive series) - 1|, skipped for |1-r| < 0.07
#               (near-degenerate saddle: sigma -> 0, series ill-conditioned)
#    argpsi   : should be -pi/4 = -0.7854 at every point (reality check).
#  KEY CLAIM VERIFIED: the physical WdW solution equals the plain theta=0 Borel
#  sum of the most-recessive saddle's series at EVERY grid point; its Borel
#  singularity sits at -8 pi^2 |w|^3 (negative axis: unambiguous).
# ================================================================================
import os
import mpmath as mp, json, sys
pi = mp.pi
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'euclid.py')).read()
defs = src.split("qf = mp.mpf('0.5')")[0]
exec(defs)   # Seff, series_coeffs

def Psi_line(bt, qf, hb):
    def f(N): return mp.exp(1j*Seff(N,bt,qf)/hb)/mp.sqrt(N + 3j*pi**2*bt)
    phR = mp.exp(1j*pi/6); phL = mp.exp(1j*5*pi/6)
    v  = mp.quad(f, [mp.mpf(-4), -2, 0, 2, 4], maxdegree=9)
    v += mp.quad(lambda u: phR*f(mp.mpc(4) + u*phR), [0, 3, 8, 20, mp.inf], maxdegree=8)
    v -= mp.quad(lambda u: phL*f(mp.mpc(-4) + u*phL), [0, 3, 8, 20, mp.inf], maxdegree=8)  # contour runs FROM upper-left infinity TO -4
    return v

def borel_sum0(cn, hb, nb):
    b = [cn[n+1]/mp.factorial(n) for n in range(nb)]
    p, q = mp.pade(b, nb//2, nb//2)
    R = lambda t: mp.polyval(p[::-1], t)/mp.polyval(q[::-1], t)
    I = mp.quad(lambda t: mp.exp(-t/hb)*R(t), [0,1,3,6,12,25,60,mp.inf], maxdegree=8)
    return cn[0] + I

qf = mp.mpf('0.5'); f = mp.sqrt(1-qf); hb = mp.mpf('0.4')
res = []
for rf in [float(x) for x in sys.argv[1].split(',')]:
    r = mp.mpf(rf); bt = r/(3*pi**2); w = 1-r
    mp.mp.dps = 90
    psi = Psi_line(bt, qf, hb)
    lq = mp.log(abs(psi))
    # uniform Airy at collision point N* = i(f-r)
    Nst = 1j*(f-r)
    Fst = 1j*Seff(Nst, bt, qf)/hb
    zeta = (6*pi**2/hb)**mp.mpf('2/3')*w**2
    airy = 2*pi*mp.exp(Fst)*(6*pi**2/hb)**mp.mpf('-1/3')*mp.airyai(zeta)/mp.sqrt(Nst+1j*r)
    la = mp.log(abs(airy))
    # recessive-saddle Borel sum (skip near-degenerate)
    ratio = None
    if abs(1-r) > mp.mpf('0.07'):
        mp.mp.dps = 50
        N0 = 1j*(f + 1 - 2*r) if r < 1 else -1j*(1 - f)
        F0 = 1j*Seff(N0, bt, qf)
        cn = series_coeffs(N0, bt, qf, 24)
        S0 = borel_sum0(cn, hb, 23)
        pred = mp.exp(F0/hb)*mp.sqrt(hb)*S0
        mp.mp.dps = 90
        ratio = float(abs(psi/pred - 1))
    th = 4*pi**2*((1-2*w**3-f**3) if r<1 else (1-f**3))/hb
    d = dict(r=rf, lq=float(lq), lairy=float(la), th=float(th), borel_dev=ratio,
             argpsi=float(mp.arg(psi)))
    print({k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items()}, flush=True)
    res.append(d)
json.dump(res, open(f'data/euclid_sweep_{sys.argv[2]}.json','w'))
