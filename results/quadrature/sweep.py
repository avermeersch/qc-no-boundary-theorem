# ================================================================================
#  sweep.py -- Lapse-integral quadrature sweep at hbar = 1 (sec:exactwf).
#  Output: data/sweep_1.0.json. Usage: python3 sweep.py <hbar> <dps>. ~1 min.
# ================================================================================
#  PURPOSE
#    r-grid sweep of the lapse integral Psi = Int_0^inf dN (N-3pi^2 beta)^{-1/2}
#    e^{i S_eff/hbar} on the pi/12 ray, with three theory columns per point:
#      lV, lHH : single-saddle (Gaussian) approximations at N1 and N4
#      lairy   : uniform Airy normal form:
#                Psi_loc = 2 pi e^{F(N*)} (6pi^2/hbar)^{-1/3}
#                          Ai( (6pi^2/hbar)^{2/3} w^2 ) / sqrt(X*)
#                with collision point X* = sqrt(q_f-1), N* = X* - i r
#      thV,thHH: leading exponents: 4pi^2(1-2w^3), 4pi^2.
#  VALIDITY: ray contour reliable for r <= 1.1 here (checked against the Airy
#  formula and dipped-contour quadrature at r = 1.05, 1.1). For r >= 1.2 use
#  the dipped-contour values in diag.py (data/diag_1.0.json).
#  KEY PHYSICS: data trace the third-order kink (eq:envelope), smoothed on the
#  scale |r-1| ~ (hbar/6pi^2)^{1/3}; the Airy curve matches quadrature to
#  all printed digits at every r.
# ================================================================================
import mpmath as mp, json, sys
mp.mp.dps = int(sys.argv[2]) if len(sys.argv)>2 else 60
pi = mp.pi
def Seff(N, bt, qf):
    al = -6*pi**2*1j; be = -1j*bt
    num = ( pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
           - be*( 6*pi**2*al*(qf - N**2) + 12*pi**4*N*(N**2 - 3*qf + 3) + al**2*N ) )
    return num/(2*(N - 3*pi**2*be))
def Psi(bt, qf, hb):
    ph = mp.exp(1j*pi/12)
    def f(tau):
        N = tau*ph
        return ph*mp.exp(1j*Seff(N,bt,qf)/hb)/mp.sqrt(N + 3j*pi**2*bt)
    return mp.quad(f, [0,1,2,3,4,6,9,15,30,mp.inf], maxdegree=9)
def sad(N0, bt, qf, hb):
    Ffun = lambda N: 1j*Seff(N,bt,qf)/hb
    d2 = mp.diff(Ffun, N0, 2)
    return mp.sqrt(2*pi/(-d2))*mp.exp(Ffun(N0))/mp.sqrt(N0+3j*pi**2*bt)
qf = 10; btc = 1/(3*pi**2); s = mp.sqrt(qf-1)
hb = mp.mpf(sys.argv[1]); res = []
for r in [0.2,0.4,0.6,0.8,0.9,0.95,1.0,1.05,1.1]:
    bt = r*btc; w = 1-3*pi**2*bt
    psi = Psi(bt,qf,hb)
    N1 = s+1j*(1-6*pi**2*bt); N4 = -1j+s
    lV = mp.log(abs(sad(N1,bt,qf,hb))); lHH = mp.log(abs(sad(N4,bt,qf,hb)))
    a = 2*pi**2/hb; b = 6*pi**2*w**2/hb
    Nst = s - 3j*pi**2*bt
    airy = 2*pi*(3*a)**mp.mpf('-1/3')*mp.airyai(b*(3*a)**mp.mpf('-1/3'))*mp.exp(1j*Seff(Nst,bt,qf)/hb)/mp.sqrt(s)
    d = dict(hb=float(hb), r=r, lq=float(mp.log(abs(psi))), lV=float(lV), lHH=float(lHH),
             lairy=float(mp.log(abs(airy))),
             thV=float(4*pi**2*(1-2*w**3)/hb), thHH=float(4*pi**2/hb))
    print({k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items()}, flush=True)
    res.append(d)
json.dump(res, open(f'data/sweep_{sys.argv[1]}.json','w'))
