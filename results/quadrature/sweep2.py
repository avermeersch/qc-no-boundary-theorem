# ================================================================================
#  sweep2.py -- Hybrid-contour quadrature sweep at hbar = 0.3 (sec:exactwf).
#  Output: data/sweep2_<hbar>.json. Usage: python3 sweep2.py <hbar> <dps> <r-list>.
# ================================================================================
#  Same observables as sweep.py but with a hybrid contour: pi/12 ray for r <= 1,
#  dipped-through-the-saddle path for r > 1 (see diag.py notes for legality).
#  Note: at hbar = 0.3 the ray branch fails for r = 0.8, 0.9, 1.0; those
#  widths are evaluated on a dipped contour in fix3.py (data/fix3.json).
#  Pass only widths outside {0.8, 0.9, 1.0} in <r-list>.
# ================================================================================
import mpmath as mp, json, sys
pi = mp.pi
def Seff(N, bt, qf):
    al = -6*pi**2*1j; be = -1j*bt
    num = ( pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
           - be*( 6*pi**2*al*(qf - N**2) + 12*pi**4*N*(N**2 - 3*qf + 3) + al**2*N ) )
    return num/(2*(N - 3*pi**2*be))
def Psi(r, qf, hb):
    bt = r/(3*pi**2)
    def f(N): return mp.exp(1j*Seff(N,bt,qf)/hb)/mp.sqrt(N + 1j*r)
    ph = mp.exp(1j*pi/12)
    if r <= 1.0:   # ray path (V saddle in upper half plane, no deep cancellation)
        return mp.quad(lambda t: ph*f(t*ph), [0,1,2,3,4,6,9,15,30,mp.inf], maxdegree=9)
    dep = min(1.3, 0.9*r)
    path = [0, mp.mpc(0.7,-dep), mp.mpc(3,-1), mp.mpc(5,-0.6), mp.mpc(8,0)]
    v = mp.quad(f, path, maxdegree=9)
    v += mp.quad(lambda t: ph*f(t*ph), [8/mp.cos(pi/12), 20, 50, mp.inf], maxdegree=8)
    return v
qf=10; hb=mp.mpf(sys.argv[1]); mp.mp.dps=int(sys.argv[2]); res=[]
for r in [float(x) for x in sys.argv[3].split(',')]:
    bt = r/(3*pi**2); w = 1-r
    psi = Psi(r,qf,hb)
    a = 2*pi**2/hb; b = 6*pi**2*mp.mpf(w)**2/hb
    Nst = mp.sqrt(qf-1) - 1j*r
    airy = 2*pi*(3*a)**mp.mpf('-1/3')*mp.airyai(b*(3*a)**mp.mpf('-1/3'))*mp.exp(1j*Seff(Nst,bt,qf)/hb)/mp.sqrt(mp.sqrt(qf-1))
    d = dict(hb=float(hb), r=r, lq=float(mp.log(abs(psi))), lairy=float(mp.log(abs(airy))),
             thV=float(4*pi**2*(1-2*mp.mpf(w)**3)/hb), thHH=float(4*pi**2/hb))
    print({k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items()}, flush=True)
    res.append(d)
json.dump(res, open(f'data/sweep2_{sys.argv[1]}.json','w'))
