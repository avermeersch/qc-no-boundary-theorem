# ================================================================================
#  fix3.py -- Dipped-contour quadrature for r = 0.8, 0.9, 1.0 at hbar = 0.3.
#  Output: data/fix3.json. Run time: ~20 s.
# ================================================================================
#  Recomputes r = 0.8, 0.9, 1.0 at hbar = 0.3 on a contour dipped through the
#  V-type saddle at N = 3 + i(1-2r), keeping all depths above the pole at
#  N = -i r (path depth <= 0.96 r). At r = 1.0 the path passes just above the
#  degenerate (collided) saddle at 3 - i, which coincides in depth with the
#  pole -- hence the 0.96 safety factor.
#  KEY OUTPUT (= uniform Airy to all printed digits):
#    r=0.8: 127.6260   r=0.9: 129.6781   r=1.0: 130.0860
# ================================================================================
import mpmath as mp, json
pi = mp.pi
def Seff(N, bt, qf):
    al = -6*pi**2*1j; be = -1j*bt
    num = ( pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
           - be*( 6*pi**2*al*(qf - N**2) + 12*pi**4*N*(N**2 - 3*qf + 3) + al**2*N ) )
    return num/(2*(N - 3*pi**2*be))
qf=10; hb=mp.mpf('0.3'); mp.mp.dps=90; out={}
for r in [0.8, 0.9, 1.0]:
    bt = r/(3*pi**2)
    def f(N): return mp.exp(1j*Seff(N,bt,qf)/hb)/mp.sqrt(N + 1j*r)
    dsad = 2*r-1            # V saddle depth
    dmax = 0.96*r           # stay above pole
    d1 = min(dsad, dmax); d0 = min(0.85*r, d1+0.15)
    path = [0, mp.mpc(0.7,-d0), mp.mpc(3,-d1), mp.mpc(5,-0.3), mp.mpc(8,0)]
    v = mp.quad(f, path, maxdegree=9)
    ph = mp.exp(1j*pi/12)
    v += mp.quad(lambda t: ph*f(t*ph), [8/mp.cos(pi/12), 20, 50, mp.inf], maxdegree=8)
    print(f"r={r}: log|Psi|={float(mp.log(abs(v))):.4f}")
    out[str(r)] = float(mp.log(abs(v)))
json.dump(out, open('data/fix3.json','w'))
