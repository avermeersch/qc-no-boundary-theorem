# ================================================================================
#  diag.py -- Dipped-contour quadrature for r = 1.2, 1.4, 1.8 at hbar = 1
#  (sec:exactwf and app:numerics). Output: data/diag_1.0.json. Run time: ~30 s.
# ================================================================================
#  PURPOSE
#    (a) Diagnose the fixed-ray quadrature artifact: prints max Re F along the
#        pi/12 ray (162..242 for r = 1.2..1.8) vs the true answer (~38) -> a
#        fixed ray requires ~100 cancelling digits.
#    (b) Compute converged values on a dipped contour passing through the
#        HH saddle at N = 3 - i. Deformation legality: the only singularities
#        are the pole at N = -i r (with r > 1, below the saddle depth 1)
#        and the X-plane branch cut running left from the pole; the dipped path
#        crosses neither. Endpoint at N=0 is fixed.
#  KEY OUTPUT (all match the uniform-Airy formula to 4 dp):
#        r=1.2: 38.1530   r=1.4: 37.8955   r=1.8: 37.5691
# ================================================================================
#  OUTPUT FILE
#    data/diag_1.0.json -- the three corrected values, so that they can be
#    asserted against the uniform Airy law rather than only inspected by eye.
#    Schema follows the other committed result files (cf. data/sweep_1.0.json):
#    a list of rows, each carrying hb, r and lq. The artifact diagnostic maxReF
#    is recorded alongside. These rows SUPERSEDE the r >= 1.2 rows of
#    data/sweep_1.0.json, whose lq values are the fixed-ray artifact.
# ================================================================================
import json
import mpmath as mp
pi = mp.pi
def Seff(N, bt, qf):
    al = -6*pi**2*1j; be = -1j*bt
    num = ( pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
           - be*( 6*pi**2*al*(qf - N**2) + 12*pi**4*N*(N**2 - 3*qf + 3) + al**2*N ) )
    return num/(2*(N - 3*pi**2*be))
def F(N,bt,qf,hb): return 1j*Seff(N,bt,qf)/hb
qf=10; btc=1/(3*pi**2); hb=mp.mpf(1)
rows=[]

for r in [1.2, 1.4, 1.8]:
    bt = r*btc
    # max Re F along the pi/12 ray (diagnose artifact)
    mp.mp.dps=30
    mx = max(float(F(t*mp.exp(1j*pi/12),bt,qf,hb).real) for t in [0.5*k for k in range(1,61)])
    # dipped path through HH saddle N4 = 3 - i (pole at -i*r, deeper)
    mp.mp.dps=60
    dip = mp.mpf(0.98)*r  # stay above pole
    dep = min(1.3, dip)
    path = [0, mp.mpc(0.7,-dep), mp.mpc(3,-1), mp.mpc(5,-0.6), mp.mpc(8,0), 15*mp.exp(1j*pi/12), 40*mp.exp(1j*pi/12)]
    def f(N): return mp.exp(F(N,bt,qf,hb))/mp.sqrt(N + 1j*r)   # 3pi^2 bt = r
    val = mp.quad(f, path, maxdegree=9)
    # tail from 40 e^{i pi/12} to infinity along ray
    ph = mp.exp(1j*pi/12)
    tail = mp.quad(lambda t: ph*f(t*ph), [40, 80, mp.inf], maxdegree=8)
    tot = val + tail
    lq = float(mp.log(abs(tot)))
    rows.append({"hb": float(hb), "r": r, "lq": lq, "maxReF_ray": mx})
    print(f"r={r}: maxReF(ray)={mx:.2f} | dipped log|Psi|={lq:.4f}")

json.dump(rows, open('data/diag_1.0.json','w'), indent=1)
print("wrote data/diag_1.0.json")
