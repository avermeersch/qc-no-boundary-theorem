# ================================================================================
#  pl_flow.py -- Picard-Lefschetz ascent cycles and intersection numbers.
#  sec:saddles of paper/companion.tex (eq:intersection) and fig:flows.
#  Output: data/pl_intersections.json. Run time: ~1-2 min.
# ================================================================================
#  METHOD
#    For the integral over contour C of e^{F(N)}, F = i S_eff(N)/hbar,
#    hbar = e^{i theta}: the multiplier of thimble J_sigma in C = sum n_s J_s
#    is the intersection number n_s = <C, K_s> with the UPWARD flow cycle
#    (anti-thimble) K_s of h = Re F. We integrate the unit-speed ascent flow
#        dN/ds = conj(F'(N)) / |F'(N)|      (dh/ds = |F'| >= 0)
#    from N_s + delta e^{i phi} along the two local ascent directions
#    phi = -arg(F'')/2 (mod pi), and count SIGNED crossings of C
#    (crossing sign = sign of dIm N; the minus-branch is traversed reversed,
#    so its crossings enter with opposite sign). |n_s| in {0,1} expected.
#    Termination: escape (|N| > Rmax), capture by the essential singularity
#    at the pole N = -i r (|N - N_pole| < tol), or capture by ANOTHER saddle
#    (|F'| < tol away from the start saddle) -- the latter can only happen on
#    a Stokes line and is reported as a Stokes connection.
#  CONTOURS
#    'halfline' : N in (0, inf)     -> count crossings with Re N > 0
#                 (Lorentzian regime, q_f = 10; CN / Green's-function contour)
#    'line'     : N in (-inf, inf)  -> count all real-axis crossings
#                 (Euclidean regime, q_f = 0.5; WdW contour)
#  CAVEATS
#    - theta = 0 sits ON a Stokes line for every real r:
#      intersection numbers are computed at theta = +-0.05 (checked +-0.02).
#    - near r = 1 the colliding pair has F'' -> 0; local directions remain
#      usable at r = 0.95/1.05 with delta = 1e-4 (checked stable vs delta).
#    - crossings exactly at the endpoint N ~ 0 do not occur for our params.
# ================================================================================
import numpy as np, json
pi = np.pi

def SP(bt, qf):
    """returns S_eff(N) and S_eff'(N) as callables (exact rational function)"""
    al = -6*pi**2*1j; be = -1j*bt; Np = 3*pi**2*be
    def P(N):  return ( pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
                       - be*(6*pi**2*al*(qf-N**2) + 12*pi**4*N*(N**2-3*qf+3) + al**2*N) )
    def Pp(N): return ( pi**2*(4*N**3 - 12*N*(qf-2))
                       - be*(-12*pi**2*al*N + 12*pi**4*(3*N**2-3*qf+3) + al**2) )
    S  = lambda N: P(N)/(2*(N-Np))
    Sp = lambda N: Pp(N)/(2*(N-Np)) - P(N)/(2*(N-Np)**2)
    return S, Sp, Np

def ascend(N0, Fp, Npole, saddles, contour, smax=250., ds0=0.02, Rmax=40., tol=1e-9):
    """unit-speed ascent from N0; returns (fate, signed crossing list)
       For a unit-speed flow the step size must track path curvature rather than
       1/|F'|; steps scale with |N| and shrink near the pole."""
    def v(z):
        g = Fp(z); return np.conj(g)/abs(g)
    N = N0; s = 0.; crossings = []
    while s < smax:
        g = Fp(N)
        if abs(g) < tol:   # stalled: at a saddle? (Stokes connection)
            d = [abs(N-Ns) for Ns in saddles]
            return (f"saddle#{int(np.argmin(d))}", crossings)
        ds = ds0*max(1., abs(N))
        dp = abs(N - Npole)
        if dp < 0.6: ds = min(ds, 0.08*dp + 1e-3)
        k1 = v(N); k2 = v(N+ds/2*k1); k3 = v(N+ds/2*k2); k4 = v(N+ds*k3)
        N2 = N + ds/6*(k1+2*k2+2*k3+k4)
        # crossing of the contour?
        if N.imag*N2.imag < 0:
            x = N.real + (N2.real-N.real)*(-N.imag)/(N2.imag-N.imag)
            ok = (x > 1e-6) if contour=='halfline' else True
            if ok: crossings.append(+1 if N2.imag > N.imag else -1)
        if abs(N2 - Npole) < 0.02: return ("pole", crossings)
        if abs(N2) > Rmax:         return (f"escape@{np.angle(N2):+.2f}", crossings)
        N = N2; s += ds
    return ("maxlen", crossings)

def intersections(r, qf, theta, contour, delta=1e-4):
    bt = r/(3*pi**2)
    S, Sp, Npole = SP(bt, qf)
    hb = np.exp(1j*theta)
    Fp = lambda N: 1j*Sp(N)/hb
    s = np.sqrt(qf-1+0j)
    saddles = [ s+1j*(1-2*r), -s+1j*(1-2*r), -1j-s, -1j+s ]   # N1,N2,N3,N4
    names = ['N1(V)','N2(V)','N3(HH)','N4(HH)']
    out = {}
    for i,(Ns,nm) in enumerate(zip(saddles,names)):
        # F'' numerically (central difference of exact F')
        eps = 1e-6
        F2 = (Fp(Ns+eps)-Fp(Ns-eps))/(2*eps)
        phi = -np.angle(F2)/2 + pi/2*0   # ascent dirs: Re[F2 e^{2i phi}] > 0 max at phi=-arg(F2)/2
        net = 0; fates = []
        for sgn in (+1,-1):
            N0 = Ns + sgn*delta*np.exp(1j*phi)
            fate, cr = ascend(N0, Fp, Npole, saddles, contour)
            fates.append(fate)
            net += sgn*sum(cr)      # minus-branch reversed orientation
        out[nm] = dict(n=abs(net), fates=fates)
    return out

results = {}
print("=== LORENTZIAN (q_f=10, half-line contour) ===")
for r in [0.3, 0.7, 0.95, 1.05, 1.2, 1.7]:
    for th in [+0.05, -0.05]:
        res = intersections(r, 10.0, th, 'halfline')
        key = f"L_r{r}_th{th:+}"
        results[key] = res
        print(f" r={r:4} th={th:+.2f}: " + "  ".join(f"{k}:|n|={v['n']}" for k,v in res.items()))
print("=== EUCLIDEAN (q_f=0.5, WdW full-line contour) ===")
for r in [0.6, 1.3]:
    for th in [+0.05, -0.05]:
        res = intersections(r, 0.5, th, 'line')
        key = f"E_r{r}_th{th:+}"
        results[key] = res
        print(f" r={r:4} th={th:+.2f}: " + "  ".join(f"{k}:|n|={v['n']}" for k,v in res.items()))
json.dump(results, open('data/pl_intersections.json','w'), indent=1)
