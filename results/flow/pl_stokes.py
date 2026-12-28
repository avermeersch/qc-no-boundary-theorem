# ================================================================================
#  pl_stokes.py -- Robustness of Picard-Lefschetz intersection numbers and
#  Stokes-line connections at theta = 0 (sec:saddles).
#  Requires pl_flow.py. Run time: ~1 min.
# ================================================================================
#  (a) ROBUSTNESS: recomputes intersection numbers at theta = +-0.02 and with
#      saddle-offset delta = 1e-5 (vs 1e-4) at representative r.
#  (b) STOKES CONNECTIONS at theta = 0: the DESCENT flow from the dominant
#      member of each Stokes pair terminates AT its collision partner
#      (min distance -> 0, |F'| -> 0 there); at theta = +-0.05 the same
#      descent path detaches and escapes -- the flow-level mechanism behind
#      the Stokes multiplier jump across theta = 0.
#      Lorentzian r=0.7 pair: dominant N4(HH) -> partner N1(V).
#      Euclidean  r=0.6 deep pair: dominant N3 = -i(1+f) -> partner
#      N2 = i(1-2r) - i f  (the (c1,c2)=(-1,+1) saddle).
# ================================================================================
import os
import numpy as np, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pl_flow.py')).read()
exec(src.split('results = {}')[0])   # SP, ascend, intersections

print("(a) robustness of intersection numbers:")
for r, qf, ctr in [(0.7,10.0,'halfline'), (1.2,10.0,'halfline'), (0.6,0.5,'line')]:
    for th in (+0.02, -0.02):
        res = intersections(r, qf, th, ctr)
        print(f"   r={r} qf={qf} th={th:+.2f}: " + " ".join(f"{k}:{v['n']}" for k,v in res.items()))
    res = intersections(r, qf, +0.05, ctr, delta=1e-5)
    print(f"   r={r} qf={qf} delta=1e-5:   " + " ".join(f"{k}:{v['n']}" for k,v in res.items()))

def descend_track(r, qf, theta, i_from, i_to, smax=60.):
    bt = r/(3*pi**2)
    S, Sp, Npole = SP(bt, qf)
    hb = np.exp(1j*theta)
    Fp = lambda N: 1j*Sp(N)/hb
    s0 = np.sqrt(qf-1+0j)
    saddles = [ s0+1j*(1-2*r), -s0+1j*(1-2*r), -1j-s0, -1j+s0 ]
    Ns, Nt = saddles[i_from], saddles[i_to]
    eps = 1e-6; F2 = (Fp(Ns+eps)-Fp(Ns-eps))/(2*eps)
    phi = -np.angle(F2)/2 + pi/2          # descent directions
    best = 1e9; fate = 'maxlen'
    for sgn in (+1,-1):
        N = Ns + sgn*1e-4*np.exp(1j*phi); s = 0.; mind = abs(N-Nt)
        while s < smax:
            g = Fp(N)
            if abs(g) < 1e-7:
                d = [abs(N-x) for x in saddles]
                fate = f"captured by saddle#{int(np.argmin(d))}"; mind = min(mind, abs(N-Nt)); break
            ds = 0.01*max(1., abs(N))
            dp = abs(N-Npole)
            if dp < 0.6: ds = min(ds, 0.08*dp+1e-3)
            v = lambda z: -np.conj(Fp(z))/abs(Fp(z))
            k1=v(N); k2=v(N+ds/2*k1); k3=v(N+ds/2*k2); k4=v(N+ds*k3)
            N = N + ds/6*(k1+2*k2+2*k3+k4); s += ds
            mind = min(mind, abs(N-Nt))
            if abs(N) > 40: fate = f"escape@{np.angle(N):+.2f}"; break
            if abs(N-Npole) < 0.02: fate = "pole"; break
        best = min(best, mind)
        if 'captured' in fate: break
    return fate, best

print("\n(b) Stokes connections (descent from dominant pair member):")
for lbl, r, qf, i_f, i_t in [("Lorentzian r=0.7: N4(HH,dom) -> N1(V)", 0.7, 10.0, 3, 0),
                              ("Euclidean  r=0.6: N3(deep dom) -> N2(deep partner)", 0.6, 0.5, 2, 1)]:
    print(f"   {lbl}")
    for th in (0.0, +0.05, -0.05):
        fate, mind = descend_track(r, qf, th, i_f, i_t)
        print(f"      theta={th:+.2f}: fate={fate:<22} min dist to partner = {mind:.2e}")

print("\n(c) connection test: min-dist vs start offset delta (theta=0: -> 0; theta!=0: saturates):")
def descend_track_d(r, qf, theta, i_from, i_to, delta, smax=60.):
    bt = r/(3*pi**2)
    S, Sp, Npole = SP(bt, qf)
    hb = np.exp(1j*theta)
    Fp = lambda N: 1j*Sp(N)/hb
    s0 = np.sqrt(qf-1+0j)
    saddles = [ s0+1j*(1-2*r), -s0+1j*(1-2*r), -1j-s0, -1j+s0 ]
    Ns, Nt = saddles[i_from], saddles[i_to]
    eps = 1e-6; F2 = (Fp(Ns+eps)-Fp(Ns-eps))/(2*eps)
    phi = -np.angle(F2)/2 + pi/2
    out = []
    for sgn in (+1,-1):
        N = Ns + sgn*delta*np.exp(1j*phi); s = 0.; mind = abs(N-Nt)
        while s < smax and abs(N) < 40 and abs(N-Npole) > 0.02:
            ds = min(0.005*max(1., abs(N)), 0.3*abs(N-Nt)+1e-5)
            v = lambda z: -np.conj(Fp(z))/abs(Fp(z))
            k1=v(N); k2=v(N+ds/2*k1); k3=v(N+ds/2*k2); k4=v(N+ds*k3)
            N = N + ds/6*(k1+2*k2+2*k3+k4); s += ds
            mind = min(mind, abs(N-Nt))
        out.append(mind)
    return min(out)
for th in (0.0, 0.05):
    row = [descend_track_d(0.7, 10.0, th, 3, 0, d) for d in (1e-3, 1e-4, 1e-5, 1e-6)]
    print(f"   Lorentzian r=0.7, theta={th:+.2f}: " + "  ".join(f"{x:.2e}" for x in row))
for th in (0.0, 0.05):
    row = [descend_track_d(0.6, 0.5, th, 2, 1, d) for d in (1e-3, 1e-4, 1e-5, 1e-6)]
    print(f"   Euclidean  r=0.6, theta={th:+.2f}: " + "  ".join(f"{x:.2e}" for x in row))
