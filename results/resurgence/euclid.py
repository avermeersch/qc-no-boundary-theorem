# ================================================================================
#  euclid.py -- Euclidean-regime (q_f = 0.5 < 1) saddle weights and Borel series.
#  Output: data/euclid_series.json. Run time: ~1 min.
# ================================================================================
#  PURPOSE  (Euclidean regime: q_f = 0.5 < 1, i.e. final size inside the throat)
#    1. Locates the four saddles (all on the imaginary N-axis) and verifies the
#       exact weight formula:
#         hbar Re F(c1,c2) = 4 pi^2 [ 1 - w^3 - c1 f^3 - c2 |w|^3 ],
#       f = sqrt(1-q_f). All Im F = 0 exactly: QUADRUPLE Stokes degeneracy
#       (Honda et al.'s region-(iii) situation at generic betatilde).
#    2. Generates the 30-order series around the DEEP dominant saddle
#       (c1 = c2 = -1, the growing WdW branch): ratio test shows the Borel
#       singularity at +8 pi^2 |w|^3 on the POSITIVE axis, with fixed-phase
#       (non-alternating) coefficients -> NON-Borel-summable: the Honda
#       structure, with betatilde-dependent instanton action.
#    3. Also stores 6 orders around the collision partner (c1=-1, c2=+1),
#       used by euclid2.py to normalize the discontinuity.
#  KEY NUMBERS (r=0.6): weights*hbar = 20.467, 25.521, 48.383, 53.436;
#    gap(dominant, partner) = 5.053237 = 8 pi^2 (0.4)^3; ratio test 5.0524-5.0526.
#  !! FRAGILITY WARNING: euclid2/4/5/6.py re-use the function
#     definitions of this file (and pert.py) by exec()'ing everything ABOVE the
#     first line that assigns qf. Do not move/duplicate that assignment line or
#     define qf earlier in the file.
# ================================================================================
import mpmath as mp, json
mp.mp.dps = 50
pi = mp.pi

def Seff(N, bt, qf):
    al = -6*pi**2*1j; be = -1j*bt
    num = ( pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
           - be*( 6*pi**2*al*(qf - N**2) + 12*pi**4*N*(N**2 - 3*qf + 3) + al**2*N ) )
    return num/(2*(N - 3*pi**2*be))

def series_coeffs(N0, bt, qf, NMAX):
    from collections import defaultdict
    K = 2*NMAX + 6
    g = mp.taylor(lambda d: 1j*Seff(N0+d, bt, qf), 0, K)
    p = mp.taylor(lambda d: 1/mp.sqrt(N0 + 3j*pi**2*bt + d), 0, K)
    sig = -g[2]
    EMAX = 2*NMAX
    A = [defaultdict(mp.mpc) for _ in range(EMAX+1)]
    for k in range(3, K+1):
        e = k-2
        if e <= EMAX: A[e][k] = g[k]
    T = [defaultdict(mp.mpc) for _ in range(EMAX+1)]; T[0][0] = mp.mpc(1)
    cur = [defaultdict(mp.mpc) for _ in range(EMAX+1)]; cur[0][0] = mp.mpc(1)
    fact = mp.mpf(1)
    for m in range(1, EMAX+1):
        nxt = [defaultdict(mp.mpc) for _ in range(EMAX+1)]
        for e1 in range(EMAX+1):
            if not cur[e1]: continue
            for e2 in range(1, EMAX+1-e1):
                if not A[e2]: continue
                for x1,c1 in cur[e1].items():
                    for x2,c2 in A[e2].items():
                        nxt[e1+e2][x1+x2] += c1*c2
        cur = nxt; fact *= m
        for e in range(EMAX+1):
            for x,c in cur[e].items(): T[e][x] += c/fact
        if all(not cur[e] for e in range(EMAX+1)): break
    T2 = [defaultdict(mp.mpc) for _ in range(EMAX+1)]
    for e1 in range(EMAX+1):
        for j in range(0, EMAX+1-e1):
            if p[j] == 0: continue
            for x,c in T[e1].items(): T2[e1+j][x+j] += c*p[j]
    cn = []
    for n in range(NMAX+1):
        tot = mp.mpc(0)
        for x,c in T2[2*n].items():
            if x % 2: continue
            m = x//2
            tot += c*mp.gamma(m+mp.mpf(1)/2)*sig**(-(m+mp.mpf(1)/2))
        cn.append(tot)
    return cn

qf = mp.mpf('0.5'); results = {}
for r in [mp.mpf('0.6'), mp.mpf('1.3')]:
    bt = r/(3*pi**2); w = 1-r; aw = abs(w)
    f = mp.sqrt(1-qf)
    A = 1 - w**2
    # saddles in X (roots of quartic), then N = X - i r
    Xs = mp.polyroots([1, 0, -2*(qf+A-2), 0, (qf-A)**2])
    Ns = sorted([x - 1j*r for x in Xs], key=lambda z: -mp.im(z))
    Fs = [1j*Seff(N,bt,qf)/1 for N in Ns]   # hbar=1 units for F*hb
    print(f"\n=== qf={float(qf)}, r={float(r)} (w={float(w)}) ===")
    for N,Fv in zip(Ns,Fs):
        print(f"  N = {complex(N):.6g}   ReF*hb = {float(mp.re(Fv)):.6f}   ImF*hb = {float(mp.im(Fv)):.3e}")
    print(f"  predicted weights (4pi^2)[1-w^3 -c1 f^3 -c2 |w|^3]:",
          [round(float(4*pi**2*(1-w**3 - c1*f**3 - c2*aw**3)),6) for c1 in (1,-1) for c2 in (1,-1)])
    # dominant saddle = max ReF; partner = same c1, opposite c2 (gap 8pi^2|w|^3)
    idom = max(range(4), key=lambda i: mp.re(Fs[i]))
    gaps = [mp.re(Fs[idom])-mp.re(Fs[i]) for i in range(4)]
    ipar = min((i for i in range(4) if i!=idom), key=lambda i: abs(gaps[i]))
    print(f"  dominant: N={complex(Ns[idom]):.4g}; partner: N={complex(Ns[ipar]):.4g}; gap={float(gaps[ipar]):.6f} vs 8pi^2|w|^3={float(8*pi**2*aw**3):.6f}")
    cn  = series_coeffs(Ns[idom], bt, qf, 30)
    cnp = series_coeffs(Ns[ipar], bt, qf, 6)
    Ds = [complex(n*cn[n]/cn[n+1]) for n in (20, 25, 29)]
    print(f"  Borel sing. (ratio test n=20,25,29): {[f'{d.real:.5f}{d.imag:+.1e}i' for d in Ds]}")
    print(f"  first coeff signs: {[float(mp.re(c)/abs(c)) for c in cn[:8]]}")
    results[float(r)] = dict(Ns=[[float(mp.re(N)),float(mp.im(N))] for N in Ns], idom=idom, ipar=ipar,
        gap=float(gaps[ipar]), cn=[[float(mp.re(c)),float(mp.im(c))] for c in cn],
        cnp=[[float(mp.re(c)),float(mp.im(c))] for c in cnp],
        Fdom=[float(mp.re(Fs[idom])),float(mp.im(Fs[idom]))], Fpar=[float(mp.re(Fs[ipar])),float(mp.im(Fs[ipar]))])
json.dump(results, open('data/euclid_series.json','w'))
