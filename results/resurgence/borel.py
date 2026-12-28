# ================================================================================
#  borel.py -- 30-order hbar-expansion and Borel singularity location
#  (sec:saddles of paper/companion.tex). Output: data/borel.json. Run time: ~1 min.
# ================================================================================
#  PURPOSE
#    Generate the hbar-expansion around a chosen lapse saddle to 30th order and
#    locate the Borel singularity by ratio test:
#    the series around the CONTRIBUTING saddle has its nearest Borel singularity
#    at   t0 = -8 pi^2 |1 - r|^3   (negative real axis, both phases)
#    -> alternating, Borel-summable, no ambiguity.
#
#  METHOD (series_coeffs -- reused verbatim by euclid*.py):
#    Contribution of saddle N0:  J = e^{F(N0)} sqrt(hbar) * sum_n c_n hbar^n.
#    1. Taylor-expand g(d) = i[S_eff(N0+d) - S_eff(N0)] and the prefactor
#       p(d) = (N0 + 3 i pi^2 bt + d)^{-1/2} to order 2*NMAX+6 (mp.taylor on the
#       exact rational function -- no truncation error in the coefficients).
#    2. Rescale d = sqrt(hbar) xi. The quadratic term is hbar-free
#       (g2 xi^2, sigma = -g2); each k>=3 vertex carries hbar^{(k-2)/2}.
#    3. Exponentiate the vertex series grading by eps = sqrt(hbar) (the m-fold
#       products terminate at eps-order 2*NMAX), multiply by p(eps xi).
#    4. Integrate Gaussian moments: Int xi^{2m} e^{-sigma xi^2} dxi
#       = Gamma(m+1/2) sigma^{-(m+1/2)}  (odd moments vanish).
#       Only even eps-orders survive -> integer powers of hbar. c_0 = sqrt(pi/sigma).
#    5. Ratio test: D_n = n c_n / c_{n+1} -> t0 (Berry-Howls: nearest adjacent-
#       saddle action difference t0 = hbar[F(N_contrib) - F(N_adjacent)]).
#  KEY OUTPUT (q_f = 10): r=0.5: -9.868 (pred -9.8696); r=0.8 and 1.2: -0.6316
#  (pred -0.631655); r=1.5: -9.868. The other candidate singularities (c1 = -1
#  pair, endpoint) sit at |t| ~ 8 pi^2 (q_f-1)^{3/2} ~ 2100 -- invisible here.
#  NOTE the sign conventions: for V-contrib (r<1) D = i(S_V - S_HH) = -8pi^2 w^3
#  < 0; for HH-contrib (r>1) D = i(S_HH - S_V) = +8pi^2 w^3 < 0 (w < 0).
# ================================================================================
import mpmath as mp, json, os
mp.mp.dps = 50
pi = mp.pi

def Seff(N, bt, qf):
    al = -6*pi**2*1j; be = -1j*bt
    num = ( pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
           - be*( 6*pi**2*al*(qf - N**2) + 12*pi**4*N*(N**2 - 3*qf + 3) + al**2*N ) )
    return num/(2*(N - 3*pi**2*be))

def series_coeffs(N0, bt, qf, NMAX):
    """hbar-series c_n of the saddle contribution J = e^{F0} * sqrt(hb) * sum c_n hb^n
       around saddle N0 (up to overall n-independent normalization)."""
    K = 2*NMAX + 6
    # taylor of iS(N0+d) in d, order K  (exact rational function -> use mp.taylor)
    g = mp.taylor(lambda d: 1j*Seff(N0+d, bt, qf), 0, K)          # g[k] coeff of d^k
    p = mp.taylor(lambda d: 1/mp.sqrt(N0 + 3j*pi**2*bt + d), 0, K) # prefactor
    g2 = g[2]  # = i S''/2 ; sigma = -g2
    sig = -g2
    # build series in eps = sqrt(hb): T(xi, eps) = p(eps*xi) * exp( sum_{k>=3} g_k eps^{k-2} xi^k )
    # represent as list over eps-power -> dict xi-power -> coeff
    from collections import defaultdict
    EMAX = 2*NMAX
    T = [defaultdict(mp.mpc) for _ in range(EMAX+1)]
    T[0][0] = mp.mpc(1)
    # multiply by exp series: exp(sum_{k=3}^{K} g_k eps^{k-2} xi^k) = prod over k? cheaper: exponentiate via series of A = sum_k g_k eps^{k-2} xi^k
    # A as eps-graded dict
    A = [defaultdict(mp.mpc) for _ in range(EMAX+1)]
    for k in range(3, K+1):
        e = k-2
        if e <= EMAX: A[e][k] = g[k]
    # exp(A) = sum A^m / m!
    cur = [defaultdict(mp.mpc) for _ in range(EMAX+1)]; cur[0][0] = mp.mpc(1)  # A^0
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
            for x,c in cur[e].items():
                T[e][x] += c/fact
        if all(not cur[e] for e in range(EMAX+1)): break
    # multiply by prefactor p(eps*xi) = sum_j p_j eps^j xi^j
    T2 = [defaultdict(mp.mpc) for _ in range(EMAX+1)]
    for e1 in range(EMAX+1):
        for j in range(0, EMAX+1-e1):
            pj = p[j]
            if pj == 0: continue
            for x,c in T[e1].items():
                T2[e1+j][x+j] += c*pj
    # integrate: int xi^{2m} e^{-sig xi^2} dxi = Gamma(m+1/2) sig^{-(m+1/2)}
    cn = []
    for n in range(NMAX+1):
        e = 2*n
        tot = mp.mpc(0)
        for x,c in T2[e].items():
            if x % 2: continue
            m = x//2
            tot += c*mp.gamma(m+mp.mpf(1)/2)*sig**(-(m+mp.mpf(1)/2))
        cn.append(tot)
    return cn

qf = 10; btc = 1/(3*pi**2); s = mp.sqrt(qf-1)
out = {}
for r, which in [(0.5,'V'), (0.8,'V'), (1.2,'HH'), (1.5,'HH')]:
    bt = r*btc; w = 1-3*pi**2*bt
    N0 = s + 1j*(1-6*pi**2*bt) if which=='V' else (-1j+s)
    cn = series_coeffs(mp.mpc(N0), bt, qf, 30)
    # ratio estimate of Borel singularity D: c_{n+1}/c_n ~ n/D  =>  D_n = n * c_n / c_{n+1}
    Ds = [complex(n*cn[n]/cn[n+1]) for n in range(20, 30)]
    # predicted: D = hb*(F_contrib - F_other) = i(S_contrib - S_other) = -8 pi^2 w^3 (V) or +8pi^2 w^3?? compute directly:
    N_other = (-1j+s) if which=='V' else s + 1j*(1-6*pi**2*bt)
    Dpred = complex(1j*(Seff(mp.mpc(N0),bt,qf) - Seff(mp.mpc(N_other),bt,qf)))
    print(f"r={r} ({which}): D_est[n=24]={Ds[4]:.6g}  D_est[n=29]={Ds[-1]:.6g}  D_pred={Dpred:.6g}  (-8pi^2 w^3={float(-8*pi**2*w**3):.6g})")
    out[str(r)] = dict(D_est=[[d.real,d.imag] for d in Ds], D_pred=[Dpred.real, Dpred.imag],
                       cn_signs=[float(mp.re(c)/abs(c)) if abs(c)>0 else 0 for c in cn[:12]],
                       cn_abs=[float(abs(c)) for c in cn])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'borel.json'),'w'))
