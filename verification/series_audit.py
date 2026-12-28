# Independent verification of borel.py series_coeffs (mpmath).
# Independent parts: (A) exp built as PRODUCT of single-vertex exponentials
#   prod_k exp(g_k s^{k-2} xi^k)  -- NOT their sum_m A^m/m! eps-grading;
#   (B) own Gaussian-moment integration.  Taylor coeffs via mp.taylor, but g2,g3,g4
#   cross-checked against SYMPY exact derivatives (low order, fast).
import mpmath as mp, sympy as sp, os
from collections import defaultdict
mp.mp.dps = 50
pi = mp.pi
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (parent of verification/)
src = open(os.path.join(_root, 'results', 'resurgence', 'borel.py')).read()
exec(src.split('\nqf = 10')[0])          # their Seff, series_coeffs (reference)

def sympy_lowcheck(N0, bt, qf):
    """Exact g_2,g_3,g_4 via sympy, to validate the Taylor primitive."""
    PI = sp.pi; d = sp.symbols('d')
    N0s = sp.N(complex(N0).real,50)+sp.I*sp.N(complex(N0).imag,50)
    bts = sp.N(float(bt),50); qfs = sp.Integer(qf); al=-6*PI**2*sp.I; be=-sp.I*bts
    def Se(N):
        num=(PI**2*(N**4-6*N**2*(qfs-2)-3*qfs**2)-be*(6*PI**2*al*(qfs-N**2)+12*PI**4*N*(N**2-3*qfs+3)+al**2*N))
        return num/(2*(N-3*PI**2*be))
    f = sp.I*(Se(N0s+d)-Se(N0s))
    out={}
    for k in (2,3,4):
        c = sp.series(f, d, 0, k+1).removeO().coeff(d,k)
        out[k]=complex(sp.N(c,40))
    return out

def my_coeffs(N0, bt, qf, NMAX):
    K = 2*NMAX+2
    g = mp.taylor(lambda d: 1j*Seff(N0+d, bt, qf), 0, K)
    p = mp.taylor(lambda d: 1/mp.sqrt(N0 + 3j*pi**2*bt + d), 0, K)
    sig = -g[2]; Smax = 2*NMAX
    def mul(S, fac):
        R = defaultdict(mp.mpc)
        for (a,b),c in S.items():
            for (a2,b2),c2 in fac.items():
                if a+a2 <= Smax: R[(a+a2,b+b2)] += c*c2
        return R
    S = defaultdict(mp.mpc); S[(0,0)] = mp.mpc(1)
    for k in range(3, K+1):                    # PRODUCT of single-vertex exponentials
        e = k-2
        if e > Smax: break
        fac = {}; m = 0
        while m*e <= Smax:
            fac[(m*e, m*k)] = g[k]**m/mp.factorial(m); m += 1
        S = mul(S, fac)
    S = mul(S, {(j,j): p[j] for j in range(Smax+1)})
    cn=[]
    for n in range(NMAX+1):
        tot = mp.mpc(0)
        for (a,b),c in S.items():
            if a != 2*n or b % 2: continue
            m = b//2
            tot += c*mp.gamma(m+mp.mpf(1)/2)*sig**(-(m+mp.mpf(1)/2))
        cn.append(tot)
    return cn

qf = 10; btc = 1/(3*pi**2); s = mp.sqrt(qf-1); NMAX = 15
_res = []        # (r, which, gcheck, maxrel, D_theirs, D_mine, predicted t0)
for r, which in [(0.8,'V'), (1.2,'HH'), (0.5,'V'), (1.5,'HH')]:
    bt = r*btc
    N0 = s + 1j*(1-6*pi**2*bt) if which=='V' else (-1j+s)
    lc = sympy_lowcheck(N0, bt, qf)
    gtay = mp.taylor(lambda d: 1j*Seff(N0+d, bt, qf), 0, 4)
    gcheck = float(max(abs(complex(gtay[k])-lc[k])/abs(lc[k]) for k in (2,3,4)))
    theirs = series_coeffs(mp.mpc(N0), bt, qf, NMAX)
    mine   = my_coeffs(N0, bt, qf, NMAX)
    maxrel = float(max(abs(mine[n]-theirs[n])/abs(theirs[n]) for n in range(NMAX+1)))
    w = 1-r
    # prefactor is the numerator index (NMAX-1), not NMAX -- see the note in
    # final_battery.py; the earlier NMAX inflated |t0| by exactly 15/14.
    Dt = complex((NMAX-1)*theirs[NMAX-1]/theirs[NMAX])
    Dm = complex((NMAX-1)*mine[NMAX-1]/mine[NMAX])
    _pred = float(-8*pi**2*abs(w)**3)
    _res.append((r, which, gcheck, maxrel, Dt, Dm, _pred))
    print(f"r={r} ({which}): Taylor g2..g4 sympy-vs-mp rel={gcheck:.1e} | "
          f"c_n mine-vs-theirs max rel (c0..c{NMAX})={maxrel:.2e}")
    print(f"          ratio test: D_theirs={Dt.real:.5f}  D_mine={Dm.real:.5f}  pred -8pi^2|w|^3={_pred:.5f}")


# ---------------------------------------------------------------- ASSERTIONS
#
# WHAT WAS WRONG HERE.  This block defined its OWN copy of the closed form,
#     def _t0(x): return -8*pi**2*abs(1-x)**3
# and asserted properties of that function -- negativity, symmetry about r=1,
# cubic collapse -- all of which are algebraic facts about |1-r|^3 and hold
# whatever the script computed.  Nothing referenced gcheck, maxrel, D_theirs,
# D_mine, the coefficient arrays, or Seff.  The file's entire purpose is to
# re-derive borel.py's coefficients INDEPENDENTLY and confirm agreement; that
# agreement was computed into `maxrel`, printed, and discarded.  AST mutation
# testing scored it 3/5, with both survivors being mutations to Seff itself --
# i.e. the effective action could be wrong and this audit would still pass.

assert len(_res) == 4, 'audit did not run at all four sampled r'

for _r, _which, _gcheck, _maxrel, _Dt, _Dm, _pred in _res:
    # (1) The Taylor primitive agrees with exact sympy derivatives of Seff.
    #     This is what ties the whole computation to the action.
    assert _gcheck < 1e-13, \
        f'mp.taylor g2..g4 disagrees with sympy at r={_r}: rel {_gcheck}'
    # (2) THE HEADLINE: the independent re-implementation reproduces
    #     borel.py's coefficients.  Two different expansions of the same
    #     integrand (product-of-vertices vs eps-graded sum) to 15th order.
    assert _maxrel < 1e-40, \
        f'independent coefficients disagree with borel.py at r={_r}: {_maxrel}'
    # (3) Both implementations give the same ratio test.
    assert abs(_Dt - _Dm)/abs(_Dt) < 1e-30, \
        f'ratio tests differ between implementations at r={_r}'
    # (4) The measured singularity is on the negative axis, at the exact law.
    #     With the prefactor fixed the agreement is ~1e-3 even at this order.
    # '< 0' alone survives being loosened to '< 1', because the value check
    # below is what pins it; bound it away from zero so this line bites too.
    assert _Dt.real < -1e-2, f'ratio test not on the negative axis at r={_r}'
    assert abs(_Dt.real - _pred)/abs(_pred) < 5e-3, \
        f'ratio test {_Dt.real} not within 0.5% of {_pred} at r={_r}'

# (5) Symmetry about the caustic, from the MEASURED values rather than from
#     the closed form: r and 2-r must give the same ratio test.
_by_r = {_r: _Dt for (_r, _w, _g, _m, _Dt, _Dm, _p) in _res}
for _a, _b in [(0.8, 1.2), (0.5, 1.5)]:
    assert abs(_by_r[_a] - _by_r[_b])/abs(_by_r[_a]) < 1e-20, \
        f'measured ratio test not symmetric about r=1 between {_a} and {_b}'

# (6) Whatever finite-order residual remains is common to every sampled r, so
#     it is a property of the ratio test at this order and not an r-dependent
#     error in the law.  (This check is what exposed the prefactor bug: the
#     "common factor" it found was 1.07072 = 15/14, far too clean to be a
#     genuine asymptotic correction.  It is now ~1.0002.)
#     Measured spread is ~3e-9 across r in {0.5, 0.8, 1.2, 1.5}: the factor is
#     common to nine significant figures.  The residual is not zero because the
#     saddle positions are evaluated numerically, so the tolerance is set an
#     order of magnitude above the observed spread rather than at machine zero.
_ratios = [_Dt.real/_pred for (_r, _w, _g, _m, _Dt, _Dm, _pred) in _res]
assert max(_ratios) - min(_ratios) < 1e-7, \
    f'finite-order correction is not r-independent: {_ratios}'
assert 0.99 < _ratios[0] < 1.01, \
    f'finite-order residual outside the expected range: {_ratios[0]}'

print('\nASSERTIONS PASSED: Taylor primitive matches exact sympy derivatives of Seff;')
print(f'  independent re-derivation reproduces borel.py to < 1e-40 at all four r;')
print('  both implementations agree on the ratio test; measured t0 negative, within')
print('  0.5% of -8pi^2|1-r|^3, symmetric about r=1, with an r-INDEPENDENT')
print(f'  finite-order residual of {_ratios[0]:.5f} at NMAX={NMAX}.')
