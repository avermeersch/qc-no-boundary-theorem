# ================================================================================
#  euclid2.py -- Unit-Stokes-constant cancellation check in the Euclidean regime.
#  Requires data/euclid_series.json (run euclid.py first). Run time: ~20 s.
# ================================================================================
#  PURPOSE
#    Verify Honda et al.'s cancellation mechanism at generic betatilde:
#    the lateral-Borel discontinuity of the DEEP saddle's series equals the
#    collision partner's full contribution.
#  METHOD
#    Borel transform B(t) = sum c_{n+1} t^n / n!  (so that Laplace gives back
#    sum c_{n+1} hbar^{n+1}; c_0 added separately). Pade [14/14] of B; Laplace
#    integral along rotated rays arg t = +-0.35 (stability re-checked at
#    +-0.55 -- the branch cut on R+ is represented by a Pade pole string, and
#    the rays keep clear of it). Partner contribution J_par from its own
#    6-term truncated series times e^{-gap/hbar}.
#  KEY OUTPUT:  (S_{0+} - S_{0-}) J_dom / J_par
#    r=0.6: 1.00000 (hb=0.4), 1.00003 (0.6), 1.00030 (0.9)
#    r=1.3: 1.00041 (hb=0.4), 1.00378 (0.6), 1.03480 (0.9)
#    Residuals grow exactly like the partner-series truncation error.
#    => Stokes constant = 1: a unit jump of the partner multiplier across
#    theta=0 renders the growing-branch transseries continuous.
# ================================================================================
import mpmath as mp, json
mp.mp.dps = 40
pi = mp.pi
dat = json.load(open('data/euclid_series.json'))
_AUDIT = []   # rows recorded for the assertions at the foot of this file

def laplace_pade(cn, hb, ang, nb=29):
    """lateral Borel sum of sum c_n hb^n along ray arg t = ang; returns the series value."""
    b = [mp.mpc(*cn[n+1])/mp.factorial(n) for n in range(nb)]
    p, q = mp.pade(b, 14, 14)
    def R(t):
        return mp.polyval(p[::-1], t)/mp.polyval(q[::-1], t)
    ph = mp.exp(1j*ang)
    I = mp.quad(lambda u: ph*mp.exp(-u*ph/hb)*R(u*ph), [0, 1, 3, 6, 12, 25, 60, mp.inf], maxdegree=8)
    return mp.mpc(*cn[0]) + I/hb*hb  # c0 + (1/hb)*int e^{-t/hb} B dt ... note: int gives sum c_{n+1} hb^{n+1}
def Jtrunc(cn, hb, K=6):
    return sum(mp.mpc(*cn[n])*hb**n for n in range(min(K,len(cn))))

for rkey in ['0.6','1.3']:
    d = dat[rkey]
    gap = mp.mpf(d['gap'])
    print(f"\n=== r={rkey}: gap={float(gap):.6f} ===")
    for hbf in ['0.4','0.6','0.9']:
        hb = mp.mpf(hbf)
        Sp = laplace_pade(d['cn'], hb, +mp.mpf('0.35'))
        Sm = laplace_pade(d['cn'], hb, -mp.mpf('0.35'))
        Sp2 = laplace_pade(d['cn'], hb, +mp.mpf('0.55'))
        Sm2 = laplace_pade(d['cn'], hb, -mp.mpf('0.55'))
        disc = Sp - Sm
        Jp = Jtrunc(d['cnp'], hb) * mp.exp(-gap/hb)   # partner contribution relative to e^{F_dom/hb}sqrt(hb)
        R = disc/Jp
        R2 = (Sp2-Sm2)/Jp
        _AUDIT.append({"r": rkey, "hb": float(hbf),
                       "ratio": float(mp.re(R)), "ratio_ray": float(mp.re(R2))})
        print(f"  hb={hbf}: disc={complex(disc):.4e}  disc/J_par = {complex(R):.5f}  (ray 0.55: {complex(R2):.5f})")


# ---------------------------------------------------------------- ASSERTIONS
# The unit Stokes constant ratio must be 1 at the quoted tolerance, and
# must not move when the Laplace ray is changed -- ray-stability is the
# internal error estimate, so a ratio that drifts with the ray is not a
# measurement of anything.
_vals = [v for v in _AUDIT if abs(v['hb'] - 0.4) < 1e-12]
assert _vals, 'no hbar=0.4 row recorded for the Stokes-constant check'
for _v in _vals:
    assert abs(_v['ratio'] - 1.0) < 1e-3, \
        'Stokes constant != 1 at hbar=0.4, r=%s: %.6f' % (_v['r'], _v['ratio'])
    assert abs(_v['ratio'] - _v['ratio_ray']) < 1e-6, \
        'ratio moves with the Laplace ray at r=%s: %.6f vs %.6f' % (
            _v['r'], _v['ratio'], _v['ratio_ray'])
# the deviation from 1 must shrink as hbar does (it is an O(hbar) effect)
_by_r = {}
for _v in _AUDIT:
    _by_r.setdefault(_v['r'], []).append((_v['hb'], abs(_v['ratio'] - 1.0)))
for _r, _lst in _by_r.items():
    _lst.sort()
    assert _lst[0][1] <= _lst[-1][1], \
        'deviation from unity does not shrink with hbar at r=%s' % _r
print("\nASSERTIONS PASSED: Stokes constant = 1 to 1e-3 at hbar=0.4, ray-stable,")
print("deviation shrinking with hbar")
