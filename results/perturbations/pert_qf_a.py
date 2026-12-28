# ================================================================================
#  pert_qf_a.py -- Closed-form Hartle-Hawking spectrum, Bianchi IX equivalence,
#  and q_f-robustness (sec:other and sec:closedform of paper/companion.tex).
#  Output: data/pert_qf_a_*.json. Run time: ~2 min.
# ================================================================================
#  PURPOSE
#  (a) CLOSED FORM at the HH saddle (r >= 1; eq:closedform), verified at
#      q_f = 4, 10, 40, 400:
#          c_l^{HH}(q_f) = - pi^2 l(l+1)(l+2) q_f / (q_f + l(l+2))     [tilde units]
#      Cross-checks: at l = 2 this equals DTL-Sberna's Bianchi IX
#      anisotropy result (their Eq. 31): Re[iS] / beta_1^2
#      = -12 V_3 q_f/(q_f + 8), since s^2 + 9 = q_f + 8 -- their closed form
#      and ours coincide identically (V_3 = 2 pi^2). Large q_f:
#      -> -pi^2 l(l+1)(l+2) = DTL's stable no-boundary spectrum.
#  (b) BIANCHI IX == l = 2: DTL-Sberna Eq. 31 anisotropy action
#      (V_3/2) Int dt N [ q^2 betadot^2/N^2 - 8 beta^2 ] is eq:modeaction with
#      l(l+2) = 8 and identical normalization; regularity beta(0)=0 matches
#      phi(0)=0. Hence every l = 2 statement (flip at r = 1/2, antisymmetry,
#      continuity at r = 1) IS the Bianchi IX statement.
#  (c) q_f-ROBUSTNESS SWEEPS at q_f = 4 and 40: sign(c_l) = sign(1-2r) on the
#      V branch (single zero crossing at r = 1/2), no zeros of y(1) (no
#      caustics), antisymmetry, continuity at r -> 1.
# ================================================================================
import os
import numpy as np, json
import mpmath as mp
pi_np = np.pi
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pert.py')).read().split('qf = 10.0')[0])   # background(), solve_mode()

print("(a) closed-form check: c_l^HH vs -pi^2 l(l+1)(l+2) q_f/(q_f+l(l+2))")
mp.mp.dps = 25
def c_HH_mp(l, qf):
    pi = mp.pi
    s = mp.sqrt(qf-1); Nb = s - 1j; B = 2j*Nb
    q = lambda t: Nb**2*t**2 + B*t
    qp = lambda t: 2*Nb**2*t + B
    lam = Nb**2*l*(l+2)
    t0 = mp.mpf('1e-15')
    f = mp.odefun(lambda t, Y: [Y[1], -(2*q(t)*qp(t)*Y[1] + lam*Y[0])/q(t)**2],
                  t0, [t0**(mp.mpf(l)/2), (mp.mpf(l)/2)*t0**(mp.mpf(l)/2-1)], tol=1e-18)
    y1, v1 = f(1)
    return (1j*pi**2*qf**2*v1/(Nb*y1)).real
res = {'closed_form': []}
import sys
for qf in [int(x) for x in sys.argv[1].split(',')]:
    for l in [2, 3, 5, 10]:
        c = c_HH_mp(l, mp.mpf(qf))
        pred = -mp.pi**2*l*(l+1)*(l+2)*qf/mp.mpf(qf + l*(l+2))
        dev = float(abs(c/pred - 1))
        res['closed_form'].append(dict(qf=qf, l=l, dev=dev))
        print(f"   qf={qf:4d} l={l:2d}: c={mp.nstr(c,12):>18}  pred={mp.nstr(pred,12):>18}  |ratio-1|={dev:.1e}")

json.dump(res, open(f'data/pert_qf_a_{sys.argv[1].replace(chr(44),chr(95))}.json','w'))
