import os
import numpy as np
import mpmath as mp
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pert.py')).read().split('qf = 10.0')[0])
print("K-refinement of c_2 near r=1/2 (q_f=10):")
for r in [0.44, 0.47, 0.49, 0.51, 0.53]:
    vals = [solve_mode(r, 10.0, 2, K=K)[2] for K in (5000, 20000)]
    print(f"   r={r}: K5000={vals[0]:.6f}  K20000={vals[1]:.6f}")
# mpmath cross-check at r=0.47
mp.mp.dps = 25
r = mp.mpf('0.47'); qf = mp.mpf(10); l = 2
s = mp.sqrt(qf-1); Nb = s + 1j*(1-2*r); B = -2j*(1-2*r)*Nb; C = 4*r*(1-r)
q = lambda t: Nb**2*t**2 + B*t + C
qp = lambda t: 2*Nb**2*t + B
lam = Nb**2*l*(l+2)
f = mp.odefun(lambda t, Y: [Y[1], -(2*q(t)*qp(t)*Y[1] + lam*Y[0])/q(t)**2],
              0, [mp.mpc(0), mp.mpc(1)], tol=1e-20)
y1, v1 = f(1)
print(f"   mpmath r=0.47: c_2 = {float((1j*mp.pi**2*qf**2*v1/(Nb*y1)).real):.6f}   |y(1)| = {float(abs(y1)):.6f}")
# fine |y_2(1)| profile: does it vanish anywhere?
print("fine profile of |y_2(1)| and c_2 on [0.40, 0.60]:")
for r in np.linspace(0.40, 0.60, 11):
    y1, v1, c = solve_mode(float(r), 10.0, 2, K=8000)
    print(f"   r={r:.2f}: |y(1)|={abs(y1):.5f}   c_2={c:10.2f}   c/norm={c/(np.pi**2*2*3*4):7.3f}")
