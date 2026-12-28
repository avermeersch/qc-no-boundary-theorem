"""The initial state of the perturbations affects only the low multipoles.

sec:general of the paper.  For a mode with Gelfand-Yaglom data (kappa, 1) on the
saddle N = s_f + i u, write the solution as gamma_+ y_+ + gamma_- y_- in terms
of the two Liouville-Green solutions.  Then (app:largel)

    rho = (gamma_+ - gamma_-)/(gamma_+ + gamma_-) = q(0)/(i L N kappa) + q'(0)/(2 i L N),
    T   = (gamma_-/gamma_+) exp(-L (lambda_u + i Theta)),   lambda_u = ln((1-u)/(1+u)),
    c_l = -pi^2 L q_f (1 - |T|^2)/|1 + T|^2  (1 + O(1/L)),

so the sign of c_l is the sign of |T| - 1, and |T| = |(1-rho)/(1+rho)| exp(-L lambda_u).
Since exp(-L lambda_u) is exponentially small for u < 0 and exponentially large
for u > 0, the sign of c_l is the sign of u unless the datum makes
|(1-rho)/(1+rho)| exponentially large or small in L.

WHAT IS ASSERTED.  For 400 complex data kappa = 10^x e^{i theta}, x uniform in
[-3, 2], theta uniform in [0, 2 pi) (fixed seed), at u = +-0.03, +-0.1, +-0.3
and l = 2, 3, 5, 10, 20, 40, q_f = 10 (14400 cases):
 (1) Whenever |ln|T|| > 1, the sign of the computed c_l equals the sign of
     |T| - 1 predicted by the formula above.  No exception is allowed.
 (2) The number of data with sign c_l != sign u does not increase with l at
     any u, and is zero at l = 40 for |u| >= 0.1.
 (3) At least 90 percent of those exceptions are the ones the leading-order
     formula predicts (the rest have |ln|T|| < 1).

Fixed-step RK4 in t, vectorized.  Writes nothing.  About two minutes.
"""
import numpy as np
PI = np.pi


def mode(N, U, kappa, ell, n=None):
    n = n or max(6000, 1200*ell)
    q0 = 1 - U*U; L2 = ell*(ell + 2)
    q = lambda t: (N*t - 1j*U)**2 + 1
    y = kappa + 0j*U; p = q0**2 + 0j*y
    f = lambda t, y, p: (p/q(t)**2, -N*N*L2*y)
    t, h = 0.0, 1.0/n
    for _ in range(n):
        k1 = f(t, y, p); k2 = f(t + h/2, y + h/2*k1[0], p + h/2*k1[1])
        k3 = f(t + h/2, y + h/2*k2[0], p + h/2*k2[1]); k4 = f(t + h, y + h*k3[0], p + h*k3[1])
        y = y + h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]); p = p + h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1]); t += h
    return (1j*PI**2*p/(N*y)).real


def ln_T(U, kappa, ell):
    L = np.sqrt(ell*(ell + 2)); N = 3.0 + 1j*U; q0 = 1 - U*U
    rho = q0/(1j*L*N*kappa) + (-2j*U*N)/(2j*L*N)
    lam = np.log((1 - U)/(1 + U))
    return np.log(np.abs((1 - rho)/(1 + rho))) - L*lam


def main():
    print('=' * 74)
    print('Arbitrary initial data for the modes: sign c_l against sign u')
    print('=' * 74)
    rng = np.random.default_rng(20261114)
    kap = 10**rng.uniform(-3, 2, 400)*np.exp(1j*rng.uniform(0, 2*PI, 400))
    us = np.array([0.3, 0.1, 0.03, -0.03, -0.1, -0.3])
    U, K = np.meshgrid(us, kap, indexing='ij')
    count, n_exc, n_pred = {}, 0, 0
    print('   l    u      sign c != sign u   predicted by the formula   formula wrong (|ln|T|| > 1)')
    ells = (2, 3, 5, 10, 20, 40)
    for ell in ells:
        c = mode(3.0 + 1j*U, U, K, ell, n=max(8000, 1500*ell))
        lt = ln_T(U, K, ell)
        for i, u in enumerate(us):
            exc = (np.sign(c[i]) != np.sign(u))
            pred = (np.sign(lt[i]) != np.sign(u))
            wrong = int(np.sum((np.abs(lt[i]) > 1) & (np.sign(c[i]) != np.sign(lt[i]))))
            count[(ell, u)] = int(exc.sum()); n_exc += int(exc.sum()); n_pred += int(np.sum(exc & pred))
            print('  %3d  %+.2f        %3d / 400              %3d                       %d'
                  % (ell, u, exc.sum(), int(np.sum(exc & pred)), wrong))
            assert wrong == 0, 'the formula predicts the wrong sign at l = %d, u = %g' % (ell, u)
    for u in us:
        seq = [count[(l, u)] for l in ells]
        assert all(a >= b for a, b in zip(seq[:-1], seq[1:])), (u, seq)
        if abs(u) >= 0.1:
            assert seq[-1] == 0
    assert n_pred >= 0.9*n_exc, (n_pred, n_exc)
    print('  [ok] %d exceptions in 14400 cases, %d of them predicted; none where |ln|T|| > 1;' % (n_exc, n_pred))
    print('       they die out with l at every u')
    print()
    print('ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
