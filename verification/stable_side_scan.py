"""Two checks behind sec:contour, sec:scan and sec:vacuum of the paper.

(1) NO RETURN TO INSTABILITY AT u < 0.  For a normalizable state of the modes,
    c_l < 0 on the whole grid
        u in [-0.98, -0.005] (196 values),
        l = 2, 3, 4, 5, 7, 10, 15, 20, 30, 40,
    both for a state of fixed width, beta_phi = -i|beta_phi| with 49 values of
    |beta_phi| between 1e-3 and 1e3, and for the vacuum-type state
    kappa = -i gamma q(0)/(L N) with 25 values of gamma between 0.03 and 30.

(2) THE FULL-LINE CONTOUR.  Over the whole real line the lapse integral also
    receives the saddle -conj(N).  Its fluctuation exponent is the same as at
    N, and the phase of the mode factor is the opposite: checked for phi(0)=0
    at four values of u and l = 2, 5.

q_f = 10.  Fixed-step RK4 in t, vectorized over the grid.  Writes nothing.
About three minutes.
"""
import numpy as np
PI = np.pi


def mode(N, U, kappa, ell, n=None):
    """i S^(2)/phi_1^2 for lapse N, background (N t - i U)^2 + 1 and data (kappa, 1)."""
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
    return 1j*PI**2*p/(N*y)


def main():
    print('=' * 74)
    print('The stable side, and the full-line contour')
    print('=' * 74)
    us = np.linspace(-0.98, -0.005, 196)
    bs = np.logspace(-3, 3, 49)
    gs = np.logspace(-1.5, 1.5, 25)
    U, B = np.meshgrid(us, bs, indexing='ij')
    U2, G = np.meshgrid(us, gs, indexing='ij')
    print('(1) largest c_l on the grid u < 0')
    for ell in (2, 3, 4, 5, 7, 10, 15, 20, 30, 40):
        L = np.sqrt(ell*(ell + 2))
        N = 3.0 + 1j*U; N2 = 3.0 + 1j*U2
        c1 = mode(N, U, 2*PI**2*(1 - U*U)**2*(-1j*B)/N, ell).real
        c2 = mode(N2, U2, -1j*G*(1 - U2*U2)/(L*N2), ell).real
        print('    l = %2d: fixed width %.4g;  vacuum type %.4g' % (ell, c1.max(), c2.max()))
        assert c1.max() < 0 and c2.max() < 0, 'a harmonic is unstable at u < 0: l = %d' % ell
    print('    [ok] c_l < 0 everywhere on the grid')

    print('(2) the image saddle -conj(N)')
    for u in (0.4, -0.4, 0.8, -0.2):
        for ell in (2, 5):
            uu = np.array([u])
            a = mode(3.0 + 1j*uu, uu, 0.0, ell, n=20000)[0]
            b = mode(-3.0 + 1j*uu, uu, 0.0, ell, n=20000)[0]
            print('    u = %+.1f, l = %d: iS/phi^2 = %.6f %+.6fi at N,  %.6f %+.6fi at -conj(N)'
                  % (u, ell, a.real, a.imag, b.real, b.imag))
            assert abs(a.real - b.real) < 1e-8*abs(a.real) and abs(a.imag + b.imag) < 1e-8*abs(a.imag)
    print('    [ok] same exponent, opposite phase')
    print()
    print('ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
