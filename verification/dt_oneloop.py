"""Pieces of the one-loop lapse integrand for a = -1 (sec:direct).

    I_g(phi1) = int_0^inf dN X^(-1/2) e^{i S_eff(N)/hbar} P_g(N; phi1),
    P_g = [ m0(N) / (2 pi i hbar y(1;N)) ]^(g/2) exp( i g pi^2 q_f^2 y'(1;N) phi1^2 / (N y(1;N) hbar) ),

where y solves the mode equation on the classical background of lapse N with
y(0) = 0, y'(0) = 1, and m0 = 2 pi^2 q(0;N)^2 / N.  g is the number of real mode
amplitudes that share the determinant (all given the same final value phi1).
"""
import numpy as np
PI = np.pi

def background(N, r, qf=10.0, a=-1.0):
    c0 = r*(qf - N*N + 2j*a*N)/(r - 1j*N)
    c1 = qf - N*N - c0
    return c0, c1

def Seff(N, r, qf=10.0, a=-1.0):
    A = -r*(r + 2*a); C = -2j*PI**2*r*(3*a*a + 6*a*r + 2*r*r + 3)
    X = N + 1j*r
    return PI**2*(X**3/2 - 3*X*(qf + A - 2) - 3*(qf - A)**2/(2*X)) + C

def mode(N, r, ell=2, qf=10.0, n=6000):
    """y(1;N) and p(1;N) = q_f^2 y'(1;N), vectorized over N."""
    N = np.asarray(N, dtype=complex)
    c0, c1 = background(N, r, qf)
    q = lambda t: N*N*t*t + c1*t + c0
    L2 = ell*(ell + 2)
    y = np.zeros_like(N); p = c0**2 + 0j
    f = lambda t, y, p: (p/q(t)**2, -N*N*L2*y)
    t, h = 0.0, 1.0/n
    for _ in range(n):
        k1 = f(t, y, p); k2 = f(t + h/2, y + h/2*k1[0], p + h/2*k1[1])
        k3 = f(t + h/2, y + h/2*k2[0], p + h/2*k2[1]); k4 = f(t + h, y + h*k3[0], p + h*k3[1])
        y = y + h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]); p = p + h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1]); t += h
    return y, p, c0

def lnP(N, r, g, phi1, hb, ell=2, qf=10.0, n=6000):
    """log of the perturbation factor P_g (g even, so no branch issue in P itself)."""
    y, p, c0 = mode(N, r, ell, qf, n)
    m0 = 2*PI**2*c0**2/N
    return (g/2)*np.log(m0/(2j*PI*hb*y) + 0j), 1j*g*PI**2*p*phi1**2/(N*y*hb), y
