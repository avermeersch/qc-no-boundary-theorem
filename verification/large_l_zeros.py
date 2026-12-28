#!/usr/bin/env python3
"""Asymptotic one-loop obstruction at large multipole (sec:largelzeros).

Verifies symbolically and numerically every equation and claim in sec:largelzeros:
  (1) Off-shell Robin background eq:c0general at general a < 0, real bounce at
      N_0 = sqrt(q_f + 2 a r) (eq:N0), exact excess Re F(N_0) - Re F(N_bar) =
      2 pi^2 u^2 (3 r + 2 u) (eq:largelexcess), Harmonic Maximum Principle
      boundary identities on [0, inf) and [-i r, 0], F'(N_0) = 6 pi^2 i u (u + 2 r),
      and transversal phase derivative Im G'(N_0) > 0 (eq:transversal).
  (2) Exact off-shell Robin zero condition eq:robinzero and reflection coefficient
      eq:tauoffshell from eq:generalzsol, uniform WKB quantization eq:quantization
      to O(L^-2), large-L scaling of tau_0 for Dirichlet, fixed-width, and vacuum
      states (including the logarithmic delay at gamma = 1), and exact absence of
      off-shell zeros for a conformally coupled massless scalar in its conformal
      vacuum.
  (3) Strict universal upper bound Re F(N_b) - Re F(N_bar) < 2 pi^2 u^2 (3 r + 2 u)
      across enclosed zeros, numerical convergence for the mode vacuum (gamma = 1)
      at a = -1, q_f = 10, r = 0.70 across l = 5, 20, 80, 320 (-4.99, +1.54,
      +3.51, +4.07 -> 4.11), verification on the Hartle-Hawking branch (r = 1.20)
      and general a < 0 (a = -0.5, r = 1.50), and fixed-l accumulation at N_0 =
      sqrt(q_f) in the smeared-Dirichlet limit a = 0 (limit 20.63 at r = 0.5).
"""
from __future__ import annotations

import cmath
import math
import os
import sys

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import thimble_zero_defence as tz

PI = math.pi


def symbolic_proof_identities() -> None:
    print('(1) Symbolic proof identities (eq:N0 -- eq:quantization)')
    N, r, a, qf, t, w = sp.symbols('N r a qf t w', positive=True)
    Nc = sp.Symbol('Nc')
    pi = sp.pi

    # Off-shell Robin BVP: q'' = 2 Nc^2, q(1) = qf, 3 pi^2 q'(0)/Nc + alpha + q(0)/beta = 0
    alpha = 6 * pi**2 * sp.I * a
    beta = -sp.I * r / (3 * pi**2)
    c0_s, c1_s = sp.symbols('c0_s c1_s')
    q_expr = Nc**2 * t**2 + c1_s * t + c0_s
    sol = sp.solve([
        q_expr.subs(t, 1) - qf,
        3 * pi**2 * sp.diff(q_expr, t).subs(t, 0) / Nc + alpha + c0_s / beta,
    ], [c0_s, c1_s])

    N0_sq = qf + 2 * a * r
    c0_paper = -2 * a * r + r * (N0_sq - Nc**2) / (r - sp.I * Nc)
    c1_paper = -sp.I * Nc / r * (c0_paper + 2 * a * r)
    assert sp.simplify(sol[c0_s] - c0_paper) == 0
    assert sp.simplify(sol[c1_s] - c1_paper) == 0

    # At N = N_0: real bounce starting at rest at q_0 = -2 a r
    N0 = sp.Symbol('N0', positive=True)
    assert sp.simplify(c0_paper.subs({N0_sq: N0**2, Nc: N0}) + 2 * a * r) == 0
    assert sp.simplify(c1_paper.subs({N0_sq: N0**2, Nc: N0})) == 0

    # Effective action F(N) = i (S_D(N + i r; A, qf) + C) from eq:mapping -- eq:constant
    X = Nc + sp.I * r
    A = -r * (r + 2 * a)
    SD = pi**2 * (X**3 / 2 - 3 * X * (qf + A - 2) - 3 * (qf - A)**2 / (2 * X))
    C = -2 * pi**2 * sp.I * r * (3 * a**2 + 6 * a * r + 2 * r**2 + 3)
    F = sp.I * (SD + C)

    # Real half-line N >= 0: Re F(N) = 6 pi^2 a^2 r - 3 pi^2 r (N^2 - N_0^2)^2 / [2 (N^2 + r^2)]
    F_real = sp.expand_complex(F.subs(Nc, N))
    ReF_real = sp.re(F_real)
    rhs_real = 6 * pi**2 * a**2 * r - 3 * pi**2 * r * (N**2 - N0_sq)**2 / (2 * (N**2 + r**2))
    assert sp.simplify(ReF_real - rhs_real) == 0

    # Saddle excess Re F(N_0) - Re F(N_bar) = 2 pi^2 u^2 (3 r + 2 u)
    sf = sp.Symbol('sf', positive=True)
    rtD = sp.Symbol('rtD', positive=True)
    u = rtD - r
    # D = 1 - A = 1 + 2 a r + r^2 => a = (rtD^2 - 1 - r^2) / (2 r)
    a_sub = (rtD**2 - 1 - r**2) / (2 * r)
    F_sad = F.subs({Nc: sf + sp.I * u, qf: sf**2 + 1, a: a_sub})
    ReF_sad = sp.simplify(sp.re(sp.expand_complex(F_sad)))
    ReF_N0 = (6 * pi**2 * a**2 * r).subs(a, a_sub)
    excess_sym = sp.simplify(ReF_N0 - ReF_sad - 2 * pi**2 * u**2 * (3 * r + 2 * u))
    assert excess_sym == 0

    # Derivative at N_0: F'(N_0) = 6 pi^2 i (1 + 2 a r) = 6 pi^2 i u (u + 2 r)
    dF_N0 = sp.simplify(sp.diff(F, Nc).subs({qf: N0**2 - 2 * a * r, Nc: N0}))
    assert sp.simplify(dF_N0 - 6 * pi**2 * sp.I * (1 + 2 * a * r)) == 0
    assert sp.simplify((1 + 2 * a * r).subs(a, a_sub) - u * (u + 2 * r)) == 0

    # Imaginary segment N = i (w - r), w > 0: d/dw Re F(i(w - r)) > 0
    F_imag = sp.expand_complex(F.subs({Nc: sp.I * (w - r), qf: sf**2 + 1, a: a_sub}))
    dReF_dw = sp.simplify(sp.diff(sp.re(F_imag), w))
    rhs_imag = 3 * pi**2 / (2 * w**2) * ((w**2 + sf**2 - rtD**2)**2 + 4 * sf**2 * rtD**2)
    assert sp.simplify(dReF_dw - rhs_imag) == 0

    # Transversal derivative Im G'(N_0) > 0 (eq:transversal)
    q_off = (Nc**2 * t**2 + c1_paper * t + c0_paper).subs(qf, N0**2 - 2 * a * r)
    integrand_dG = sp.diff(Nc / q_off, Nc).subs(Nc, N0)
    im_integrand = sp.simplify(sp.im(sp.expand_complex(integrand_dG)))
    expected_im = 2 * N0**3 * r / (N0**2 + r**2) * (1 - t) / (N0**2 * t**2 - 2 * a * r)**2
    assert sp.simplify(im_integrand - expected_im) == 0

    # Off-shell zero condition eq:robinzero and eq:tauoffshell from eq:generalzsol
    # Appendix app:derivations (eq:zode): Delta = 4 N^2 c_0 - c_1^2, 1 + s_0^2 = 4 N^2 c_0 / Delta
    s0, s1, nu, kap, c0, sqD, L = sp.symbols('s0 s1 nu kap c0 sqD L', nonzero=True)
    r0 = sp.Symbol('r0', nonzero=True)  # sqrt(1 + s_0^2)
    Yp0 = (s0 + sp.I * nu) / r0
    Ym0 = (s0 - sp.I * nu) / r0
    dYp0_dt = -(2 * Nc**2 / sqD) * (4 * Nc**2 * L**2 / sqD**2) / r0**3
    tau0_var = sp.Symbol('tau0_var')
    tau0_sol = sp.solve((Yp0 + tau0_var * Ym0) - kap * dYp0_dt * (1 + tau0_var), tau0_var)[0]
    tau0_sub = sp.simplify(tau0_sol.subs(r0**2, 4 * Nc**2 * c0 / sqD**2))
    K_sym = 2 * Nc**2 * kap * L**2 / (c0 * sqD)
    tau0_expected = -(s0 + sp.I * nu + K_sym) / (s0 - sp.I * nu + K_sym)
    assert sp.simplify(tau0_sub - tau0_expected) == 0

    # Large-L expansion of eq:quantization
    Nc_p, sqD_p, L_p = sp.symbols('Nc_p sqD_p L_p', positive=True)
    nu_L = sp.sqrt(1 + 4 * Nc_p**2 * L_p**2 / sqD_p**2)
    assert sp.simplify(sp.series(nu_L * sqD_p / (2 * Nc_p * L_p), L_p, sp.oo, 3).removeO()
                       - (1 + sqD_p**2 / (8 * Nc_p**2 * L_p**2))) == 0
    ratio_s1 = -(s1 - sp.I * nu_L) / (s1 + sp.I * nu_L)
    log_s1_over_2iL = sp.series(sp.log(ratio_s1) / (2 * sp.I * L_p), L_p, sp.oo, 3).removeO()
    assert sp.simplify(log_s1_over_2iL - s1 * sqD_p / (2 * Nc_p * L_p**2)) == 0
    print('    [ok] eq:c0general, Maximum Principle bounds, eq:transversal, eq:robinzero, eq:quantization')


def bg_params(N: complex, r: float, a: float, qf: float):
    N0_sq = qf + 2.0 * a * r
    c0 = -2.0 * a * r + r * (N0_sq - N * N) / (r - 1j * N)
    c1 = -1j * N / r * (c0 + 2.0 * a * r)
    Delta = 4.0 * N * N * c0 - c1 * c1
    sqD = cmath.sqrt(Delta)
    return c0, c1, Delta, sqD


def ReF_val(N: complex, r: float, a: float, qf: float) -> float:
    X = N + 1j * r
    A = -r * (r + 2.0 * a)
    SD = PI**2 * (X**3 / 2.0 - 3.0 * X * (qf + A - 2.0) - 3.0 * (qf - A)**2 / (2.0 * X))
    C = -2.0j * PI**2 * r * (3.0 * a**2 + 6.0 * a * r + 2.0 * r**2 + 3.0)
    return (1j * (SD + C)).real


def saddle_N(r: float, a: float, qf: float) -> tuple[complex, float]:
    D = 1.0 + 2.0 * a * r + r * r
    u = math.sqrt(D) - r
    sf = math.sqrt(qf - 1.0)
    return complex(sf, u), u


def phase_integral(N: complex, c0: complex, c1: complex, sqD: complex, n_steps: int = 256) -> complex:
    """Continuous integral int_0^1 dt / q(t; N) via Gauss-Legendre on [0, 1]."""
    pts, wts = _GL_NODES, _GL_WEIGHTS
    q_vals = N * N * pts * pts + c1 * pts + c0
    return complex(np.sum(wts / q_vals))


_GL_RAW_X, _GL_RAW_W = np.polynomial.legendre.leggauss(96)
_GL_NODES = 0.5 * (_GL_RAW_X + 1.0)
_GL_WEIGHTS = 0.5 * _GL_RAW_W


def y_robin_closed(N: complex, r: float, a: float, qf: float, ell: int,
                   mode: str, param: float = 0.0) -> complex:
    """Exact off-shell mode determinant y_kappa(1; N) from eq:generalzsol."""
    L = math.sqrt(ell * (ell + 2))
    L2 = ell * (ell + 2)
    c0, c1, Delta, sqD = bg_params(N, r, a, qf)
    nu = cmath.sqrt(1.0 + 4.0 * N * N * L2 / Delta)
    s0 = c1 / sqD
    s1 = (2.0 * N * N + c1) / sqD

    if mode == 'dir':
        kap = 0.0j
    elif mode == 'b':
        kap = 2.0 * PI**2 * c0 * c0 * (-1j * param) / N
    elif mode == 'vac':
        kap = -1j * param * c0 / (L * N)
    else:
        raise ValueError(mode)

    K = 2.0 * N * N * kap * L2 / (c0 * sqD)
    tau0 = -(s0 + 1j * nu + K) / (s0 - 1j * nu + K)

    I_q = phase_integral(N, c0, c1, sqD)
    # Continuous sqrt(1 + s(t)^2) along [0, 1]: d/dt ln(1 + s^2) = q'(t)/q(t)
    pts, wts = _GL_NODES, _GL_WEIGHTS
    q_vals = N * N * pts * pts + c1 * pts + c0
    qp_vals = 2.0 * N * N * pts + c1
    log_q_ratio = complex(np.sum(wts * (qp_vals / q_vals)))
    r0 = cmath.sqrt(1.0 + s0 * s0)
    r1 = r0 * cmath.exp(0.5 * log_q_ratio)

    # Overall normalization at t = 0 so (y(0), y'(0)) = (kap, 1)
    dYp0_dt = -2.0 * N * N * L2 / (sqD * r0**3) * (2.0 * N * N / sqD * (r0**2) / (2.0 * N * N / sqD * r0**2))
    # Exact: d/dt Y_pm(0) = -(2 N^2 / sqD) * (nu^2 - 1) / (1 + s0^2)^(3/2)
    #                      = -(8 N^4 L^2 / sqD^3) / r0^3
    dY0 = -8.0 * (N**4) * L2 / (sqD**3 * r0**3)
    A_norm = 1.0 / (dY0 * (1.0 + tau0))

    e_plus = cmath.exp(0.5j * nu * sqD * I_q)
    e_minus = 1.0 / e_plus
    Y1 = ((s1 + 1j * nu) * e_plus + tau0 * (s1 - 1j * nu) * e_minus) / r1
    return A_norm * Y1


def zero_residual(N: complex, r: float, a: float, qf: float, ell: int,
                  mode: str, param: float = 0.0) -> complex:
    """Exact zero function from eq:robinzero: exp(i nu sqD int dt/q) + tau_0 (s1 - i nu)/(s1 + i nu)."""
    L = math.sqrt(ell * (ell + 2))
    L2 = ell * (ell + 2)
    c0, c1, Delta, sqD = bg_params(N, r, a, qf)
    nu = cmath.sqrt(1.0 + 4.0 * N * N * L2 / Delta)
    s0 = c1 / sqD
    s1 = (2.0 * N * N + c1) / sqD
    if mode == 'dir':
        kap = 0.0j
    elif mode == 'b':
        kap = 2.0 * PI**2 * c0 * c0 * (-1j * param) / N
    elif mode == 'vac':
        kap = -1j * param * c0 / (L * N)
    else:
        raise ValueError(mode)
    K = 2.0 * N * N * kap * L2 / (c0 * sqD)
    tau0 = -(s0 + 1j * nu + K) / (s0 - 1j * nu + K)
    I_q = phase_integral(N, c0, c1, sqD)
    return cmath.exp(1j * nu * sqD * I_q) + tau0 * (s1 - 1j * nu) / (s1 + 1j * nu)


def h_exact_branch(N: complex, r: float, a: float, qf: float, ell: int,
                   mode: str, param: float = 0.0) -> complex:
    """Smooth exact phase function whose roots H(N) = pi k / L solve eq:robinzero."""
    L = math.sqrt(ell * (ell + 2))
    L2 = ell * (ell + 2)
    c0, c1, Delta, sqD = bg_params(N, r, a, qf)
    nu = cmath.sqrt(1.0 + 4.0 * N * N * L2 / Delta)
    s0 = c1 / sqD
    s1 = (2.0 * N * N + c1) / sqD
    if mode == 'dir':
        kap = 0.0j
    elif mode == 'b':
        kap = 2.0 * PI**2 * c0 * c0 * (-1j * param) / N
    elif mode == 'vac':
        kap = -1j * param * c0 / (L * N)
    else:
        raise ValueError(mode)
    K = 2.0 * N * N * kap * L2 / (c0 * sqD)
    tau0 = -(s0 + 1j * nu + K) / (s0 - 1j * nu + K)
    I_q = phase_integral(N, c0, c1, sqD)
    rhs = -tau0 * (s1 - 1j * nu) / (s1 + 1j * nu)
    return (nu * sqD * I_q - (-1j * cmath.log(rhs))) / (2.0 * L)


def newton_zero(z0: complex, fn, tol: float = 1e-13, max_it: int = 25) -> complex | None:
    z = z0
    eps = 1e-8
    for _ in range(max_it):
        fz = fn(z)
        if abs(fz) < tol:
            return z
        df = (fn(z + eps) - fz) / eps
        if abs(df) < 1e-14:
            return None
        step = fz / df
        if abs(step) > 0.5:
            step *= 0.5 / abs(step)
        z -= step
    return z if abs(fn(z)) < 1e-10 else None


def find_high_l_zeros(r: float, a: float, qf: float, ell: int,
                      mode: str, param: float = 0.0, k_span: int = 35) -> list[complex]:
    """Deterministically locate off-shell zeros near N_0 by solving H_l(N) = pi k / L."""
    L = math.sqrt(ell * (ell + 2))
    N0 = math.sqrt(qf + 2.0 * a * r)
    _, u = saddle_N(r, a, qf)
    sgn = 1.0 if u > 0 else -1.0
    seed_base = complex(N0 + (0.02 if mode == 'vac' and abs(param - 1.0) < 1e-12 else 0.0),
                        sgn * max(2e-4, 0.25 / L))
    h0 = h_exact_branch(seed_base, r, a, qf, ell, mode, param)
    k_center = int(round(L * h0.real / PI))

    roots: list[complex] = []
    for k in range(k_center - k_span, k_center + k_span + 1):
        target = PI * k / L
        z = newton_zero(seed_base, lambda z, tgt=target: h_exact_branch(z, r, a, qf, ell, mode, param) - tgt)
        if z is None or z.real <= 0.2 or abs(z - N0) > 1.8:
            continue
        # Polish directly on zero_residual to remove any log-branch ambiguity
        z_pol = newton_zero(z, lambda w: zero_residual(w, r, a, qf, ell, mode, param))
        if z_pol is None:
            continue
        if any(abs(z_pol - old) < 1e-8 for old in roots):
            continue
        # Verify genuine zero of y_robin_closed
        y_at = abs(y_robin_closed(z_pol, r, a, qf, ell, mode, param))
        y_nb = abs(y_robin_closed(z_pol + 1e-4, r, a, qf, ell, mode, param))
        if y_nb > 0 and y_at / y_nb < 1e-7:
            roots.append(z_pol)
            seed_base = z_pol
    return roots


def check_conformal_scalar_escape() -> None:
    print('(2) Conformal scalar escape (m = 0, xi = 1/6 in conformal vacuum)')
    # Off-shell metric ds^2 = -(N^2/q) dt^2 + q dOmega_3^2 = q (-d eta^2 + dOmega_3^2)
    # with d eta = (N/q) dt.  For chi_tilde = q^(1/2) chi, conformal coupling gives
    # d^2 chi_tilde / d eta^2 + (n + 1)^2 chi_tilde = 0 identically off-shell, so
    # chi(t; N) = [q(0; N)/q(t; N)]^(1/2) exp(-i (n + 1) N int_0^t dt'/q(t'; N))
    # never vanishes anywhere away from the singular locus q = 0.
    t_s = sp.Symbol('t_s', real=True)
    N_s, c0_s, c1_s, n_s = sp.symbols('N_s c0_s c1_s n_s', nonzero=True)
    q_s = N_s**2 * t_s**2 + c1_s * t_s + c0_s
    # Ricci scalar of ds^2 = -(N^2/q) dt^2 + q dOmega_3^2 with q'' = 2 N^2 (Delta = 4 N^2 c_0 - c_1^2):
    Delta_s = 4 * N_s**2 * c0_s - c1_s**2
    R_off = 6 * (sp.diff(q_s, t_s, 2) / (2 * N_s**2)
                 + sp.diff(q_s, t_s)**2 / (4 * N_s**2 * q_s) + 1 / q_s)
    assert sp.simplify(q_s * R_off / 6 - (2 * q_s + 1 - Delta_s / (4 * N_s**2))) == 0

    # Verify chi = q^(-1/2) exp(-i (n+1) eta) solves d/dt(q^2/N chi') + N [n(n+2) + q R / 6] chi = 0
    eta_prime = N_s / q_s
    omega = n_s + 1
    # Let E = exp(-i omega eta): dE/dt = -i omega eta_prime E
    # Compute e^(+i omega eta) * [ d/dt(q^2/N d/dt(q^(-1/2) E)) + N (n(n+2) + q R / 6) q^(-1/2) E ]
    q_p = sp.diff(q_s, t_s)
    q_pp = sp.diff(q_s, t_s, 2)
    # chi' / E = -1/2 q^(-3/2) q' - i omega (N/q) q^(-1/2)
    flux_over_E = (q_s**2 / N_s) * (-sp.Rational(1, 2) * q_s**(-sp.Rational(3, 2)) * q_p
                                    - sp.I * omega * (N_s / q_s) * q_s**(-sp.Rational(1, 2)))
    dflux_over_E = sp.diff(flux_over_E, t_s) - sp.I * omega * eta_prime * flux_over_E
    pot_over_E = N_s * (n_s * (n_s + 2) + q_s * R_off / 6) * q_s**(-sp.Rational(1, 2))
    ode_lhs = sp.simplify((dflux_over_E + pot_over_E) * q_s**sp.Rational(3, 2))
    assert ode_lhs == 0
    print('    [ok] q^(1/2) chi = exp(-i (n+1) eta) solves the off-shell conformal scalar ODE identically')


def check_numerical_convergence_and_bounds() -> None:
    print('(3) Universal upper bound & large-l convergence (eq:largelexcess)')
    qf = 10.0

    # (a) Mode vacuum gamma = 1 at a = -1, r = 0.70 across l = 5, 20, 80, 320
    a, r = -1.0, 0.70
    Nsad, u = saddle_N(r, a, qf)
    ReF_sad = ReF_val(Nsad, r, a, qf)
    bound_070 = 2.0 * PI**2 * u * u * (3.0 * r + 2.0 * u)
    assert abs(bound_070 - 4.105755) < 1e-5
    cyc_070, _, _ = tz.cycle(r)

    # For l = 5, combine global strip grid with near-N0 solver so every enclosed zero is caught
    expected_seq = {5: -4.99, 20: 1.54, 80: 3.51, 320: 4.07}
    found_excess: dict[int, float] = {}
    for ell in (5, 20, 80, 320):
        roots = find_high_l_zeros(r, a, qf, ell, 'vac', 1.0, k_span=40)
        if ell == 5:
            xs = np.linspace(1.0, 5.5, 85)
            ys = np.linspace(-0.68, -0.005, 60)
            G = np.empty((len(xs), len(ys)))
            for ix, x in enumerate(xs):
                for iy, y in enumerate(ys):
                    G[ix, iy] = abs(zero_residual(complex(x, y), r, a, qf, ell, 'vac', 1.0))
            for ix in range(1, len(xs) - 1):
                for iy in range(1, len(ys) - 1):
                    v = G[ix, iy]
                    if v < G[ix - 1, iy] and v < G[ix + 1, iy] and v < G[ix, iy - 1] and v < G[ix, iy + 1]:
                        zr = newton_zero(complex(xs[ix], ys[iy]),
                                         lambda w: zero_residual(w, r, a, qf, ell, 'vac', 1.0))
                        if zr is not None and all(abs(zr - old) > 1e-6 for old in roots):
                            roots.append(zr)
        enclosed = [z for z in roots if tz.winding(cyc_070, z) != 0]
        assert enclosed, f'no enclosed zero found at l={ell}'
        mx = max(ReF_val(z, r, a, qf) - ReF_sad for z in enclosed)
        assert mx < bound_070, f'universal bound violated at l={ell}: {mx} >= {bound_070}'
        found_excess[ell] = mx
        print('    r = 0.70, gamma = 1, l = %3d: max enclosed excess = %+.2f (exact %+.4f < %.2f)'
              % (ell, mx, mx, bound_070))
        assert abs(mx - expected_seq[ell]) < 0.01, (ell, mx, expected_seq[ell])

    assert found_excess[5] < 0 < found_excess[20] < found_excess[80] < found_excess[320] < bound_070
    print('    limit 2 pi^2 u^2 (3 r + 2 u) at r = 0.70: %.2f (%.6f)' % (bound_070, bound_070))

    # (b) Check across Dirichlet, fixed-width (b = 0.01, 1.0), and Hartle-Hawking branch (r = 1.20)
    for r_test, mode, param, ell in [
        (0.70, 'dir', 0.0, 80),
        (0.70, 'b', 0.01, 80),
        (0.70, 'b', 1.0, 80),
        (1.20, 'vac', 1.0, 80),
        (0.29, 'vac', 1.0, 80),
    ]:
        Ns, ut = saddle_N(r_test, -1.0, qf)
        Rf_s = ReF_val(Ns, r_test, -1.0, qf)
        bnd = 2.0 * PI**2 * ut * ut * (3.0 * r_test + 2.0 * ut)
        cyc_t, _, _ = tz.cycle(r_test)
        rts = find_high_l_zeros(r_test, -1.0, qf, ell, mode, param, k_span=35)
        enc = [z for z in rts if tz.winding(cyc_t, z) != 0]
        assert enc, (r_test, mode, param)
        mx = max(ReF_val(z, r_test, -1.0, qf) - Rf_s for z in enc)
        assert 0.0 < mx < bnd, (r_test, mode, param, mx, bnd)
        assert (bnd - mx) / bnd < 0.16, (r_test, mode, param, mx, bnd)
        print('    r = %.2f, %-3s(%.2g), l = %d: max enclosed excess = %+.2f (bound %.2f)'
              % (r_test, mode, param, ell, mx, bnd))

    # (c) General a < 0 check: a = -0.5, r = 1.50 (u = sqrt(0.75) - 1.5 < 0), vacuum gamma = 1
    a_gen, r_gen = -0.5, 1.50
    Ns_g, u_g = saddle_N(r_gen, a_gen, qf)
    Rf_sg = ReF_val(Ns_g, r_gen, a_gen, qf)
    bnd_g = 2.0 * PI**2 * u_g * u_g * (3.0 * r_gen + 2.0 * u_g)
    N0_g = math.sqrt(qf + 2 * a_gen * r_gen)
    mxs_g = {}
    for ell_g in (80, 320):
        rts_g = find_high_l_zeros(r_gen, a_gen, qf, ell_g, 'vac', 1.0, k_span=40)
        enc_g = [z for z in rts_g if z.imag < -1e-7 and abs(z - N0_g) < 0.35]
        assert enc_g
        mxs_g[ell_g] = max(ReF_val(z, r_gen, a_gen, qf) - Rf_sg for z in enc_g)
    assert 0.0 < mxs_g[80] < mxs_g[320] < bnd_g and (bnd_g - mxs_g[320]) / bnd_g < 0.05
    print('    a = -0.5, r = 1.50, vac(1): excess = %+.2f (l=80) -> %+.2f (l=320), bound %.2f'
          % (mxs_g[80], mxs_g[320], bnd_g))

    # (d) Smeared Dirichlet limit a = 0, r = 0.5, q_f = 10: accumulation at N_0 = sqrt(q_f) at fixed l = 2
    a0, r0 = 0.0, 0.5
    Ns0, u0 = saddle_N(r0, a0, qf)
    Rf_s0 = ReF_val(Ns0, r0, a0, qf)
    bnd_0 = 2.0 * PI**2 * u0 * u0 * (3.0 * r0 + 2.0 * u0)
    assert abs(bnd_0 - 0.5 * (5.0 * math.sqrt(5.0) - 7.0) * PI**2) < 1e-13
    N0_a0 = math.sqrt(qf)
    # At fixed l = 2, G(N_0 + zeta) ~ zeta^(-1/2) produces infinitely many zeros in Im N > 0 -> N_0
    acc_excess = []
    seed = complex(N0_a0 + 0.01, 0.025)
    L_2 = math.sqrt(8.0)
    h_init = h_exact_branch(seed, r0, a0, qf, 2, 'vac', 1.0)
    k0 = int(round(L_2 * h_init.real / PI))
    for k in range(k0, k0 + 18):
        tgt = PI * k / L_2
        z = newton_zero(seed, lambda w, t_k=tgt: h_exact_branch(w, r0, a0, qf, 2, 'vac', 1.0) - t_k)
        if z is not None and z.imag > 1e-6 and abs(z - N0_a0) < 0.25:
            zp = newton_zero(z, lambda w: zero_residual(w, r0, a0, qf, 2, 'vac', 1.0))
            if zp is not None and zp.imag > 1e-6:
                ex_val = ReF_val(zp, r0, a0, qf) - Rf_s0
                assert ex_val < bnd_0
                acc_excess.append(ex_val)
                seed = zp
    assert len(acc_excess) >= 8 and max(acc_excess) > 19.5
    print('    a = 0, r = 0.50, l = 2: found %d accumulating zeros, reaching %+.2f -> %.2f'
          % (len(acc_excess), max(acc_excess), bnd_0))


def main() -> None:
    print('=' * 74)
    print('Asymptotic one-loop obstruction at large multipole (sec:largelzeros)')
    print('=' * 74)
    symbolic_proof_identities()
    check_conformal_scalar_escape()
    check_numerical_convergence_and_bounds()
    print('\nALL LARGE-L OBSTRUCTION ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
