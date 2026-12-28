"""Closed-form mode functions and the boundary-term identity for Gaussian states.

sec:modes and sec:general of paper/companion.tex: eq:generalzsol and eq:generalT.

(1) SYMBOLIC.  With E = ((s-i)/(s+i))^(nu/2), so that E'/E = i nu/(1+s^2), the
    functions Y_pm = (s +- i nu)/sqrt(1+s^2) E^(+-1) solve
        ((1+s^2)^2 Y')' + (nu^2 - 1) Y = 0
    for symbolic nu, with dY_pm/ds = -(nu^2-1) E^(+-1)/(1+s^2)^(3/2) and
        (1+s^2)^2 (Y_+ Y_-' - Y_- Y_+') = -2 i nu (nu^2 - 1).
(2) SYMBOLIC.  On q = N^2 t^2 + c_1 t + c_0 the substitution
    s = (2 N^2 t + c_1)/sqrt(Delta), Delta = 4 N^2 c_0 - c_1^2, turns
    (q^2 y')' + N^2 L^2 y into (Delta/4) [((1+s^2)^2 Y')' + (nu^2-1) Y] with
    nu^2 = 1 + 4 N^2 L^2/Delta.
(3) NUMERICAL.  y(1) and y'(1) built from Y_pm agree with a fixed-step RK4
    integration of the mode equation: on the saddle for |u| < 1, off-shell at
    complex lapse on the a = -1 Robin background (nu complex), with Dirichlet
    and with Robin data (kappa, 1).
(4) Numbers quoted in the paper, recomputed from the closed form: c_2 at
    r = 0.3, the Hartle-Hawking spectrum eq:closedform, and two determinant
    zeros with their excess of Re F over the saddle.
(5) Boundary-term identity.  For data (kappa, 1), kappa = 2 pi^2 q(0)^2 beta_phi/N,
        c_l |y(1)|^2 = 2 pi^4 q(0)^4 Im(beta_phi)/|N|^2
                       + pi^2 Int_0^1 [L^2 Im(N) |y|^2 - Im(q^2/N) |y'|^2] dt,
    checked with the RK4 solution (not the closed form) for fixed-width,
    vacuum-type and complex beta_phi, on both sides of u = 0.  The boundary
    term has the sign of Im(beta_phi) and the integral the sign of u, so
    c_l < 0 on -1 < u <= 0 for every normalizable state; at u = 0 the identity
    is eq:chalf.  Control: Im(beta_phi) > 0 gives a positive boundary term.

BRANCH.  E and sqrt(1+s^2) are continued along t in [0, 1] through
    E(t)/E(0) = exp(i nu sqrt(Delta) Phi(t)/2),  Phi(t) = Int_0^t dt'/q,
    sqrt(q(1)/q(0)) = exp((ln((1-t_+)/(-t_+)) + ln((1-t_-)/(-t_-)))/2),
with t_pm the roots of q.  The principal logarithm is the continuous one
whenever neither root lies on [0, 1].

Writes nothing.  About ten seconds.
"""
import cmath

import numpy as np
import sympy as sp

PI = np.pi
QF = 10.0


# ---------------------------------------------------------------------------
# backgrounds
def onshell(u, qf=QF):
    """Saddle N = s_f + i u, q = (N t - i u)^2 + 1."""
    N = np.sqrt(qf - 1) + 1j*u
    return N, -2j*u*N, 1 - u*u


def offshell(N, r, qf=QF):
    """a = -1 Robin background at general lapse, eq:c0general."""
    c0 = 1j*r*((qf - 1) - (N + 1j)**2)/(N + 1j*r)
    return N, 1j*N*(2 - c0/r), c0


# ---------------------------------------------------------------------------
# closed form
def closed_form(N, c1, c0, L2, kappa=0.0):
    """y(1), y'(1) (t-derivative) for data (y(0), y'(0)) = (kappa, 1)."""
    rtD = cmath.sqrt(4*N*N*c0 - c1*c1)
    lam = 4*N*N*L2/(rtD*rtD)
    nu = cmath.sqrt(lam + 1)
    s0, s1 = c1/rtD, (2*N*N + c1)/rtD
    disc = cmath.sqrt(c1*c1 - 4*N*N*c0)
    tp, tm = (-c1 + disc)/(2*N*N), (-c1 - disc)/(2*N*N)
    for tt in (tp, tm):
        assert not (abs(tt.imag) < 1e-12 and 0 <= tt.real <= 1), 'root of q on [0, 1]'
    lp, lm = cmath.log((1 - tp)/(-tp)), cmath.log((1 - tm)/(-tm))
    Phi = (lp - lm)/(N*N*(tp - tm))
    E = cmath.exp(1j*nu*rtD*Phi/2)                 # E(1)/E(0)
    r0 = cmath.sqrt(1 + s0*s0)
    r1 = r0*cmath.exp((lp + lm)/2)                 # sqrt(1 + s1^2), continued
    Yp0, Ym0 = (s0 + 1j*nu)/r0, (s0 - 1j*nu)/r0
    dYp0 = dYm0 = -lam/r0**3
    Yp1, Ym1 = (s1 + 1j*nu)*E/r1, (s1 - 1j*nu)/(E*r1)
    dYp1, dYm1 = -lam*E/r1**3, -lam/(E*r1**3)
    dsdt = 2*N*N/rtD
    A, B = np.linalg.solve(np.array([[Yp0, Ym0], [dYp0*dsdt, dYm0*dsdt]]),
                           np.array([kappa, 1.0], dtype=complex))
    return A*Yp1 + B*Ym1, (A*dYp1 + B*dYm1)*dsdt


def principal_sqrt_differs(N, c1, c0):
    """True where the principal sqrt(1+s^2) at t = 1 is minus the one continued from t = 0."""
    rtD = cmath.sqrt(4*N*N*c0 - c1*c1)
    s0, s1 = c1/rtD, (2*N*N + c1)/rtD
    disc = cmath.sqrt(c1*c1 - 4*N*N*c0)
    tp, tm = (-c1 + disc)/(2*N*N), (-c1 - disc)/(2*N*N)
    r1 = cmath.sqrt(1 + s0*s0)*cmath.exp((cmath.log((1 - tp)/(-tp)) + cmath.log((1 - tm)/(-tm)))/2)
    return abs(r1 + cmath.sqrt(1 + s1*s1)) < 1e-9*abs(r1)


def c_closed(u, ell, kappa=0.0, qf=QF):
    N, c1, c0 = onshell(u, qf)
    y, yp = closed_form(N, c1, c0, ell*(ell + 2), kappa)
    return (1j*PI**2*qf*qf*yp/(N*y)).real


# ---------------------------------------------------------------------------
# independent integrator; vectorized over arrays of (N, c1, c0, kappa)
def rk4(N, c1, c0, L2, kappa, n=20000):
    """Returns y(1), y'(1), and Int_0^1 [L2 Im(N) |y|^2 - Im(q^2/N) |y'|^2] dt."""
    N, c1, c0, kappa = [np.asarray(v, dtype=complex) for v in np.broadcast_arrays(N, c1, c0, kappa)]
    q = lambda t: N*N*t*t + c1*t + c0

    def f(t, y, p):
        qt = q(t)
        yp = p/qt**2
        return yp, -N*N*L2*y, L2*N.imag*np.abs(y)**2 - (qt**2/N).imag*np.abs(yp)**2

    y, p, I = kappa.copy(), c0**2 + 0j, np.zeros(N.shape)
    h = 1.0/n
    for k in range(n):
        t = k*h
        a1 = f(t, y, p)
        a2 = f(t + h/2, y + h/2*a1[0], p + h/2*a1[1])
        a3 = f(t + h/2, y + h/2*a2[0], p + h/2*a2[1])
        a4 = f(t + h, y + h*a3[0], p + h*a3[1])
        y = y + h/6*(a1[0] + 2*a2[0] + 2*a3[0] + a4[0])
        p = p + h/6*(a1[1] + 2*a2[1] + 2*a3[1] + a4[1])
        I = I + h/6*(a1[2] + 2*a2[2] + 2*a3[2] + a4[2])
    return y, p/q(1.0)**2, I


# ---------------------------------------------------------------------------
def symbolic_solutions():
    s, nu, E = sp.symbols('s nu E')
    Eexp = ((s - sp.I)/(s + sp.I))**(nu/2)
    assert sp.simplify(sp.diff(Eexp, s)/Eexp - sp.I*nu/(1 + s**2)) == 0, "E'/E"
    D = lambda g: sp.diff(g, s) + sp.diff(g, E)*sp.I*nu*E/(1 + s**2)
    Yp = (s + sp.I*nu)/sp.sqrt(1 + s**2)*E
    Ym = (s - sp.I*nu)/sp.sqrt(1 + s**2)/E
    for name, Y, Epow in (('Y_+', Yp, E), ('Y_-', Ym, 1/E)):
        assert sp.simplify(D((1 + s**2)**2*D(Y)) + (nu**2 - 1)*Y) == 0, name + ' does not solve the equation'
        assert sp.simplify(D(Y) + (nu**2 - 1)*Epow/(1 + s**2)**sp.Rational(3, 2)) == 0, name + "'"
    W = sp.simplify((1 + s**2)**2*(Yp*D(Ym) - Ym*D(Yp)))
    assert sp.simplify(W + 2*sp.I*nu*(nu**2 - 1)) == 0, 'Wronskian: %s' % W
    print('    [ok] Y_pm solve ((1+s^2)^2 Y\')\' + (nu^2-1) Y = 0 for symbolic nu;')
    print('         weighted Wronskian = -2 i nu (nu^2 - 1)')


def symbolic_substitution():
    t, N, c0, c1, L, S = sp.symbols('t N c_0 c_1 L S')
    q = N**2*t**2 + c1*t + c0
    Delta = 4*N**2*c0 - c1**2
    st = (2*N**2*t + c1)/sp.sqrt(Delta)
    assert sp.simplify(1 + st**2 - 4*N**2*q/Delta) == 0
    # a second-order operator identity is fixed by its action on 1, S, S^2; S^3 is a spare
    for k in range(4):
        Y = S**k
        lhs = sp.diff(q**2*sp.diff(Y.subs(S, st), t), t) + N**2*L**2*Y.subs(S, st)
        rhs = (Delta/4*(sp.diff((1 + S**2)**2*sp.diff(Y, S), S) + 4*N**2*L**2/Delta*Y)).subs(S, st)
        assert sp.simplify(lhs - rhs) == 0, 'substitution fails on S^%d' % k
    print('    [ok] s = (2 N^2 t + c_1)/sqrt(Delta) maps the mode equation to nu^2 = 1 + 4 N^2 L^2/Delta')


def numerical_agreement():
    cases = []
    for u in (0.9, 0.4, 0.068, -0.3, -0.8):
        for ell, kap in ((2, 0.0), (5, 0.2 - 0.1j), (10, -0.05j)):
            cases.append(('saddle u = %+.3f' % u, onshell(u), ell, kap))
    for N, r in ((2.9 + 0.07j, 0.0808), (3.2 - 0.15j, 0.7), (1.7 + 0.4j, 0.3), (4.5 + 0.2j, 0.55), (3.3 - 0.2j, 1.2),
                 (1.4 - 0.2j, 0.0808), (1.2 - 0.3j, 0.0808)):
        for ell, kap in ((2, 0.0), (3, 0.3j), (5, 0.0)):
            cases.append(('N = %s, r = %g' % (N, r), offshell(N, r), ell, kap))
    # one vectorized RK4 call for all cases
    arr = lambda k: np.array([c[1][k] for c in cases])
    L2 = np.array([c[2]*(c[2] + 2.0) for c in cases])
    yn, ypn, _ = rk4(arr(0), arr(1), arr(2), L2, np.array([c[3] for c in cases]))
    worst = 0.0
    for i, (name, (N, c1, c0), ell, kap) in enumerate(cases):
        y, yp = closed_form(N, c1, c0, ell*(ell + 2), kap)
        err = max(abs(y - yn[i])/abs(yn[i]), abs(yp - ypn[i])/abs(ypn[i]))
        worst = max(worst, err)
        assert err < 1e-8, 'closed form against RK4 at %s, l = %d: %.2e' % (name, ell, err)
    # the continuation of sqrt(1+s^2) is exercised: in some cases the principal value at t = 1
    # has the opposite sign, and using it would flip the sign of y(1)
    flips = sum(principal_sqrt_differs(*c[1]) for c in cases)
    assert flips >= 3, 'no case tests the continuation of sqrt(1+s^2)'
    print('    [ok] %d cases (15 on the saddle, %d off-shell with complex nu): worst relative difference %.1e;'
          % (len(cases), len(cases) - 15, worst))
    print('         in %d of them the principal sqrt(1+s^2) at t = 1 is not the continued one' % flips)


def F(N, r, qf=QF):
    """i S_eff at a = -1, hbar = 1, through eq:mapping."""
    X, A = N + 1j*r, r*(2 - r)
    C = -2j*PI**2*r*(6 - 6*r + 2*r*r)
    return 1j*(PI**2*(X**3/2 - 3*X*(qf + A - 2) - 3*(qf - A)**2/(2*X)) + C)


def paper_numbers():
    c = c_closed(1 - 2*0.3, 2)
    print('    c_2(r = 0.3) = %.4f' % c)
    assert abs(c - 159.19) < 0.005
    for ell in (2, 3, 5, 10):
        for qf in (4.0, 10.0, 40.0):
            want = -PI**2*ell*(ell + 1)*(ell + 2)*qf/(qf + ell*(ell + 2))
            got = c_closed(-1 + 1e-7, ell, qf=qf)
            assert abs(got/want - 1) < 1e-5, (ell, qf, got, want)
            assert abs(c_closed(1 - 1e-7, ell, qf=qf)/want + 1) < 1e-5
    print('    [ok] Hartle-Hawking spectrum recovered as u -> -1, and its negative as u -> +1')
    det = lambda N, r: closed_form(*offshell(N, r), 8.0)[0]
    for r, seed, sad, fz, fs in ((0.08081, 2.904 + 0.070j, 3 + 1j*(1 - 2*0.08081), 0.821, -21.842),
                                 (0.70, 3.162 - 0.150j, 3 - 0.4j, None, None)):
        z = seed
        for _ in range(30):
            y0 = det(z, r)
            dy = (det(z + 1e-6, r) - det(z - 1e-6, r))/2e-6
            z = z - y0/dy
        ex = F(z, r).real - F(sad, r).real
        print('    r = %.5f: zero of y_2(1;N) at N = %.4f%+.4fi, |y/y\'| = %.1e, Re F excess %+.3f'
              % (r, z.real, z.imag, abs(y0/dy), ex))
        assert abs(z - seed) < 2e-3 and abs(y0/dy) < 1e-10
        if fz is None:
            assert abs(ex - 0.26) < 0.006
        else:
            assert abs(F(z, r).real - fz) < 0.01 and abs(F(sad, r).real - fs) < 0.01
    print('    [ok] the two quadrupole zeros quoted in section sec:zeros, from the closed form')


def boundary_identity():
    us = np.array([-0.9, -0.5, -0.1, 0.0, 0.3, 0.7])
    worst, n, worst_cf = 0.0, 0, 0.0
    for qf in (4.0, 10.0):
        N = np.sqrt(qf - 1) + 1j*us
        c1, c0 = -2j*us*N, 1 - us*us
        for ell in (2, 5, 10):
            L = np.sqrt(ell*(ell + 2))
            states = [('b = 0.03', -0.03j + 0*us), ('b = 1', -1j + 0*us),
                      ('gamma = 0.3', -0.3j/(2*PI**2*c0*L)), ('gamma = 1', -1j/(2*PI**2*c0*L)),
                      ('complex', 0.4 - 0.2j + 0*us), ('control', +0.3j + 0*us)]
            # one vectorized RK4 call for the six states
            B = np.array([b for _, b in states])
            Y, YP, II = rk4(N[None, :], c1[None, :], c0[None, :], ell*(ell + 2),
                            2*PI**2*c0[None, :]**2*B/N[None, :], n=12000)
            for j, (name, beta) in enumerate(states):
                kap = 2*PI**2*c0**2*beta/N
                y, yp, I = Y[j], YP[j], II[j]
                c = (1j*PI**2*qf*qf*yp/(N*y)).real
                lhs = c*np.abs(y)**2
                bdy = 2*PI**4*c0.real**4*beta.imag/np.abs(N)**2
                bulk = PI**2*I
                scale = np.abs(lhs) + np.abs(bdy) + np.abs(bulk)
                worst = max(worst, float(np.max(np.abs(lhs - bdy - bulk)/scale)))
                assert np.max(np.abs(lhs - bdy - bulk)/scale) < 1e-7, (qf, ell, name)
                # the closed form gives the same exponent
                cf = np.array([c_closed(u, ell, k, qf) for u, k in zip(us, kap)])
                worst_cf = max(worst_cf, float(np.max(np.abs(cf/c - 1))))
                assert np.max(np.abs(cf/c - 1)) < 1e-7, (qf, ell, name)
                # signs
                assert np.all(np.sign(bdy) == np.sign(beta.imag)), 'boundary term'
                nz = us != 0
                assert np.all(np.sign(bulk[nz]) == np.sign(us[nz])), 'bulk term'
                assert abs(bulk[~nz][0]) < 1e-9*scale[~nz][0], 'bulk term at u = 0'
                i0 = int(np.where(~nz)[0][0])
                chalf = 2*PI**4*beta[i0].imag/((qf - 1)*abs(y[i0])**2)
                assert abs(c[i0]/chalf - 1) < 1e-7, 'eq:chalf'
                if name == 'control':
                    assert c[i0] > 0
                else:
                    assert np.all(c[us <= 0] < 0), 'unstable at u <= 0: %s, l = %d, q_f = %g' % (name, ell, qf)
                n += len(us)
    print('    [ok] %d cases: identity to %.1e; closed form against RK4 to %.1e' % (n, worst, worst_cf))
    print('         boundary term has the sign of Im(beta_phi), the integral the sign of u,')
    print('         c_l < 0 on u <= 0 for every normalizable state, and u = 0 reproduces eq:chalf')


def exact_onshell_and_c0():
    """Verify the exact single-line c_l(u) formula, eq:generalT-eq:vacone,
    the two-line Dirichlet monotonicity proof, eq:c0closed, and eq:robinzero."""
    import cmath as _cm
    s, u_s, nu_s = sp.symbols('s u nu', real=True)
    # 1. Exact c_0 integral in eq:c0closed
    F_s = sp.integrate(1/(1 + s**2)**2, s)
    sf_s = sp.symbols('s_f', positive=True)
    re_part = sp.simplify(F_s.subs(s, sf_s) - F_s.subs(s, 0))
    im_part = sp.simplify(F_s.subs(s, 0) - F_s.subs(s, -sp.I*u_s))
    assert sp.simplify(re_part - (sf_s/(sf_s**2 + 1) + sp.atan(sf_s))/2) == 0
    assert sp.simplify(im_part - sp.I*(u_s/(1 - u_s**2) + sp.atanh(u_s))/2) == 0
    # 2. Two-line Dirichlet monotonicity proof: d/du ln|tau_D(u)| = 2 nu (nu^2-1)/[(1-u^2)(nu^2-u^2)]
    dlog = sp.diff(sp.log((nu_s - u_s)/(nu_s + u_s)) + nu_s*sp.log((1 + u_s)/(1 - u_s)), u_s)
    assert sp.simplify(dlog - 2*nu_s*(nu_s**2 - 1)/((1 - u_s**2)*(nu_s**2 - u_s**2))) == 0
    # 2b. Symbolic derivation of eq:rhogeneral and its large-L limit -(1 - rho)/(1 + rho)
    sf_g, kap_g, L_g, rho_g = sp.symbols('s_f kappa L rho')
    r0_g = sp.sqrt(1 - u_s**2)
    L2_g = nu_s**2 - 1
    N_g = sf_g + sp.I*u_s
    M_g = sp.Matrix([[sp.I*(nu_s - u_s)/r0_g, -sp.I*(nu_s + u_s)/r0_g],
                     [-L2_g*N_g/r0_g**3, -L2_g*N_g/r0_g**3]])
    sol_g = M_g.LUsolve(sp.Matrix([kap_g, 1]))
    tau0_printed = (nu_s - u_s - sp.I*N_g*kap_g*L2_g/(1 - u_s**2))/(
        nu_s + u_s + sp.I*N_g*kap_g*L2_g/(1 - u_s**2))
    assert sp.simplify(sol_g[1]/sol_g[0] - tau0_printed) == 0
    term_L = L_g/(rho_g + u_s/L_g)
    lim_L = sp.limit(((sp.sqrt(L_g**2 + 1) - u_s - term_L)/(
        sp.sqrt(L_g**2 + 1) + u_s + term_L)) + (1 - rho_g)/(1 + rho_g), L_g, sp.oo)
    assert sp.simplify(lim_L) == 0
    # 3. Exact single-line c_l(u) formula (evaluating printed eq:rhogeneral directly on general kappa)
    def tau0_from_kappa(u, ell, kap, N):
        nu = ell + 1
        L2 = ell*(ell + 2)
        return (nu - u - 1j*N*kap*L2/(1 - u*u))/(nu + u + 1j*N*kap*L2/(1 - u*u))

    def c_exact(u, ell, tau0, qf=QF):
        nu = ell + 1
        L2 = ell*(ell + 2)
        sf = np.sqrt(qf - 1.0)
        E2 = ((1 - u)/(1 + u))**nu * _cm.exp(2j*nu*np.arctan(sf))
        tau = tau0 / E2
        return -PI**2*L2*nu*qf*(1 - abs(tau)**2)/abs((sf + 1j*nu) + (sf - 1j*nu)*tau)**2
    worst = 0.0
    for qf in (4.0, 10.0, 40.0):
        sf = np.sqrt(qf - 1.0)
        for u in (-0.7, -0.2, 0.0, 0.2, 0.7):
            N = sf + 1j*u
            for ell in (2, 3, 5, 10):
                nu = ell + 1
                L2 = ell*(ell + 2)
                L = np.sqrt(L2)
                # General complex kappa via printed eq:rhogeneral
                for kap_c in (0.0, 0.3 - 0.2j, -0.05j, 1.4 + 0.7j):
                    worst = max(worst, abs(c_exact(u, ell, tau0_from_kappa(u, ell, kap_c, N), qf)
                                           - c_closed(u, ell, kap_c, qf)))
                # Fixed width b = 0.025 (checking both eq:rhogeneral and reduced form)
                b = 0.025
                Bu = 2*PI**2*b*L2*(1 - u*u)
                kap_b = -2j*PI**2*b*(1 - u*u)**2/N
                assert abs(tau0_from_kappa(u, ell, kap_b, N) - (nu - u - Bu)/(nu + u + Bu)) < 1e-14
                worst = max(worst, abs(c_exact(u, ell, tau0_from_kappa(u, ell, kap_b, N), qf)
                                       - c_closed(u, ell, kap_b, qf)))
                # Vacuum gamma = 0.3, 1.0, 3.0 (checking both eq:rhogeneral and reduced form)
                for g in (0.3, 1.0, 3.0):
                    kap_g_v = -1j*g*(1 - u*u)/(L*N)
                    assert abs(tau0_from_kappa(u, ell, kap_g_v, N) - (nu - g*L - u)/(nu + g*L + u)) < 1e-14
                    worst = max(worst, abs(c_exact(u, ell, tau0_from_kappa(u, ell, kap_g_v, N), qf)
                                           - c_closed(u, ell, kap_g_v, qf)))
    assert worst < 1e-9, 'exact single-line formula mismatch: %.2e' % worst
    # 4. Exact q_f-independent vacuum thresholds eq:vacone match tab:vacuum
    tab_want = {2: 0.46900, 3: 0.40170, 5: 0.31819, 10: 0.21739, 20: 0.13950, 40: 0.08542, 80: 0.05059}
    for ell, want in tab_want.items():
        nu, L = ell + 1, np.sqrt(ell*(ell + 2))
        lo, hi = 1e-9, 0.999
        for _ in range(80):
            mid = 0.5*(lo + hi)
            if (mid + L - nu)*((1 + mid)/(1 - mid))**nu < nu + L + mid:
                lo = mid
            else:
                hi = mid
        u_star = 0.5*(lo + hi)
        assert abs(u_star - want) < 1e-5, (ell, u_star, want)
        scale = PI**2*ell*(ell + 1)*(ell + 2)
        assert abs(c_exact(u_star, ell, (nu - L - u_star)/(nu + L + u_star), 10.0)) < 1e-12*scale*10.0
        assert abs(c_exact(u_star, ell, (nu - L - u_star)/(nu + L + u_star), 40.0)) < 1e-12*scale*40.0
    # 5. Off-shell determinant zero condition eq:robinzero at r = 0.08081, q_f = 10
    r = 0.08081
    det = lambda N: closed_form(*offshell(N, r), 8.0)[0]
    z = 2.904 + 0.070j
    for _ in range(25):
        y0 = det(z)
        dy = (det(z + 1e-6) - det(z - 1e-6))/2e-6
        z = z - y0/dy
    N, c1, c0 = offshell(z, r)
    rtD = _cm.sqrt(4*N*N*c0 - c1*c1)
    nu = _cm.sqrt(1 + 4*N*N*8.0/(rtD*rtD))
    s0, s1 = c1/rtD, (2*N*N + c1)/rtD
    disc = _cm.sqrt(c1*c1 - 4*N*N*c0)
    tp, tm = (-c1 + disc)/(2*N*N), (-c1 - disc)/(2*N*N)
    Phi = (_cm.log((1 - tp)/(-tp)) - _cm.log((1 - tm)/(-tm)))/(N*N*(tp - tm))
    lhs = ((s1 - 1j*nu)/(s1 + 1j*nu))*((s0 + 1j*nu)/(s0 - 1j*nu))
    rhs = _cm.exp(1j*nu*rtD*Phi)
    assert abs(lhs - rhs) < 1e-10, 'eq:robinzero mismatch: %.2e' % abs(lhs - rhs)
    print('    [ok] eq:c0closed, 2-line Dirichlet monotonicity, exact c_l(u) (worst %.1e),' % worst)
    print('         eq:vacone (all 7 multipoles), and eq:robinzero (%.1e)' % abs(lhs - rhs))


def exact_extensions():
    """Verify exact |u| > 1 root sqrt(3 + 2*sqrt(3)) of c_2 and near-HH power laws of P(N)^2."""
    u_s = sp.Symbol('u', positive=True)
    # 1. Exact |u| > 1 root of c_2(u) = 0: (3 - u)(u + 1)^3 = (3 + u)(u - 1)^3 <=> u^4 - 6 u^2 - 3 = 0
    poly = sp.simplify((3 - u_s)*(u_s + 1)**3 - (3 + u_s)*(u_s - 1)**3)
    assert sp.simplify(poly + 2*(u_s**4 - 6*u_s**2 - 3)) == 0
    u_root = float(sp.sqrt(3 + 2*sp.sqrt(3)))
    for qf in (10.0, 40.0):
        assert abs(c_closed(u_root, 2, 0.0, qf)) < 1e-10
        assert abs(c_closed(-u_root, 2, 0.0, qf)) < 1e-10
    # 2. Near-Hartle-Hawking power laws of P(N)^2 at r = 1.2 (sec:direct):
    # P(N)^2 ~ (N - N_bar)^((l+2)/2) for Dirichlet and fixed-b, and (N - N_bar)^(l/2) for vacuum-type states
    r_v = 1.2; N_hh = 3.0 - 1j
    for ell in (2, 3, 5):
        L2 = ell*(ell + 2); L = np.sqrt(L2)
        for kind, exp_want in (('dir', 0.5*(ell + 2)), ('fix', 0.5*(ell + 2)), ('vac', 0.5*ell)):
            vals = []
            for eps in (1e-4, 2e-5):
                Nv = N_hh + eps
                _, c1, c0 = offshell(Nv, r_v, 10.0)
                kap = 0.0 if kind == 'dir' else (-2j*PI**2*c0**2/Nv if kind == 'fix' else -1j*c0/(L*Nv))
                yv, _ = closed_form(Nv, c1, c0, L2, kap)
                P2 = (2*PI**2*c0**2/Nv)/(2j*PI*yv) if kind == 'dir' else kap/yv
                vals.append(abs(P2))
            slope = np.log(vals[0]/vals[1])/np.log(5.0)
            assert abs(slope - exp_want) < 5e-3, (ell, kind, slope, exp_want)
    print('    [ok] exact |u| > 1 root sqrt(3 + 2*sqrt(3)) = %.6f of c_2 and near-HH P(N)^2 exponents'
          % u_root)
    # 3. Higher-width enclosed zeros for the mode vacuum gamma = 1 at l = 3, 5 (sec:direct)
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import thimble_zero_defence as tzd
    want_vac = {(0.90, 3): -6.83, (0.90, 5): 3.09,
                (1.20, 3): 8.73,  (1.20, 5): 3.88,
                (2.00, 3): 2.54,  (2.00, 5): -1.18}
    xs = np.linspace(1.2, 5.0, 95)
    ys = np.linspace(-1.9, -0.005, 70)
    thimbles = {}
    for rv in (0.90, 1.20, 2.00):
        S, Sp, Np = tzd.Seff(rv, QF)
        Fp = lambda z, Sp=Sp: 1j*Sp(z)
        sad = tzd.saddles(rv, QF)[tzd.contributing(rv)]
        h_eig = 1j*(S(sad + 1e-5) - 2*S(sad) + S(sad - 1e-5))/1e-10
        d = np.exp(0.5j*(np.pi - np.angle(h_eig)))
        if d.real < 0:
            d = -d
        leg_r = list(tzd.descend(sad + 1e-3*d, Fp, Np, sad)[0])
        leg_l = list(tzd.descend(sad - 1e-3*d, Fp, Np, sad)[0])
        th = leg_l[::-1] + [sad] + leg_r
        loop = np.array([0.01 + 0j, th[-1].real + 0j] + th[::-1] + [0.01 + 0j])
        thimbles[rv] = (S, sad, loop)
    for (rv, ell), want_ex in sorted(want_vac.items()):
        L2_v = ell*(ell + 2); L_v = np.sqrt(L2_v)
        def y_vac_s(Nv):
            _, c1s, c0s = offshell(Nv, rv, QF)
            return closed_form(Nv, c1s, c0s, L2_v, -1j*c0s/(L_v*Nv))[0]
        Fg = np.empty((len(xs), len(ys)))
        for ix, xv in enumerate(xs):
            for iy, yv in enumerate(ys):
                try:
                    Fg[ix, iy] = abs(y_vac_s(xv + 1j*yv))
                except Exception:
                    Fg[ix, iy] = 1e9
        loc = ((Fg[1:-1, 1:-1] < 0.08) &
               (Fg[1:-1, 1:-1] < Fg[:-2, 1:-1]) & (Fg[1:-1, 1:-1] < Fg[2:, 1:-1]) &
               (Fg[1:-1, 1:-1] < Fg[1:-1, :-2]) & (Fg[1:-1, 1:-1] < Fg[1:-1, 2:]))
        zs = []
        for ix, iy in zip(*np.nonzero(loc)):
            z = float(xs[ix + 1]) + 1j*float(ys[iy + 1])
            for _ in range(25):
                try:
                    f0 = y_vac_s(z); df = (y_vac_s(z + 1e-6) - y_vac_s(z - 1e-6))/2e-6
                    z -= f0/df
                except Exception:
                    break
            if 1.0 <= z.real <= 6.0 and z.imag < 0 and abs(y_vac_s(z)) < 1e-10:
                if all(abs(z - z0) > 1e-3 for z0 in zs):
                    zs.append(z)
        S, sad, loop = thimbles[rv]
        ex_list = [(1j*S(z)).real - (1j*S(sad)).real
                   for z in zs if abs(np.sum(np.angle((loop[1:] - z)/(loop[:-1] - z)))) > 3.0]
        got_ex = max(ex_list)
        assert abs(got_ex - want_ex) < 0.01, (rv, ell, got_ex, want_ex)
    print('    [ok] higher-width gamma = 1 enclosed zeros verified: +3.09, +8.73, +3.88, +2.54 (-6.83, -1.18)')


def main():
    print('=' * 74)
    print('Closed-form mode functions and the boundary-term identity')
    print('=' * 74)
    print('(1) the elementary solutions, symbolically')
    symbolic_solutions()
    print('(2) the change of variable, symbolically')
    symbolic_substitution()
    print('(3) closed form against direct integration')
    numerical_agreement()
    print('(4) numbers quoted in the paper')
    paper_numbers()
    print('(5) the boundary-term identity for Robin data')
    boundary_identity()
    print('(6) exact single-line c_l(u), c_0, eq:vacone, and eq:robinzero')
    exact_onshell_and_c0()
    print('(7) exact |u| > 1 root of c_2 and near-HH prefactor scaling')
    exact_extensions()
    print()
    print('ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
