# Explicit covariant-tying computation: does the beta~_c/2 stability flip survive
# when the perturbation BC is tied (covariantly, AMN 2410.19724) to the complex
# background Robin data, rather than freely set to phi(0)=0?
#
# RESULT: it does.  A covariant boundary condition is built from the background
# boundary geometry, so it inherits the background's r -> 1-r conjugation
#     mu(1-r) = mu(r)*
# which is the hypothesis of the antisymmetry c_l(1-r) = -c_l(r) (eq:antisym).
# The flip therefore stays pinned at r = 1/2 for ANY tying
# strength (for real couplings g).  Covariance with real couplings PROTECTS the
# result; it does not move it.  Purely imaginary Robin couplings give
# mu(1-r) = -mu(r)* and belong to the normalizable-state class of sec:twoparam.  Only a
# NON-covariant, hand-imposed complex mu (not tied to the background) breaks the
# antisymmetry -- see bc_scheme_check.py, cases (C) and (D).
#
# Model for the tied condition: a perturbation Robin condition
#     phi'(0) = mu(r) phi(0),   mu(r) = g * [ qbar'(0) / qbar(0) ]
# i.e. g times the background extrinsic curvature / initial expansion rate --
# exactly the geometric data a covariant boundary term couples to.  g in [0,1]
# dials the tying strength (g=0: Neumann; g=1: full extrinsic-curvature tying).
# mu(r) is COMPLEX and r-dependent, and DIVERGES as qbar(0) = 4r(1-r) -> 0 at
# r = 0,1, so it reduces to the regularity-forced Dirichlet condition at the
# endpoints (pinning the FLT and HH limits).
import numpy as np


def c_l(r, qf, l, y0, yp0):
    """Stability indicator c_l on the V-branch saddle, by RK4 on the mode ODE."""
    sf = np.sqrt(qf - 1.0 + 0j)
    N1 = sf + 1j * (1 - 2 * r)
    L = l * (l + 2)

    def qb(t):
        return N1**2 * t**2 - 2j * (1 - 2 * r) * N1 * t + 4 * r * (1 - r)

    def qbp(t):
        return 2 * N1**2 * t - 2j * (1 - 2 * r) * N1

    def dv(t, y, yp):
        q = qb(t)
        qp = qbp(t)
        return -(2 * qp / q) * yp - (N1**2 * L / q**2) * y

    n = 6000
    h = 1.0 / n
    t = 0.0
    y = complex(y0)
    yp = complex(yp0)
    for _ in range(n):
        k1y = yp;                  k1p = dv(t, y, yp)
        k2y = yp + .5 * h * k1p;   k2p = dv(t + .5 * h, y + .5 * h * k1y, yp + .5 * h * k1p)
        k3y = yp + .5 * h * k2p;   k3p = dv(t + .5 * h, y + .5 * h * k2y, yp + .5 * h * k2p)
        k4y = yp + h * k3p;        k4p = dv(t + h,      y + h * k3y,      yp + h * k3p)
        y  += (h / 6) * (k1y + 2 * k2y + 2 * k3y + k4y)
        yp += (h / 6) * (k1p + 2 * k2p + 2 * k3p + k4p)
        t  += h
    return (1j * np.pi**2 * qf**2 * yp / (N1 * y)).real


def mu_cov(r, g, qf):
    """Covariantly-tied Robin coefficient  mu = g * qbar'(0)/qbar(0).

    qbar'(0) = -2i(1-2r) N1  and  qbar(0) = 4r(1-r),  with N1 = s_f + i(1-2r).
    NOTE: N1 depends on q_f, so q_f does NOT cancel -- it must be passed in.
    """
    sf = np.sqrt(qf - 1.0 + 0j)
    N1 = sf + 1j * (1 - 2 * r)
    return g * (-2j * (1 - 2 * r) * N1) / (4 * r * (1 - r))


def cl_bc(r, qf, l, kind, g=0.0):
    """kind='D': Dirichlet phi(0)=0.  kind='R': covariantly-tied Robin."""
    if kind == 'D':
        return c_l(r, qf, l, 0.0, 1.0)
    return c_l(r, qf, l, 1.0, mu_cov(r, g, qf))


LAST_EXIT = (None, None, None)


def find_flip(qf, l, kind, g, lo=0.18, hi=0.83, iters=50):
    """Locate the stability flip by bisection.

    Bisection is used deliberately: a sign SCAN on a uniform grid fails here,
    because c_l vanishes *exactly* at r = 1/2, and a grid containing 0.5 has the
    sign change straddled by that exact zero (neither c[i]>0 & c[i+1]<0 nor the
    reverse ever holds).  Bisection on the product of signs has no such blind
    spot.  Returns None only if the bracket genuinely contains no sign change.

    The default bracket is deliberately ASYMMETRIC about 1/2: with a symmetric
    one (e.g. [0.2,0.8]) the very first midpoint is 0.5, so the routine would
    return the expected answer on step one without ever converging to it, and
    the agreement with 1/2 would be an artefact of the bracket rather than a
    measurement.  [0.18,0.83] has midpoint 0.505, so 1/2 must be found.
    """
    global LAST_EXIT
    flo, fhi = cl_bc(lo, qf, l, kind, g), cl_bc(hi, qf, l, kind, g)
    if flo == 0.0:
        LAST_EXIT = ('endpoint', -1, hi - lo)
        return lo
    if fhi == 0.0:
        LAST_EXIT = ('endpoint', -1, hi - lo)
        return hi
    if flo * fhi > 0:
        LAST_EXIT = ('no-bracket', -1, hi - lo)
        return None
    for it in range(iters):
        mid = 0.5 * (lo + hi)
        fmid = cl_bc(mid, qf, l, kind, g)
        if fmid == 0.0:
            # Only legitimate once the bracket has closed on mid; the caller
            # checks the iteration and the width, not just the value.
            LAST_EXIT = ('exact-mid', it, hi - lo)
            return mid
        if flo * fmid <= 0:
            hi, fhi = mid, fmid
        else:
            lo, flo = mid, fmid
    LAST_EXIT = ('converged', iters, hi - lo)
    return 0.5 * (lo + hi)


def antisym_residual(r, qf, l, kind, g):
    """Relative violation of c_l(1-r) = -c_l(r)."""
    a = cl_bc(r, qf, l, kind, g)
    b = cl_bc(1 - r, qf, l, kind, g)
    return abs(a + b) / abs(a)


def main():
    qf = 10.0
    print("Covariant boundary-condition tying on the V branch, q_f=%g." % qf)
    print("Claim under test: a covariantly-tied BC preserves the flip at r=1/2.\n")

    # ---- 1. mu(1-r) = mu(r)* : the hypothesis the whole argument rests on ----
    print("(1) Does the tied coefficient inherit the background conjugation?")
    print("    %-8s %-26s %-26s %10s" % ("r", "mu(r)", "mu(1-r)", "|mu(1-r)-mu(r)*|"))
    for r in [0.20, 0.30, 0.45, 0.48]:
        a, b = mu_cov(r, 1.0, qf), mu_cov(1 - r, 1.0, qf)
        print("    %-8.2f %-26s %-26s %10.1e"
              % (r, "%+.6f%+.6fj" % (a.real, a.imag),
                    "%+.6f%+.6fj" % (b.real, b.imag), abs(b - np.conj(a))))
    print("    => mu(1-r) = mu(r)* holds identically: the antisymmetry hypothesis is met.\n")

    # ---- 2. the exact grid the papers quote: l = 2,3 and g = 0.5,1 ----------
    print("(2) Antisymmetry residual |c(1-r)+c(r)|/|c(r)| at r=0.3, for the")
    print("    configuration in paper/companion.tex (l=2,3; g=0.5,1):")
    print("    %-6s %-8s %14s %14s %12s" % ("l", "g", "c(0.3)", "c(0.7)", "residual"))
    worst = 0.0
    for l in [2, 3]:
        for g in [0.5, 1.0]:
            a = cl_bc(0.3, qf, l, 'R', g)
            b = cl_bc(0.7, qf, l, 'R', g)
            res = abs(a + b) / abs(a)
            worst = max(worst, res)
            print("    %-6d %-8.1f %+14.6f %+14.6f %12.2e" % (l, g, a, b, res))
    print("    worst residual = %.2e  (paper quotes 1e-16)\n" % worst)

    # ---- 3. flip location vs tying strength --------------------------------
    print("(3) Flip location by bisection, as the tying strength g is dialled up:")
    print("    %-44s %18s %12s" % ("scheme", "flip r*", "|r*-1/2|"))
    fl = find_flip(qf, 2, 'D', 0.0)
    print("    %-44s %18.12f %12.1e" % ("Dirichlet phi(0)=0 (baseline)", fl, abs(fl - 0.5)))
    for g in [0.0, 0.3, 0.5, 0.6, 1.0]:
        fl = find_flip(qf, 2, 'R', g)
        tag = "covariant tying g=%.1f" % g + (" (Neumann)" if g == 0 else " (complex mu(r))")
        print("    %-44s %18.12f %12.1e" % (tag, fl, abs(fl - 0.5)))

    # ---- 4. q_f robustness (mu_cov now genuinely depends on q_f) ------------
    print("\n(4) q_f robustness at full tying g=1 (mu_cov depends on q_f via N1):")
    print("    %-10s %18s %12s" % ("q_f", "flip r*", "|r*-1/2|"))
    for q in [4.0, 10.0, 40.0]:
        fl = find_flip(q, 2, 'R', 1.0)
        print("    %-10.1f %18.12f %12.1e" % (q, fl, abs(fl - 0.5)))

    print("\nCONCLUSION: the flip stays at r = 1/2 to ~1e-16 for every tying strength")
    print("and every q_f tested, because the covariantly-tied mu inherits mu(1-r)=mu(r)*.")
    print("Covariance (with real couplings) PROTECTS the beta~_c/2 flip.  Contrast bc_scheme_check.py, where a")
    print("hand-imposed NON-covariant complex mu breaks the antisymmetry at the 1e-2 level.")


if __name__ == '__main__':
    main()


# ---------------------------------------------------------------- ASSERTIONS
def _assertions():
    qf = 10.0
    # mu inherits the background conjugation: mu(1-r) = mu(r)*
    for rr in [0.2, 0.3, 0.45]:
        a, bb = mu_cov(rr, 1.0, qf), mu_cov(1-rr, 1.0, qf)
        assert abs(bb - np.conj(a)) < 1e-12, 'mu(1-r) != mu(r)* at r=%g' % rr
    # antisymmetry residual on the grid the manuscripts quote
    for l in (2, 3):
        for gg in (0.5, 1.0):
            res = antisym_residual(0.3, qf, l, 'R', gg)
            assert res < 1e-14, 'antisymmetry broken: l=%d g=%.1f res=%.2e' % (l, gg, res)
    # flip pinned at 1/2 for every tying strength and every q_f
    for gg in (0.0, 0.3, 0.5, 0.6, 1.0):
        fl = find_flip(qf, 2, 'R', gg)
        assert fl is not None and abs(fl - 0.5) < 1e-12, 'flip moved at g=%.1f' % gg
    for q in (4.0, 10.0, 40.0):
        fl = find_flip(q, 2, 'R', 1.0)
        assert fl is not None and abs(fl - 0.5) < 1e-12, 'flip moved at q_f=%g' % q
    # the bracket must NOT be symmetric about 1/2, or the answer is an artefact
    import inspect
    d = inspect.signature(find_flip).parameters
    lo, hi = d['lo'].default, d['hi'].default
    assert abs((lo+hi)/2 - 0.5) > 1e-6, 'bracket midpoint is 0.5: result would be an artefact'

    # An asymmetric bracket is necessary but not sufficient: the zero test can
    # still fire, just later.  Require the exact-1/2 answer to have come from a
    # bracket that had already closed, and show the check bites by running the
    # symmetric bracket that produces the artefact.
    _f = find_flip(qf, 2, 'D', 0.0)
    _kind, _it, _w = LAST_EXIT
    assert abs(_f - 0.5) < 1e-15, 'Dirichlet flip moved off 1/2: %r' % _f
    # Here the zero test never fires: 50 halvings of [0.18,0.83] close the
    # bracket to 6e-16 and the answer is 0.5 - 1.7e-16, i.e. 1/2 reached by
    # convergence rather than returned by the bracket.
    assert _kind == 'converged' and _w < 1e-14, \
        ('the 1/2 result did not come from a closed bracket: exit %r'
         % (LAST_EXIT,))
    find_flip(qf, 2, 'D', 0.0, lo=0.17, hi=0.83)     # midpoint exactly 0.5
    assert LAST_EXIT[0] == 'exact-mid' and LAST_EXIT[1] == 0, \
        ('the symmetric-bracket control did not reproduce the artefact (%r): '
         'the asymmetry assertion is vacuous' % (LAST_EXIT,))
    print('  bisection exit: %s after %d iterations, bracket width %.1e, '
          'answer 1/2 %+.1e' % (_kind, _it, _w, _f - 0.5))
    print('  (the symmetric-bracket control fires the zero test at iteration '
          '0, so the asymmetry assertion is not vacuous)')

    # ---------------------------------------------------------------------
    # VALUE-LEVEL ANCHORS.
    #
    # Everything above tests a SYMMETRY: mu(1-r)=mu(r)*, c(1-r)=-c(r), and the
    # flip sitting at 1/2.  AST mutation testing showed that is not enough --
    # it scored 0/3, and the survivors were mutations to the saddle position
    # N1, to the RK4 weights (h/6 -> h/7), and to the mode ODE itself.  Each of
    # those corrupts BOTH sides of r -> 1-r identically, so every symmetry
    # above still holds and the flip still lands on 1/2.  The conclusion
    # "covariance protects the flip" would survive an arbitrarily wrong
    # integrator.  The assertions below pin the VALUES.

    # (a) As r -> 1 the V-branch saddle N1 = s_f + i(1-2r) becomes the
    #     Hartle-Hawking saddle s_f - i, and qbar(0) = 4r(1-r) -> 0 forces the
    #     Dirichlet condition.  So c_l must converge to the closed form derived
    #     analytically in pert_eq26_final.py.  This anchors the mode ODE, the
    #     RK4 integrator and N1 against an independent calculation.
    #     Done for l=2 only: each evaluation is a 6000-step RK4 integration, and
    #     one mode is enough to pin the ODE, the integrator and N1.
    l = 2
    closed = -np.pi**2*l*(l+1)*(l+2)*qf/(qf + l*(l+2))
    got = c_l(0.999, qf, l, 0.0, 1.0)
    rel = abs(got - closed)/abs(closed)
    assert rel < 1e-6, (
        'c_l at r->1 does not reproduce the closed form '
        '-pi^2 l(l+1)(l+2) q_f/(q_f+l(l+2)): l=%d got %.10f want %.10f '
        '(rel %.2e)' % (l, got, closed, rel))
    # and the approach is genuine convergence, not a coincidence
    assert abs(c_l(0.9999, qf, l, 0.0, 1.0) - closed) < abs(got - closed), \
        'c_l is not converging to the closed form as r -> 1 (l=%d)' % l

    # (b) The N1 used inside mu_cov must be the V-branch saddle, obtained here
    #     independently as a root of the saddle quartic rather than by reusing
    #     the same expression.  A sign flip in its imaginary part preserves
    #     every symmetry above but is caught here.
    for rr in (0.3, 0.45):
        A = rr*(2 - rr)
        # X^4 - 2X^2(q_f + A - 2) + (q_f - A)^2 = 0,  N = X - i r
        roots = np.roots([1, 0, -2*(qf + A - 2), 0, (qf - A)**2])
        cands = [z - 1j*rr for z in roots]
        want = max(cands, key=lambda z: z.real)          # V-branch, Re > 0
        implied = mu_cov(rr, 1.0, qf)*(4*rr*(1 - rr))/(-2j*(1 - 2*rr))
        assert abs(implied - want) < 1e-9, (
            'mu_cov is not built on the V-branch saddle at r=%g: implied %s, '
            'saddle quartic gives %s' % (rr, implied, want))

    print('\nASSERTIONS PASSED: mu(1-r)=mu(r)*; antisymmetry <1e-14 on the quoted grid;')
    print('flip = 1/2 for all g and all q_f; bisection bracket is asymmetric about 1/2;')
    print('c_l -> closed form as r->1 (anchors ODE, integrator and N1);')
    print('mu_cov is built on the V-branch root of the saddle quartic')

if __name__ == '__main__':
    _assertions()
