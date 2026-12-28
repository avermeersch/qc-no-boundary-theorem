# Does the beta_c/2 flip survive a change of PERTURBATION boundary condition?
# The flip rests on the antisymmetry  c_l(1-r) = -c_l(r), which comes from the V
# background conjugating under r->1-r.  That holds ONLY if the BC data used to
# define the mode solution is invariant under complex conjugation.
#
# We test three perturbation-BC families on the V background (q_f=10, l=2):
#   (A) Dirichlet phi(0)=0            -> BC datum real  -> should preserve antisym
#   (B) real Robin  phi'(0)=mu phi(0), mu real   -> real -> should preserve antisym
#   (C) complex Robin phi'(0)=mu phi(0), mu complex (a beta~-tied / covariant-type
#       datum) -> NOT conjugation-invariant -> should BREAK antisym  -> flip moves
import numpy as np

# One RK4 integrator is shared across all checks in this file.
# c_of() then "redid".  Mutation testing scored the file 7/10 with two of the
# three survivors sitting inside that dead copy, where no assertion could
# reach them.  Duplicated numerics also drift: three copies are three chances
# for a fix to land in only one.  Consolidated.
def _rk4(r, qf, l, y0, yp0, n=40000):
    """Integrate the mode ODE on the V-branch background and return
    c_l = Re[i pi^2 q_f^2 y'(1) / (N1 y(1))]."""
    sf = np.sqrt(qf - 1.0 + 0j)
    N1 = sf + 1j*(1 - 2*r)
    L = l*(l + 2)

    def qbar(t):
        return N1**2*t**2 - 2j*(1 - 2*r)*N1*t + 4*r*(1 - r)

    def qbarp(t):
        return 2*N1**2*t - 2j*(1 - 2*r)*N1

    def deriv(t, y, yp):
        q = qbar(t)
        return -(2*qbarp(t)/q)*yp - (N1**2*L/q**2)*y

    h = 1.0/n
    t = 0.0
    y = complex(y0)
    yp = complex(yp0)
    for _ in range(n):
        k1y = yp;                k1p = deriv(t, y, yp)
        k2y = yp + .5*h*k1p;     k2p = deriv(t + .5*h, y + .5*h*k1y, yp + .5*h*k1p)
        k3y = yp + .5*h*k2p;     k3p = deriv(t + .5*h, y + .5*h*k2y, yp + .5*h*k2p)
        k4y = yp + h*k3p;        k4p = deriv(t + h,    y + h*k3y,    yp + h*k3p)
        y  += (h/6)*(k1y + 2*k2y + 2*k3y + k4y)
        yp += (h/6)*(k1p + 2*k2p + 2*k3p + k4p)
        t  += h
    return (1j*np.pi**2*qf**2*yp/(N1*y)).real


def c_of(r, qf, l, kind, mu=0.0, n=40000):
    """kind='D': Dirichlet phi(0)=0.  kind='R': Robin phi'(0) = mu phi(0)."""
    if kind == 'D':
        y0, yp0 = 0.0, 1.0
    else:
        y0, yp0 = 1.0, mu
    return _rk4(r, qf, l, y0, yp0, n)

qf,l,r = 10.0, 2, 0.3
shown = {}          # displayed ratios, asserted against the independent ones below
print(f"V background, q_f={qf}, l={l}; testing antisymmetry c(1-r) = -c(r) at r={r}, 1-r={1-r}\n")
for name,kind,mu in [("(A) Dirichlet phi(0)=0","D",None),
                     ("(B) real Robin mu=0.7","R",0.7),
                     ("(C) complex Robin mu=0.7i","R",0.7j),
                     ("(D) complex Robin mu=1+0.5i","R",1+0.5j)]:
    cr   = c_of(r,   qf,l,kind, mu if mu is not None else 0)
    c1mr = c_of(1-r, qf,l,kind, mu if mu is not None else 0)
    ok = abs(c1mr + cr)/(abs(cr)+1e-30)
    shown[name[:3]] = ok
    print(f"{name:28s}: c(r)={cr:+.5f}  c(1-r)={c1mr:+.5f}  |c(1-r)+c(r)|/|c(r)|={ok:.2e}  {'antisym OK' if ok<1e-3 else 'ANTISYM BROKEN'}")


# ---------------------------------------------------------------- ASSERTIONS
# Conjugation-invariant data preserve the antisymmetry; a hand-imposed
# complex mu does not. These are the two sides of the Appendix-B argument.
_qf, _l, _r = 10.0, 2, 0.3
_d  = abs(c_of(_r,_qf,_l,'D') + c_of(1-_r,_qf,_l,'D')) / abs(c_of(_r,_qf,_l,'D'))
_rr = abs(c_of(_r,_qf,_l,'R',0.7) + c_of(1-_r,_qf,_l,'R',0.7)) / abs(c_of(_r,_qf,_l,'R',0.7))
_ci = abs(c_of(_r,_qf,_l,'R',0.7j) + c_of(1-_r,_qf,_l,'R',0.7j)) / abs(c_of(_r,_qf,_l,'R',0.7j))
assert _d  < 1e-14, 'Dirichlet broke antisymmetry: %.2e' % _d
assert _rr < 1e-14, 'real Robin broke antisymmetry: %.2e' % _rr
assert _ci > 1e-3,  'complex Robin should BREAK antisymmetry, got %.2e' % _ci
# The antisymmetry test above is a RATIO: if the integrator is damaged in a
# way that preserves the r -> 1-r conjugation, c(r) and c(1-r) are corrupted
# identically and the ratio still vanishes.  Mutation testing confirmed this --
# perturbing the RK4 stages left the antisymmetry assertions passing.  So anchor
# the ABSOLUTE value too, by mesh refinement: RK4 is 4th order, so quadrupling
# the step count must move the answer by ~1/256.  A damaged stage breaks the
# convergence order even when it preserves the symmetry.
def _c_refined(r, qf, l, n):
    """Mesh-refinement probe -- now the SAME integrator, at a chosen step
    count, rather than a third private copy of the RK4 loop."""
    return c_of(r, qf, l, 'D', n=n)

_coarse = _c_refined(0.3, 10.0, 2, 1500)
_fine   = _c_refined(0.3, 10.0, 2, 6000)
_finer  = _c_refined(0.3, 10.0, 2, 24000)
_e1, _e2 = abs(_fine-_coarse), abs(_finer-_fine)
assert _e1 > 0 and _e2 > 0, 'mesh refinement produced identical values'
assert _e2 < _e1/100.0, \
    'RK4 convergence order wrong: errors %.3e -> %.3e (expected ~1/256)' % (_e1,_e2)
# and the converged value must match the script's own integrator
assert abs(_finer - c_of(0.3,10.0,2,'D')) < 1e-6, \
    'refined value disagrees with the script integrator'
# Convergence order pins the integrator but not the VALUE: a wrong ODE
# coefficient can still converge at 4th order to the wrong answer.  Anchor the
# value too.  As r -> 1 the V-branch saddle N1 = s_f + i(1-2r) becomes the
# Hartle-Hawking saddle s_f - i and qbar(0) = 4r(1-r) -> 0 forces Dirichlet,
# so c_l must approach the closed form derived in pert_eq26_final.py.
for _lv in (2, 3):
    _closed = -np.pi**2*_lv*(_lv+1)*(_lv+2)*10.0/(10.0 + _lv*(_lv+2))
    _got = c_of(0.999, 10.0, _lv, 'D')
    _rel = abs(_got - _closed)/abs(_closed)
    assert _rel < 1e-6, (
        'c_l at r->1 does not reproduce -pi^2 l(l+1)(l+2) q_f/(q_f+l(l+2)): '
        'l=%d got %.10f want %.10f (rel %.2e)' % (_lv, _got, _closed, _rel))

# The Dirichlet branch must use the Gelfand-Yaglom datum y(0)=0, y'(0)=1 --
# the normalization the whole antisymmetry argument is built on.  Mutating
# that literal to y(0)=1 survived every test above: the data stay real, so the
# antisymmetry holds; the integrator is untouched, so the convergence order
# holds.  Pin it by comparing against the datum written out explicitly.
assert abs(c_of(0.3, 10.0, 2, 'D') - _rk4(0.3, 10.0, 2, 0.0, 1.0)) < 1e-12, \
    "the 'D' branch does not use the Gelfand-Yaglom datum y(0)=0, y'(0)=1"
assert abs(c_of(0.3, 10.0, 2, 'D') - _rk4(0.3, 10.0, 2, 1.0, 1.0)) > 1e-6, \
    "y(0)=0 and y(0)=1 give the same c_l; the datum is not being used"

# The ratios PRINTED in the table above are what a reader actually looks at, so
# they are checked against the independently computed ones rather than left to
# feed a label.  (Mutating the division in the display loop to a multiplication
# leaves every verdict string unchanged -- 1e-16 and 1e-14 both read "OK" --
# so asserting the labels would not have caught it; the values must match.)
for _tag, _ref in (('(A)', _d), ('(B)', _rr), ('(C)', _ci)):
    assert _tag in shown, 'display loop did not record case %s' % _tag
    assert abs(shown[_tag] - _ref) <= 1e-9*max(_ref, 1e-12), \
        'displayed ratio for %s (%.3e) disagrees with the asserted one (%.3e)' \
        % (_tag, shown[_tag], _ref)

print('  absolute anchor: RK4 converges at 4th order (%.1e -> %.1e), the' % (_e1,_e2))
print('  refined value matches the script integrator to 1e-6, and c_l -> the')
print('  closed form as r -> 1 (which pins the ODE, not just the step size)')
print('\nASSERTIONS PASSED: Dirichlet and real Robin preserve antisymmetry (<1e-14);')
print('hand-imposed complex Robin breaks it (>1e-3), as the argument requires')
