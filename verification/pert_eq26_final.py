# Exact analytic derivation of eq:closedform.
# Exact solutions of  [(1+z^2)^2 Y']' + l(l+2) Y = 0 :
#     Y_pm(z) = d/dz[ (z +- i)^{l+1} / (1+z^2)^{l/2} ]   (verified: both solve it).
# The (z - i) branch is regular at z=i  (Y ~ (z-i)^{l/2}, i.e. y(0)=0);
# the (z + i) branch carries the (z-i)^{-(l+2)/2} pole.
# On the HH saddle the mode problem lives on z in [i, -sf],  qf = sf^2 + 1, and
#     c_l = Re[ i pi^2 qf^2 (Y_reg'/Y_reg)|_{z=-sf} ].
import sympy as sp

z = sp.symbols('z')
sf = sp.symbols('s_f', positive=True)
pi = sp.pi
qf = sf**2 + 1

def derive(lval):
    Yreg = sp.diff((z-sp.I)**(lval+1)/(1+z**2)**sp.Rational(lval,2), z)
    # sanity: solves the ODE
    L = lval*(lval+2)
    assert sp.simplify(sp.diff((1+z**2)**2*sp.diff(Yreg,z),z) + L*Yreg) == 0
    D = sp.simplify(sp.diff(Yreg, z)/Yreg)          # Y'/Y
    Dm = sp.simplify(D.subs(z, -sf))
    c = sp.simplify(sp.re(sp.I*pi**2*qf**2*Dm))     # sf real -> re() is exact
    pred = -pi**2*lval*(lval+1)*(lval+2)*qf/(qf + L)
    return sp.simplify(c), sp.simplify(pred), sp.simplify(c - pred) == 0

print("Exact analytic c_l  vs  eq:closedform  [-pi^2 l(l+1)(l+2) qf/(qf+l(l+2))]:\n")
allok = True
results = {}
for lval in [2, 3, 4, 5, 10]:
    c, pred, ok = derive(lval)
    allok &= ok
    results[lval] = (c, pred)
    print(f"  l={lval:2d}:  c_l = {c}")
    print(f"         pred= {pred}     MATCH: {ok}")
print("\nALL MATCH:", allok)

# spot value: l=2 (Bianchi IX), qf=10  ->  should be -40 pi^2/3 = -131.5947...
c2, _, _ = derive(2)
print("\nl=2, qf=10:", sp.nsimplify(c2.subs(sf, 3)), "=", float(c2.subs(sf, 3)))


# ---------------------------------------------------------------- ASSERTIONS
# Assert that the analytic derivation matches eq:closedform for every l tested.
# 0 with "ALL MATCH: False" on stdout and was scored as a survivor.  There was
# also no success marker for the mutation harness to look for, so only crashes
# could be detected.  AST mutation testing scored this file 3/10.

# (1) The derivation matched eq:closedform for every l tested -- the headline claim.
assert allok, "exact c_l does not match eq:closedform for at least one l"
for lval, (c, pred) in results.items():
    assert sp.simplify(c - pred) == 0, f"c_l != eq:closedform at l={lval}"

# (2) The structure of the closed form, not just its value at sampled l:
#     c_l must be exactly -pi^2 l(l+1)(l+2) qf/(qf + l(l+2)) as a FUNCTION of
#     s_f, so it is pinned at two independent values of the final size.
for lval, (c, _pred) in results.items():
    L = lval*(lval+2)
    for _sf in (2, 3, 7):
        _qf = _sf**2 + 1
        _want = -pi**2*lval*(lval+1)*(lval+2)*_qf/(_qf + L)
        assert sp.simplify(c.subs(sf, _sf) - _want) == 0, \
            f"c_l(s_f={_sf}) != closed form at l={lval}"

# (3) The Bianchi IX spot value quoted in the paper, exactly.
assert sp.simplify(c2.subs(sf, 3) - sp.Rational(-40, 3)*pi**2) == 0, \
    "l=2, q_f=10 value is not -40 pi^2/3"

# (4) Sign and monotonicity: the no-boundary branch is Gaussian-suppressed for
#     every mode, and deeper for higher l at fixed q_f.
_vals = [float(results[l][0].subs(sf, 3)) for l in sorted(results)]
assert all(v < 0 for v in _vals), f"c_l not negative on the HH branch: {_vals}"
assert all(_vals[i] > _vals[i+1] for i in range(len(_vals)-1)), \
    f"c_l not decreasing with l at q_f=10: {_vals}"

# (5) The large-q_f limit is the known spectrum -pi^2 l(l+1)(l+2).
for lval, (c, _pred) in results.items():
    _lim = sp.limit(c, sf, sp.oo)
    assert sp.simplify(_lim + pi**2*lval*(lval+1)*(lval+2)) == 0, \
        f"large-q_f limit wrong at l={lval}: {_lim}"

# (6) The closed-form mode function of Feldbrugge, Lehners and Turok,
#     arXiv:1705.00192, Eq. (5), on the tunneling saddle N = s_f + i (H = 1):
#       F(t) = (1 + i/(Nt-i))^(l/2) (1 - i/(Nt-i))^(-(l+2)/2) (1 - i(l+1)/(Nt-i)).
#     Used WITHOUT their large-q_f expansion it gives +pi^2 l(l+1)(l+2) q_f/(q_f+l(l+2)),
#     minus the Hartle-Hawking value, at every q_f.  sec:closedform of the paper says so.
import mpmath as _mp
_mp.mp.dps = 40
for _l, _q in ((2, 10), (3, 10), (5, 3), (10, 400), (2, '1.5')):
    _q = _mp.mpf(_q); _N = _mp.sqrt(_q - 1) + 1j
    _F = lambda t: ((1 + 1j/(_N*t - 1j))**(_mp.mpf(_l)/2)*(1 - 1j/(_N*t - 1j))**(-(_mp.mpf(_l) + 2)/2)
                    *(1 - 1j*(_l + 1)/(_N*t - 1j)))
    _c = _mp.re(1j*_mp.pi**2*_q**2*_mp.diff(_F, 1)/(_N*_F(1)))
    _want = _mp.pi**2*_l*(_l + 1)*(_l + 2)*_q/(_q + _l*(_l + 2))
    assert abs(_c/_want - 1) < _mp.mpf(10)**-25, "FLT Eq. (5) does not give the closed form at l=%d" % _l
print("  FLT letter Eq. (5), unexpanded, gives -c_l^HH(q_f) at five (l, q_f) to 1e-25.")

print("\nASSERTIONS PASSED: exact c_l == eq:closedform for l=2,3,4,5,10, pinned at")
print("  three values of s_f; l=2,q_f=10 == -40pi^2/3 exactly; c_l<0 and")
print("  decreasing in l; large-q_f limit == -pi^2 l(l+1)(l+2).")
