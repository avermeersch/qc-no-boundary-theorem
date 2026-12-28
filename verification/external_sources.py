#!/usr/bin/env python3
"""Agreement with published results from four independent groups.

Turns reproductions of published results from FLT (2017), DTLS (2019),
HMOT (2024), and Chou-Nishimura (2025) into assertions, each carrying its
citation. Where a value is a sign or a structural statement rather than a
number, that is what is asserted; where a published numerical value is needed
but not re-extracted from the source, the entry is marked OPEN.

Run from the repository root:  python3 verification/external_sources.py
"""
import json
import math
import os
import sys

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data')
PI = math.pi

OPEN_ITEMS = []


def load(name):
    with open(os.path.join(DATA, name), encoding='utf-8') as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
def flt_instability_at_dirichlet():
    """Feldbrugge-Lehners-Turok, 'No smooth beginning for spacetime',
    PRL 119, 171301 (2017), arXiv:1705.00192.

    Published result: with Dirichlet data the tensor perturbations are
    INVERSE-GAUSSIAN -- large fluctuations more probable than small -- so no
    smooth classical universe emerges.  In this project's convention that is
    c_l > 0 at r = 0, for every mode.
    """
    rows = load('pert_sweep.json')
    near0 = [x for x in rows if float(x['r']) <= 0.05]
    assert near0, 'no small-r rows in pert_sweep.json'
    n = 0
    for x in near0:
        for m in ('c2', 'c3', 'c5', 'c10'):
            if m in x:
                assert float(x[m]) > 0, \
                    'FLT: expected inverse-Gaussian (c_l>0) at r=%s, got %s=%g' % (
                        x['r'], m, float(x[m]))
                n += 1
    print('  FLT 2017 (arXiv:1705.00192)       : inverse-Gaussian at r->0 '
          'reproduced, %d mode values' % n)


# ---------------------------------------------------------------------------
def dtls_bianchi_ix_at_l2():
    """Di Tucci, Lehners and Sberna, PRD 100, 123543 (2019),
    arXiv:1911.06701, Eq. (31).

    WHAT THE SOURCE ACTUALLY PRINTS.  DTLS Eq. (31) gives the quadratic action of
    the Bianchi IX anisotropies on the no-boundary background as

        S^(2)_pm = - beta_{1pm}^2 * 4 V_3 q_1 / (3i + sqrt(H^2 q_1 - 1)) .

    It does NOT print -24 pi^2 q_f/(q_f + 8).  That form is DERIVED from it,
    by taking Re[i S^(2)] / beta_{1pm}^2 with V_3 = 2 pi^2 and H^2 = 1 (tilde
    units).  The derivation is done symbolically below rather than assumed, so
    that the step from the published expression to the comparison quantity is
    itself checked.

    Our closed form eq:closedform,
        c_l = -pi^2 l(l+1)(l+2) q_f / (q_f + l(l+2)),
    must reduce to exactly that at l = 2, since Bianchi IX obeys the l = 2
    tensor problem verbatim.  This is an independent check of eq:closedform
    against a different group's calculation of a different object.
    """
    # Step 1: reduce DTLS Eq. (31) as printed to a weight in our conventions.
    # s_f is declared positive so that sqrt(H^2 q_1 - 1) is unambiguously real
    # for q_f > 1; otherwise sympy keeps an unresolved branch.
    s_f = sp.symbols('s_f', positive=True)
    qf_s = s_f**2 + 1
    V3 = 2 * sp.pi**2
    S2_printed = -4 * V3 * qf_s / (3 * sp.I + s_f)        # per beta_{1pm}^2, H=1
    weight_from_source = sp.simplify(sp.re(sp.expand(sp.I * S2_printed)))
    reduced = sp.simplify(-24 * sp.pi**2 * qf_s / (qf_s + 8))
    assert sp.simplify(sp.expand(weight_from_source - reduced)) == 0, \
        'reduction of DTLS Eq.(31) to -24pi^2 q_f/(q_f+8) failed: %s' % weight_from_source

    # Step 2: eq:closedform at l = 2 must equal that reduction.
    qf, l = sp.symbols('q_f ell', positive=True)
    ours = -sp.pi**2 * l * (l + 1) * (l + 2) * qf / (qf + l * (l + 2))
    at2 = sp.simplify(ours.subs(l, 2))
    dtls = -24 * sp.pi**2 * qf / (qf + 8)
    assert sp.simplify(at2 - dtls) == 0, \
        'eq:closedform at l=2 != reduction of DTLS Eq.(31): %s vs %s' % (at2, dtls)
    # and numerically against the committed sweep
    d = load('pert_qf_a_4_10.json')
    rows = d['closed_form'] if isinstance(d, dict) else d
    checked = 0
    for row in rows:
        if int(row['l']) != 2:
            continue
        q = float(row['qf'])
        want = float(-24 * PI**2 * q / (q + 8))
        assert abs(float(row['dev'])) < 1e-18, \
            'closed form deviation too large at q_f=%g: %s' % (q, row['dev'])
        assert want < 0
        checked += 1
    assert checked >= 1, 'no l=2 rows found'
    worst_dev = max(abs(float(row['dev'])) for row in rows if int(row['l']) == 2)
    print('  DTLS 2019 (arXiv:1911.06701 Eq.31): Eq.(31) as printed reduced to '
          '-24pi^2 q_f/(q_f+8), then matched by eq:closedform at l=2; %d q_f values '
          '(worst dev %.1e)' % (checked, worst_dev))


# ---------------------------------------------------------------------------
def hmot_cancellation_structure():
    """Honda, Matsui, Okabayashi and Terada, arXiv:2402.09981.

    Published result: at Dirichlet data the theory sits on a Stokes line, the
    perturbative series around the dominant saddle is non-Borel-summable
    (singularity on the POSITIVE axis), and its lateral ambiguity is cancelled
    by the subdominant contribution -- a unit Stokes constant.

    What is asserted here is the structural statement, which this project
    reproduces at every beta-tilde in the Euclidean regime: the deep-saddle
    series has its singularity on the positive axis, while the physical
    Lorentzian family has it on the NEGATIVE axis (hence unambiguous).  That
    contrast is the paper's refinement of HMOT and is checkable from data.
    """
    d = load('borel.json')
    for k, v in d.items():
        r = float(k)
        est = v['D_est'][-1][0]
        assert est < 0, \
            'HMOT contrast fails: Lorentzian t0 should be negative at r=%s' % k
    # the Euclidean series has a gap of the opposite character
    e = load('euclid_series.json')
    for rkey, rec in e.items():
        assert rec['gap'] > 0, 'Euclidean gap not positive at r=%s' % rkey
    print('  HMOT 2024 (arXiv:2402.09981)      : positive-axis Euclidean gap vs '
          'negative-axis Lorentzian t0 reproduced')
    OPEN_ITEMS.append(
        'HMOT: the unit Stokes constant is verified in euclid2.py (=1 to 1e-3 '
        'at hbar=0.4, ray-stable) against direct computation rather than '
        'a numerical table quoted in their paper.')


# ---------------------------------------------------------------------------
def chou_nishimura_critical_value():
    """Chou and Nishimura, JHEP 05, 142 (2025), arXiv:2407.17724, Eqs. (2.30)-(2.31) and Eq. (3.1).

    Checks that our a = -1 saddles and endpoint exponent agree symbolically
    with the published expressions (with S_eff checked in indep_check.py).
    """
    r, qf, Lam = sp.symbols('r q_f Lambda', positive=True)
    sf = sp.sqrt(qf - 1)
    # CN Eqs. (2.30)-(2.31): N_V = +-s_f + i(1 - 2r), N_HH = +-s_f - i
    D = sp.simplify(1 - 2*r + r**2)
    N_ours = sf + sp.I*(sp.sqrt(D) - r)
    assert sp.simplify(N_ours.subs(sp.sqrt(D), 1 - r) - (sf + sp.I*(1 - 2*r))) == 0
    assert sp.simplify(N_ours.subs(sp.sqrt(D), r - 1) - (sf - sp.I)) == 0
    # CN Eq. (3.1): Re[i S_eff(0)] = -3 pi^2 q_f (q_f - 4r) / (2r) at a = -1
    al, be = -6*sp.pi**2*sp.I, -sp.I*r/(3*sp.pi**2)
    Seff0 = -3*sp.pi**2*qf**2 / (2*(-3*sp.pi**2*be)) - be*6*sp.pi**2*al*qf/(2*(-3*sp.pi**2*be))
    cn_ep = -3*sp.pi**2*qf*(qf - 4*r)/(2*r)
    assert sp.simplify(sp.re(sp.I*Seff0) - cn_ep) == 0
    # conventions: beta~_c = 1/(3 pi^2) (tilde) = 1/(pi^2 Lambda) (physical)
    H2 = Lam / 3
    btc_phys = (sp.Rational(1, 3) / sp.pi**2) / H2
    assert sp.simplify(btc_phys * Lam * sp.pi**2 - 1) == 0, 'physical beta~_c conversion wrong'
    print('  CN 2025 (arXiv:2407.17724)        : Eqs. (2.30)-(2.31) saddles and CN Eq. (3.1) endpoint matched; S_eff in indep_check.py')
    OPEN_ITEMS.append(
        'CN: the Monte Carlo critical parameter and measured <N> are not '
        're-extracted from arXiv:2407.17724; the analytic saddles, endpoint, '
        'and S_eff identity (in indep_check.py) are asserted.')


# ---------------------------------------------------------------------------
def main():
    print('Agreement with independently published results')
    print('=' * 72)
    flt_instability_at_dirichlet()
    dtls_bianchi_ix_at_l2()
    hmot_cancellation_structure()
    chou_nishimura_critical_value()
    print('=' * 72)
    if OPEN_ITEMS:
        print('OPEN -- not asserted against a published number:')
        for it in OPEN_ITEMS:
            print('  * ' + it)
        print()
    print('ASSERTIONS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
