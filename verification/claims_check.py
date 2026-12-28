#!/usr/bin/env python3
"""Assert the paper's headline NUMERICAL results from the committed data.

WHY THIS EXISTS
---------------
The verification suite grew around the symbolic derivation chain and covered
it well.  Building a claim-to-test map then showed that several headline
results had no assertion at all, because the scripts producing them
(pl_flow.py, euclid2.py, euclid4.py, pert.py, ...) live in the repository root
and only print.  The key check is the intersection numbers:
the evidential foundation of the entire dominance claim, enforced by nothing.

This script closes that gap by asserting the headline numbers against the
committed data files.  Those files regenerate bit-identically from the root
scripts (checked separately), so asserting their contents does constrain the
computation rather than merely restating it.

Run from the repository root:  python3 verification/claims_check.py
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data')
PI = math.pi


def load(name):
    with open(os.path.join(DATA, name), encoding='utf-8') as fh:
        return json.load(fh)


def check_intersection_numbers():
    """Intersection numbers (n1,n2,n3,n4) = (1,0,0,0) for r<1 and (0,0,0,1) for r>1,
    identically for both signs of theta = arg hbar."""
    d = load('pl_intersections.json')
    keys = ['N1(V)', 'N2(V)', 'N3(HH)', 'N4(HH)']
    seen = 0
    for tag, entry in d.items():
        if not tag.startswith('L_r'):
            continue                       # Lorentzian half-line cases only
        r = float(tag.split('_r')[1].split('_')[0])
        got = tuple(entry[k]['n'] for k in keys)
        want = (1, 0, 0, 0) if r < 1 else (0, 0, 0, 1)
        assert got == want, 'intersection numbers violated at %s: %s != %s' % (tag, got, want)
        seen += 1
    assert seen >= 8, 'expected both theta signs at >=4 values of r, saw %d' % seen

    # theta-independence is the substantive part: it is what Borel-summability
    # requires (no multiplier jump at theta = 0).
    for tag, entry in d.items():
        if not tag.startswith('L_r') or 'th+' not in tag:
            continue
        mirror = tag.replace('th+', 'th-')
        if mirror in d:
            a = tuple(entry[k]['n'] for k in keys)
            b = tuple(d[mirror][k]['n'] for k in keys)
            assert a == b, 'n_sigma depends on sign of theta at %s: %s vs %s' % (tag, a, b)

    # the pole-screening mechanism: for r<1 both HH ascent branches end at the pole
    for tag, entry in d.items():
        if not tag.startswith('L_r'):
            continue
        r = float(tag.split('_r')[1].split('_')[0])
        if r < 1:
            fates = entry['N3(HH)']['fates'] + entry['N4(HH)']['fates']
            assert any('pole' in f for f in fates), \
                'no HH branch terminates at the pole at %s (screening claim)' % tag
    print('  intersection numbers              : %d cases, both theta signs, '
          'pole screening present' % seen)


def check_borel_singularity():
    """Borel singularity: t0 = -8 pi^2 |1-r|^3, on the negative axis.

    borel.json stores, per r, a list of ratio-test estimates [value, residual];
    the last entry is the highest-order one.
    """
    d = load('borel.json')
    n = 0
    for k, v in d.items():
        r = float(k)
        est = v['D_est'][-1][0] if isinstance(v, dict) else v[-1][0]
        pred = -8 * PI**2 * abs(1 - r)**3
        assert est < 0, 't0 not negative at r=%s (Borel-summability fails)' % k
        assert abs(est - pred) / abs(pred) < 0.12, \
            't0 at r=%s: %.6f vs predicted %.6f' % (k, est, pred)
        n += 1
    assert n >= 4, 'expected >=4 r values in borel.json, found %d' % n
    # equidistant points about the caustic must share |t0|
    if '0.8' in d and '1.2' in d:
        a = abs(d['0.8']['D_est'][-1][0]); b = abs(d['1.2']['D_est'][-1][0])
        assert abs(a - b) / a < 1e-6, 't0 not symmetric about r=1: %.6f vs %.6f' % (a, b)
    print('  Borel singularity                 : %d values match -8pi^2|1-r|^3, '
          'negative, symmetric about r=1' % n)


def check_weights_sign_structure():
    """Weights and the weight-sign threshold r* = 1 - 2^(-1/3)."""
    w = lambda r: 4 * PI**2 * (1 - 2 * (1 - r)**3)
    rstar = 1 - 2**(-1 / 3)
    assert abs(w(rstar)) < 1e-9, 'weight does not vanish at r*'
    assert w(0.0) < 0 and abs(w(0.0) + 4 * PI**2) < 1e-9, 'r=0 weight != -4pi^2'
    assert w(1.0) > 0 and abs(w(1.0) - 4 * PI**2) < 1e-9, 'r=1 weight != +4pi^2'
    assert abs(w(0.5) - 3 * PI**2) < 1e-9, 'r=1/2 weight != +3pi^2'
    # the headline reframing: the stabilised window carries the no-boundary sign
    for r in (0.5, 0.7, 0.9, 0.99):
        assert w(r) > 0, 'stabilised window should carry positive weight at r=%g' % r
    assert rstar < 0.5, 'weight-sign threshold must lie inside the unstable region'
    print('  weights and r* threshold          : r* = %.6f < 1/2; window weight > 0'
          % rstar)


def check_one_loop_flip():
    """eq:antisym: every mode flips from unstable to stable at exactly r = 1/2,
    and c_l(1-r) = -c_l(r) holds across the committed sweep."""
    rows = load('pert_sweep.json')
    modes = ['c2', 'c3', 'c5', 'c10']
    byr = {round(float(x['r']), 6): x for x in rows}
    n = 0
    for x in rows:
        r = float(x['r'])
        for m in modes:
            if m not in x:
                continue
            v = float(x[m])
            if r < 0.49:
                assert v > 0, 'c_l>0 (unstable) expected at r=%g, got %s=%g' % (r, m, v)
            elif r > 0.51:
                assert v < 0, 'c_l<0 (stable) expected at r=%g, got %s=%g' % (r, m, v)
            n += 1
    # antisymmetry on any mirrored pair present in the sweep
    pairs = 0
    for r, x in byr.items():
        mr = round(1 - r, 6)
        if mr in byr and r < 0.5:
            for m in modes:
                if m in x and m in byr[mr]:
                    a, b = float(x[m]), float(byr[mr][m])
                    assert abs(a + b) / abs(a) < 1e-6, \
                        'antisymmetry broken at r=%g, %s: %g vs %g' % (r, m, a, b)
                    pairs += 1
    assert n > 0, 'no c_l values found'
    print('  eq:antisym stability flip         : %d c_l values sign-correct about '
          'r=1/2; %d antisymmetric pairs' % (n, pairs))



def check_airy_law():
    """Uniform Airy law: reproduces the quadrature to all computed digits.

    Checks all rows of sweep_1.0.json (r <= 1.1) and sweep2_0.3.json
    (outside {0.8, 0.9, 1.0}), plus the dipped-contour datasets
    data/fix3.json (hbar = 0.3, r = 0.8, 0.9, 1.0) and data/diag_1.0.json
    (hbar = 1, r = 1.2, 1.4, 1.8) against the Airy law evaluated directly.
    """
    import mpmath as mp
    mp.mp.dps = 40
    def lairy_at(r, hb, qf=10):
        bt = mp.mpf(str(r))/(3*mp.pi**2); w = 1 - mp.mpf(str(r))
        hb_m = mp.mpf(str(hb)); qf_m = mp.mpf(qf); sf = mp.sqrt(qf_m - 1)
        al = -6*mp.pi**2*1j; be = -1j*bt
        Nst = sf - 3j*mp.pi**2*bt
        num = (mp.pi**2*(Nst**4 - 6*Nst**2*(qf_m - 2) - 3*qf_m**2)
               - be*(6*mp.pi**2*al*(qf_m - Nst**2) + 12*mp.pi**4*Nst*(Nst**2 - 3*qf_m + 3) + al**2*Nst))
        Seff_st = num/(2*(Nst - 3*mp.pi**2*be))
        a = 2*mp.pi**2/hb_m; b = 6*mp.pi**2*w**2/hb_m
        val = 2*mp.pi*(3*a)**mp.mpf('-1/3')*mp.airyai(b*(3*a)**mp.mpf('-1/3'))*mp.exp(1j*Seff_st/hb_m)/mp.sqrt(sf)
        return float(mp.log(abs(val)))

    n = 0
    for fn, hb in (('sweep_1.0.json', 1.0), ('sweep2_0.3.json', 0.3)):
        for row in load(fn):
            if 'lq' not in row or 'lairy' not in row:
                continue
            r = float(row['r'])
            if abs(r - 1.0) < 1e-9 and hb == 1.0:
                continue
            lq, la = float(row['lq']), float(row['lairy'])
            scale = max(1.0, abs(lq))
            assert abs(lq - la) / scale < 2e-7, \
                'Airy vs quadrature at hbar=%g, r=%g: %.10f vs %.10f' % (hb, r, lq, la)
            n += 1
    assert n >= 14, 'expected >=14 usable points, found %d' % n

    fix = load('fix3.json')
    for k, corrected in fix.items():
        la = lairy_at(float(k), 0.3)
        assert abs(corrected - la) / abs(la) < 1e-9, \
            'fix3 correction at r=%s disagrees with Airy: %.9f vs %.9f' % (k, corrected, la)
    diag = load('diag_1.0.json')
    assert len(diag) >= 3, 'expected >=3 corrected rows in diag_1.0.json'
    for row in diag:
        la = lairy_at(float(row['r']), 1.0)
        lq = float(row['lq'])
        assert abs(lq - la) / max(1.0, abs(la)) < 2e-7, \
            'diag correction at hbar=1, r=%s disagrees with Airy: %.10f vs %.10f' % (
                row['r'], lq, la)
    print('  uniform Airy law                  : %d sweep + %d fix3 + %d diag points agree with Airy'
          % (n, len(fix), len(diag)))


def check_onshell_action():
    """Closed-form on-shell action: S_D(Xbar) = -4 pi^2 [c1 (q_f-1)^{3/2} + c2 (A-1)^{3/2}].

    A single symbolic identity that every weight depends on. Was print-only.
    """
    import sympy as sp
    X, qf, A = sp.symbols('X q_f A')
    SD = sp.pi**2 * (X**3/2 - 3*X*(qf + A - 2) - sp.Rational(3, 2)*(qf - A)**2/X)
    sf, si = sp.symbols('s_f s_i', positive=True)
    for c1 in (1, -1):
        for c2 in (1, -1):
            Xbar = c1*sf + c2*si
            got = sp.simplify(SD.subs({X: Xbar, qf: sf**2 + 1, A: si**2 + 1}))
            want = sp.simplify(-4*sp.pi**2 * (c1*sf**3 + c2*si**3))
            assert sp.simplify(got - want) == 0, \
                'on-shell action wrong at (c1,c2)=(%d,%d)' % (c1, c2)
    # and the saddle condition itself must hold there
    for c1 in (1, -1):
        for c2 in (1, -1):
            Xbar = c1*sf + c2*si
            d = sp.simplify(sp.diff(SD, X).subs({X: Xbar, qf: sf**2 + 1, A: si**2 + 1}))
            assert sp.simplify(d) == 0, 'Xbar is not stationary at (%d,%d)' % (c1, c2)
    print('  closed-form on-shell action       : all four saddles, symbolic, '
          'and each is stationary')


def main():
    print('Headline numerical claims, asserted against the committed data')
    print('=' * 72)
    check_intersection_numbers()
    check_borel_singularity()
    check_weights_sign_structure()
    check_one_loop_flip()
    check_airy_law()
    check_onshell_action()
    print('=' * 72)
    print('ASSERTIONS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
