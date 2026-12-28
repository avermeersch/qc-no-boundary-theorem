"""sec:direct: direct evaluation of the one-loop lapse integral for the quadrupole.

(1) The half-line integral against the saddle-point value, g = 2, r = 0.70: it is not the
    saddle value for phi(0) = 0 and for the vacuum type with gamma = 0.3, and it is for the
    fixed width b = 1.
(2) tab:direct of the paper, from the committed census output in data/direct_test/.
(2b) The statements on l = 3 and l = 5 at r = 0.70, from the same.
(3) One crossed zero re-derived here: phi(0) = 0, r = 0.70.

The modules dt_oneloop, dt_run1, dt_run2 and dt_census hold the integrand, the quadrature and
the search for zeros; the census itself takes hours and is not repeated here.
"""
import os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dt_oneloop as o, dt_run1 as run1, dt_run2 as run2
import thimble_zero_defence as tz
DATA = os.path.join(HERE, '..', 'data', 'direct_test')


def ratio(r, kfn, hb, g=2):
    sad = 3.0 + 1j*(1 - 2*r); fref = (1j*o.Seff(sad, r)).real
    x, w = run1.nodes_line(1.2, 8.0, 0.02)
    ys, ps, ks = run2.mode_k(np.array([sad]), r, kfn, 2, n=20000)
    b = run2.integrate(x, w, r, hb, [(g, 0.0)], kfn, 6000, 2, fref)
    return abs(b[1]/(b[0]*((ks/ys)**(g//2))[0]))


def census_table(names=('census_l2_r029_r070.txt', 'census_l2_stable_side.txt', 'census_l2_hartle_hawking.txt')):
    t = {}
    for name in names:
        r = None
        for line in open(os.path.join(DATA, name)):
            m = re.match(r'r = ([0-9.]+)', line)
            if m: r = round(float(m.group(1)), 2); continue
            m = re.match(r'\s+(Dirichlet|fixed b=\S+|vacuum g=\S+)\s+\S+\s+\d+\s+(\d+)\s+(.*?)\s{2,}\S+\s*$', line)
            if m and r is not None:
                ex = [float(v) for v in re.findall(r'[+-]\d+\.\d+', m.group(3))]
                t[(r, m.group(1))] = (int(m.group(2)), max(ex) if ex else None)
    return t


def main():
    print('(1) half-line integral / saddle-point value, r = 0.70, two quadrupole amplitudes')
    # phi(0) = 0 is the limit of zero width; its own normalization differs by a constant
    # that cancels in the ratio, so it is taken from run1
    run1.FREF = (1j*o.Seff(3.0 - 0.4j, 0.7)).real
    x, w = run1.nodes_line(1.2, 8.0, 0.02)
    for hb, want in ((1.0, 9.7), (0.5, 16.1)):
        cases = [(2, 0.0)]
        b = run1.integrate(x, w, 0.7, hb, cases, 6000)
        Ps, _ = run1.saddle_P(3.0 - 0.4j, 0.7, hb, cases, n=20000)
        R = abs(b[1]/(b[0]*Ps[0]))
        print('    phi(0) = 0,     hbar = %.1f: %.2f' % (hb, R)); assert abs(R - want) < 0.06
    for name, kfn, wants in (('fixed b = 1  ', run2.fixed(1.0), (1.18, 1.08)), ('vacuum g = 0.3', run2.vacuum(0.3), (8.6, 12.0))):
        for hb, want in zip((1.0, 0.5), wants):
            R = ratio(0.7, kfn, hb)
            print('    %s, hbar = %.1f: %.3f' % (name, hb, R)); assert abs(R/want - 1) < 0.006
    print('    [ok] governed by the saddle for b = 1; not for phi(0) = 0 nor for gamma = 0.3')

    print('(2) tab:direct, from the census output')
    t = census_table()
    rows = {'Dirichlet': (2.28, -0.16, 0.26, 1.86, 2.90, 0.77), 'fixed b=0.01': (0.53, None, -2.18, -2.06, -2.48, -4.38),
            'fixed b=0.1': (5.34, None, None, -4.03, -4.70, 47.24), 'fixed b=1': (-14.99, None, None, -3.90, 30.61, 44.00),
            'vacuum g=0.3': (1.17, None, 0.14, 1.56, 2.13, -0.95), 'vacuum g=1': (-0.22, None, -5.90, -5.41, -6.05, -10.41),
            'vacuum g=3': (5.26, None, None, -5.17, -6.42, -7.89)}
    for st, vals in rows.items():
        for r, v in zip((0.29, 0.55, 0.70, 0.90, 1.20, 2.00), vals):
            n, ex = t[(r, st)]
            assert (v is None and n == 0) or (v is not None and abs(ex - v) < 0.006), (st, r, n, ex, v)
    fixed = [k for k in t if k[1].startswith('fixed') and 0.5 < k[0] < 1]
    assert len(fixed) == 48 and all(t[k][1] is None or t[k][1] < 0 for k in fixed)
    assert all(t[(r, 'vacuum g=%d' % g)][1] is None or t[(r, 'vacuum g=%d' % g)][1] < 0
               for r in (0.55, 0.6, 0.7, 0.8, 0.9, 0.98) for g in (1, 3))
    assert [t[(r, 'Dirichlet')][1] > 0 for r in (0.6, 0.8, 0.98)] == [False, True, True]
    assert all(t[(r, 'vacuum g=1')][1] is None or t[(r, 'vacuum g=1')][1] < 0 for r in (0.29, 0.55, 0.6, 0.7, 0.8, 0.9, 0.98, 1.2, 2.0))
    print('    [ok] 42 entries; fixed width: 8 values of b at 6 widths in (1/2, 1), no crossed zero above the saddle')

    print('(2b) l = 3 and l = 5 at r = 0.70, from the census output')
    want = {3: {'Dirichlet': None, 'fixed b=0.01': None, 'fixed b=0.025': 0.48, 'fixed b=0.05': 0.25, 'fixed b=0.1': 0.17,
                'fixed b=0.3': 0.12, 'fixed b=1': 0.11, 'fixed b=3': 0.10, 'fixed b=10': 0.10,
                'vacuum g=0.3': -3.34, 'vacuum g=1': -6.31, 'vacuum g=3': 0.00},
            5: {'Dirichlet': 2.59, 'fixed b=0.01': -0.01, 'fixed b=0.025': -0.36, 'fixed b=0.05': -0.39, 'fixed b=0.1': -0.40,
                'fixed b=0.3': -0.41, 'fixed b=1': -0.41, 'fixed b=3': -0.41, 'fixed b=10': -0.41,
                'vacuum g=0.3': 3.12, 'vacuum g=1': -4.99, 'vacuum g=3': -0.55}}
    for l in (3, 5):
        tl = census_table(('census_l%d.txt' % l,))
        for st, v in want[l].items():
            n, ex = tl[(0.7, st)]
            assert (v is None and n == 0) or (v is not None and abs(ex - v) < 0.006), (l, st, n, ex, v)
            print('    l = %d  %-14s  %s' % (l, st, 'no zero enclosed' if v is None else 'largest excess %+.2f' % ex))
    print('    [ok] gamma = 1 below the saddle at l = 2, 3, 5 (5.90, 6.31, 4.99); every fixed width b >= 0.025 above it at l = 3')

    print('(2c) r = 1.2: the factor P vanishes at the Hartle-Hawking saddle, as a power')
    sadHH = 3.0 - 1.0j
    for name, kfn in (('phi(0) = 0   ', None), ('fixed b = 1  ', run2.fixed(1.0)), ('vacuum g = 1 ', run2.vacuum(1.0))):
        vals = []
        for e in (1e-2, 1e-3, 1e-4):
            z = sadHH + e*np.exp(0.7j)
            if kfn is None:
                Ps, _ = run1.saddle_P(z, 1.2, 1.0, [(2, 0.0)], n=40000); vals.append(abs(Ps[0]))
            else:
                ys, ps, ks = run2.mode_k(np.array([z]), 1.2, kfn, 2, n=40000); vals.append(abs(ks[0]/ys[0]))
        sl = [np.log(vals[i+1]/vals[i])/np.log(0.1) for i in range(2)]
        print('    %s |P|^2 at distance 1e-2, 1e-3, 1e-4: %.2e %.2e %.2e   exponents %.2f %.2f' % (name, *vals, *sl))
        assert vals[0] > vals[1] > vals[2] and min(sl) > 0.8
    print('    [ok] the saddle-point value I_0 P^g is zero for r > 1; the thimble integral is suppressed by a power of hbar')
    # half-line / thimble ratio at r = 1.2, b = 1, hbar = 1
    b_line = run2.integrate(*run1.nodes_line(1.2, 8.0, 0.02), 1.2, 1.0, [(2, 0.0)], run2.fixed(1.0), 6000, 2, (1j*o.Seff(sadHH, 1.2)).real)
    _, z_th, _ = tz.cycle(1.2)
    dz = np.gradient(z_th)
    ys_th, _, ks_th = run2.mode_k(z_th, 1.2, run2.fixed(1.0), 2, n=6000)
    ig = np.exp(1j*o.Seff(z_th, 1.2) - (1j*o.Seff(sadHH, 1.2)).real)/np.sqrt(z_th + 1.2j)*(ks_th/ys_th)
    ratio_12 = abs(b_line[1]/np.sum(ig*dz))
    print('    r = 1.2, b = 1, hbar = 1: |I_line/I_thimble| = %s (%.3e)'
          % (('%.1e' % ratio_12).replace('e+', 'e'), ratio_12))
    assert 4e15 < ratio_12 < 5e15

    print('(3) the crossed zero for phi(0) = 0 at r = 0.70')
    kfn = run2.fixed(0.0); z = 3.162 - 0.150j
    for _ in range(8):
        y0 = run2.mode_k(np.array([z]), 0.7, kfn, 2, n=12000)[0][0]
        dy = (run2.mode_k(np.array([z + 1e-6]), 0.7, kfn, 2, n=12000)[0][0] - run2.mode_k(np.array([z - 1e-6]), 0.7, kfn, 2, n=12000)[0][0])/2e-6
        z = z - y0/dy
    cyc, th, Ns = tz.cycle(0.7)
    ex = (1j*o.Seff(z, 0.7)).real - (1j*o.Seff(3.0 - 0.4j, 0.7)).real
    print('    N = %.4f%+.4fi, |y/y\'| = %.1e, winding %d, Re F excess %+.3f' % (z.real, z.imag, abs(y0/dy), tz.winding(cyc, z), ex))
    assert abs(z - (3.162 - 0.150j)) < 2e-3 and abs(y0/dy) < 1e-8 and tz.winding(cyc, z) != 0 and abs(ex - 0.26) < 0.006
    print('    [ok]')
    print()
    print('ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
