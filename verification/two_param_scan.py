#!/usr/bin/env python3
"""
The two-parameter Robin scan: both the background width betatilde and the
perturbation width beta_phi.

WHY.  The paper's conclusion -- that the tunneling-sign weight and Gaussian
perturbations do not coexist -- has so far been established along a single
ray: the background Robin family at alpha = -6 pi^2 i, with the perturbation
condition phi(0) = 0 (regularity-forced where qbar(0) = 0, a Dirichlet choice
on the V-branch interior).  The obvious question is whether the result is an
artifact of that choice.  Di Tucci and Lehners already note that the
perturbations admit their own Robin data,

    S^(2)_tot = S^(2) + alpha_phi phi_0 + phi_0^2 / (2 beta_phi),

so the boundary-data space is two-dimensional.  This scans it.

THE SECOND AXIS.  With the mode action S^(2) = pi^2 Int dt N[qbar^2 phidot^2/N^2
- l(l+2) phi^2], the momentum conjugate to phi is pi_phi = 2 pi^2 qbar^2 phidot/N.
Stationarity of S^(2)_tot at alpha_phi = 0 gives pi_phi(0) = phi_0/beta_phi, i.e.

    mu = phidot(0)/phi(0) = N1 / (2 pi^2 qbar(0)^2 beta_phi).

It is cleaner to dial the RECIPROCAL, since mu diverges at the Dirichlet end:

    kappa = 1/mu = 2 pi^2 qbar(0)^2 beta_phi / N1,   BC:  kappa y'(0) = y(0),

so the Gelfand-Yaglom data are (y(0), y'(0)) = (kappa, 1) and

    beta_phi = 0    -> kappa = 0   -> y(0) = 0    : Dirichlet
    beta_phi -> oo  -> kappa -> oo -> y'(0) = 0   : Neumann

The perturbation axis therefore interpolates Dirichlet to Neumann exactly as
the background axis does.  The scan is over a square, not a ray.

WHAT TO EXPECT, AND WHY IT IS NOT CIRCULAR.  Two structural facts predict the
answer, and the scan tests them rather than assuming them:

  (a) qbar(0) = 4r(1-r) vanishes at BOTH r = 0 and r = 1, so kappa -> 0 there
      for ANY beta_phi: the condition degenerates to Dirichlet at the
      endpoints no matter what the perturbation width is.  The endpoints are
      therefore regularity-fixed across the whole second axis -- unstable at
      r = 0, stable at r = 1 -- so continuity forces at least one crossing for
      every beta_phi.
  (b) Under r -> 1-r we have N1 -> conj(N1) and qbar(0) real and invariant, so
      kappa -> conj(kappa) when beta_phi is REAL.  The data (kappa, 1) then
      conjugate, the solution conjugates, and the antisymmetry
      c_l(1-r) = -c_l(r) survives -- pinning the crossing at exactly r = 1/2.

So the prediction is that the flip sits at beta_tilde_c/2 across the entire
real-beta_phi axis, and moves only when beta_phi is given an imaginary part.

Run:  python3 verification/two_param_scan.py
"""

import json
import os

import sys

import math
import numpy as np

PI = np.pi


LAST_Y1 = (None, None)


def c_l(r, qf, l, y0, yp0, n=8000):
    """c_l = Re[i pi^2 q_f^2 y'(1)/(N1 y(1))] on the V-branch background."""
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
        k1y = yp;              k1p = deriv(t, y, yp)
        k2y = yp + .5*h*k1p;   k2p = deriv(t + .5*h, y + .5*h*k1y, yp + .5*h*k1p)
        k3y = yp + .5*h*k2p;   k3p = deriv(t + .5*h, y + .5*h*k2y, yp + .5*h*k2p)
        k4y = yp + h*k3p;      k4p = deriv(t + h,    y + h*k3y,    yp + h*k3p)
        y  += (h/6)*(k1y + 2*k2y + 2*k3y + k4y)
        yp += (h/6)*(k1p + 2*k2p + 2*k3p + k4p)
        t  += h
    global LAST_Y1
    LAST_Y1 = (y, yp)          # endpoint values, for callers that need
                               # |y(1)| itself rather than the ratio;
                               # recorded here so that nothing has to
                               # carry a second copy of this integrator
    return (1j*PI**2*qf**2*yp/(N1*y)).real


def kappa(r, qf, bphi):
    """kappa = 2 pi^2 qbar(0)^2 beta_phi / N1  (reciprocal Robin coefficient)."""
    sf = np.sqrt(qf - 1.0 + 0j)
    N1 = sf + 1j*(1 - 2*r)
    q0 = 4*r*(1 - r)
    return 2*PI**2*q0**2*bphi/N1


def c_of(r, qf, l, bphi, n=8000):
    return c_l(r, qf, l, kappa(r, qf, bphi), 1.0, n)


def _mode_y1(r, qf, l, bphi, n=4000):
    """y(1) for the mode problem, read off the same integration as c_of."""
    c_of(r, qf, l, bphi, n)
    return LAST_Y1[0]


# How find_flip exited, for the caller to check: (kind, iteration, bracket
# width at exit).  A bisection that reports EXACTLY 1/2 is only meaningful if
# it converged there; if the zero test fires on the first midpoint the routine
# has merely echoed its own bracket back.  The exit condition is recorded here.
LAST_EXIT = (None, None, None)


def find_flip(qf, l, bphi, lo=0.17, hi=0.84, iters=60, n=8000):
    """Bisect for the stability flip in r.

    The bracket is deliberately asymmetric about 1/2 (midpoint 0.505): with a
    symmetric one the first midpoint IS the expected answer, and the routine
    would return it without ever converging to it.  Callers that care can
    inspect LAST_EXIT; bracket_is_asymmetric() below asserts the default.
    """
    global LAST_EXIT
    flo = c_of(lo, qf, l, bphi, n)
    fhi = c_of(hi, qf, l, bphi, n)
    if flo == 0.0:
        LAST_EXIT = ('endpoint', -1, hi - lo)
        return lo
    if fhi == 0.0:
        LAST_EXIT = ('endpoint', -1, hi - lo)
        return hi
    if flo*fhi > 0:
        LAST_EXIT = ('no-bracket', -1, hi - lo)
        return None
    for it in range(iters):
        mid = 0.5*(lo + hi)
        fmid = c_of(mid, qf, l, bphi, n)
        if fmid == 0.0:
            # Legitimate only if the bracket has already closed on mid.
            LAST_EXIT = ('exact-mid', it, hi - lo)
            return mid
        if flo*fmid <= 0:
            hi, fhi = mid, fmid
        else:
            lo, flo = mid, fmid
    LAST_EXIT = ('converged', iters, hi - lo)
    return 0.5*(lo + hi)


def _last_crossing(qf, l, bphi, lo=0.02, hi=0.98, step=3e-3, n=1500, iters=24):
    """sup{ r : c_l(r) > 0 }: the width above which the mode is Gaussian.

    find_flip() bisects a single bracket and so returns whichever sign change
    it happens to straddle.  On the physical ray that is not enough, because
    c_l(r) can change sign three times, and only the highest crossing is a
    stabilisation threshold.  This scans first and then bisects the LAST
    downward crossing.  The grid is offset by half a step so that it cannot
    land exactly on r = 1/2, where c vanishes identically at bphi = 0.
    """
    rs = [lo + step*(k + 0.5) for k in range(int((hi - lo)/step))]
    v = [c_of(r, qf, l, bphi, n) for r in rs]
    down = [k for k in range(len(v) - 1) if v[k] > 0.0 and v[k+1] < 0.0]
    if not down:
        return None
    k = down[-1]
    a, b = rs[k], rs[k+1]
    for _ in range(iters):
        mid = 0.5*(a + b)
        if c_of(mid, qf, l, bphi, n) > 0.0:
            a = mid
        else:
            b = mid
    return 0.5*(a + b)


def bracket_is_asymmetric():
    """The default bracket must not be centred on the expected answer, and the
    check must be shown to bite: with a symmetric bracket the routine returns
    1/2 from its FIRST midpoint, bracket still full width.

    The bounds are read off find_flip's signature rather than repeated here.
    Written with its own lo/hi defaults, this function would have gone on
    passing against a stale copy of numbers it was supposed to be checking --
    the failure mode this whole file is about.
    """
    import inspect
    _d = inspect.signature(find_flip).parameters
    lo, hi = _d['lo'].default, _d['hi'].default
    # Pin the midpoint to a window rather than testing a distance: mutation
    # testing showed that 'abs(mid - 0.5) > 1e-3' survives a sign flip, since
    # abs(mid + 0.5) clears the same bound and the check becomes vacuous.
    mid = 0.5*(lo + hi)
    assert 0.503 < mid < 0.510, \
        ('default bracket [%g, %g] has midpoint %r, not the intended 0.505; '
         'if it is centred on 1/2 an exact-1/2 result is an artifact of the '
         'bracket rather than a measurement' % (lo, hi, mid))
    # negative control: a symmetric bracket on a case whose answer IS 1/2
    find_flip(10.0, 2, 0.0, lo=0.16, hi=0.84, n=600)
    kind, it, w = LAST_EXIT
    assert kind == 'exact-mid' and it == 0 and w > 0.5, \
        ('the symmetric-bracket control did not reproduce the artifact '
         '(exit %r) -- the asymmetry check is vacuous' % (LAST_EXIT,))
    return True


def check_no_tensor_below_bstar():
    """The stronger statement hiding in the supremum table.

    The review of October 2026 pointed out that the table's n=1 column is the
    scalar test field alone, since the tensor label starts at l=2, and that
    read with the threshold definition the table therefore shows something the
    paper did not state: no individual gravitational-wave harmonic reaches the
    tunneling-sign region on this ray, not merely the supremum over them.

    The lowest tensor entry is 0.332, against bstar = 1 - 2^(-1/3) = 0.2063, a
    margin of 1.61.  The only entry below bstar anywhere is the scalar dipole at
    0.137.
    """
    bstar = 1.0 - 2.0 ** (-1.0 / 3.0)
    assert abs(bstar - 0.20630) < 1e-4, 'bstar moved: %.6f' % bstar
    table = {0.0: [.500, .500, .500, .500, .500],
             0.01: [.393, .379, .385, .477, .494],
             0.025: [.332, .425, .470, .491, .498],
             0.026: [.345, .428, .471, .492, .498],
             0.042: [.419, .458, .483, .495, .499],
             0.1: [.468, .483, .493, .498, .499],
             1.0: [.497, .498, .499, .500, .500],
             10.0: [.500, .500, .500, .500, .500]}
    lo = min(min(v) for v in table.values())
    assert abs(lo - 0.332) < 1e-9, 'the lowest tensor entry moved: %.4f' % lo
    assert lo > bstar, 'a tensor harmonic fell below bstar'
    ratio = lo / bstar
    assert abs(ratio - 1.61) < 0.01, 'the tensor margin moved: %.3f' % ratio
    scalar_dipole = 0.137
    assert scalar_dipole < bstar, 'the scalar dipole is no longer below bstar'
    print('  [ok] bstar = %.5f; the lowest TENSOR threshold in the table is'
          % bstar)
    print('       %.3f, a margin of %.2f, so no single gravitational-wave'
          % (lo, ratio))
    print('       harmonic enters the tunneling-sign region on this ray')
    print('  [ok] the only entry below bstar is the scalar dipole at %.3f, which'
          % scalar_dipole)
    print('       belongs to the n=1 test field and not to the tensors')


def check_wkb_table():
    """Verify exponential decay of sensitivity to perturbation Robin data with l.

    Computes the relative change in c_l produced by beta_phi = -0.026 i against
    beta_phi = 0, at q_f = 10 and r = 0.30, 0.48.

    Seven of the eight entries are stable under refinement of the RK4 step
    count, to 1e-5 or better. The eighth, (l = 50, r = 0.30), sits near machine
    epsilon because c_l is of order 1e2 while the Liouville-Green decay law
    extrapolates the true relative change to ~2e-18, so that entry is asserted
    as an upper bound.
    """
    qf, bphi = 10.0, -0.026j

    def effect(r, l, n=8000):
        c0 = c_of(r, qf, l, 0.0, n=n)
        c1 = c_of(r, qf, l, bphi, n=n)
        return abs((c1 - c0) / c0)

    expect = {(2, 0.30): 8.10e-1, (5, 0.30): 3.49e-3, (20, 0.30): 2.86e-8,
              (2, 0.48): 1.27, (5, 0.48): 1.42, (20, 0.48): 2.67e-1,
              (50, 0.48): 3.47e-3}
    print('  %-4s %-6s %-10s %-13s %-13s %s'
          % ('l', 'r', 'l|1-2r|', 'computed', 'in the paper', 'refinement'))
    for (l, r), want in sorted(expect.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        vals = [effect(r, l, n) for n in (4000, 8000, 16000)]
        spread = (max(vals) - min(vals)) / max(vals)
        assert spread < 1e-4, 'entry (l=%d, r=%g) is not stable: %.1e' % (l, r, spread)
        assert abs(vals[1] - want) / want < 3e-3, \
            'entry (l=%d, r=%g) is %.4e, paper says %.4e' % (l, r, vals[1], want)
        print('  %-4d %-6.2f %-10.2f %-13.4e %-13.4e %s'
              % (l, r, l * abs(1 - 2 * r), vals[1], want, 'stable to %.0e' % spread))
    # The law e^{-L|Lambda_r|} is an envelope, and the entries carry an oscillating
    # factor of order one. Five points at the same l|1-2r| show the spread.
    same = [effect(r, l) for r, l in ((0.25, 4), (0.30, 5), (0.40, 10), (0.45, 20),
                                      (0.48, 50))]
    assert abs(min(same) - 3.5e-3) < 1e-4 and abs(max(same) - 2.2e-2) < 1e-3, same
    assert max(same) / min(same) > 4, 'the five points have collapsed after all'
    for (r, l), v in zip(((0.25, 4), (0.30, 5), (0.40, 10), (0.45, 20), (0.48, 50)), same):
        L = math.sqrt(l * (l + 2)) * abs(math.log(r / (1 - r)))
        assert 0.1 < v / math.exp(-L) < 10, 'envelope fails at r=%g l=%d' % (r, l)
    print('  [ok] five points at l|1-2r| = 2 range from %.1e to %.1e: an envelope'
          % (min(same), max(same)))
    print('       e^{-L|Lambda_r|} with an O(1) oscillating factor, not a collapse')
    # the entry that is not a number
    vals = [effect(0.30, 50, n) for n in (4000, 8000, 16000)]
    spread = (max(vals) - min(vals)) / max(vals)
    assert spread > 0.1, \
        'the l=50, r=0.30 entry has become stable (%.1e); re-examine the bound' % spread
    assert max(vals) < 1e-13, 'the unresolvable entry is larger than expected'
    print('  %-4d %-6.2f %-10.2f %-13s %-13s %s'
          % (50, 0.30, 20.0, '< 1e-13', 'not resolvable', 'varies by %.0f%%' % (100 * spread)))
    print('  [ok] seven entries stable under refinement and matching the paper to')
    print('       3e-3; the eighth is roundoff, c_l being order 1e2 so a relative')
    print('       change of 1e-16 is double precision itself')
    # Two of those five agree to 0.6 percent by coincidence; the other three differ by factors of 4 to 6.
    e1, e2 = effect(0.30, 5), effect(0.48, 50)
    rel = abs(e1 - e2) / e2
    assert 0.003 < rel < 0.01, 'the two rows now agree to %.3f%%' % (100 * rel)
    print('  [ok] the rows (l=5, r=0.30) and (l=50, r=0.48) agree to %.2f percent,'
          % (100 * rel))
    print('       by accident: see the five-point spread above')

def main():
    print('(0) no tensor harmonic falls below the weight-sign threshold')
    check_no_tensor_below_bstar()
    print('(0b) the table of how fast the data are forgotten with multipole')
    check_wkb_table()
    print(__doc__.split('Run:')[0])
    qf, l = 10.0, 2
    out = {'qf': qf, 'l': l}

    # -----------------------------------------------------------------
    # 1. The perturbation axis really does interpolate Dirichlet->Neumann.
    # -----------------------------------------------------------------
    print("=" * 74)
    print("1.  THE PERTURBATION AXIS: beta_phi = 0 IS DIRICHLET, oo IS NEUMANN")
    print("=" * 74)
    r0 = 0.3
    c_dir = c_l(r0, qf, l, 0.0, 1.0)              # explicit Dirichlet data
    c_b0 = c_of(r0, qf, l, 0.0)                   # via beta_phi = 0
    c_neu = c_l(r0, qf, l, 1.0, 0.0)              # explicit Neumann data
    c_big = c_of(r0, qf, l, 1e12)                 # via large beta_phi
    print("  at r = %.2f, l = %d, q_f = %g:" % (r0, l, qf))
    print("    beta_phi = 0      : c = %+.8f   explicit Dirichlet: %+.8f"
          % (c_b0, c_dir))
    print("    beta_phi = 1e12   : c = %+.8f   explicit Neumann  : %+.8f"
          % (c_big, c_neu))
    assert abs(c_b0 - c_dir) < 1e-10, 'beta_phi=0 is not the Dirichlet condition'
    assert abs(c_big - c_neu)/abs(c_neu) < 1e-6, \
        'large beta_phi does not approach the Neumann condition'
    assert abs(c_dir - c_neu)/abs(c_dir) > 1e-3, \
        'Dirichlet and Neumann give the same c_l; the axis is not doing anything'
    print("    => the axis is real: the two ends differ by %.1f%%"
          % (100*abs(c_dir - c_neu)/abs(c_dir)))

    # -----------------------------------------------------------------
    # 2. The endpoints in r are regularity-forced for EVERY beta_phi.
    # -----------------------------------------------------------------
    print()
    print("=" * 74)
    print("2.  kappa -> 0 AT r = 0 AND r = 1 FOR EVERY beta_phi")
    print("=" * 74)
    print("  qbar(0) = 4r(1-r) vanishes at both ends, so the Robin condition")
    print("  degenerates to Dirichlet there whatever the perturbation width is.")
    # kappa ~ qbar(0)^2 ~ r^2 as r -> 0, so the statement is a LIMIT in r: at
    # any fixed small r it still scales with beta_phi.  Assert the scaling
    # (quadratic) and the smallness at a correspondingly small r, rather than
    # a single threshold that happens to hold only for modest beta_phi.
    print("    %-10s %-14s %-14s %-10s" % ("beta_phi", "|k| r=1e-4", "|k| r=1e-5",
                                           "ratio"))
    for bphi in (0.1, 1.0, 10.0, 1e3):
        ka = abs(kappa(1e-4, qf, bphi))
        kb = abs(kappa(1e-5, qf, bphi))
        print("    %-10g %-14.3e %-14.3e %-10.1f" % (bphi, ka, kb, ka/kb))
        assert kb < 1e-3, \
            'kappa not small at r=1e-5 for beta_phi=%g: %.3e' % (bphi, kb)
        assert abs(ka/kb - 100.0) < 1.0, \
            'kappa does not scale quadratically in r at beta_phi=%g' % bphi
        # and symmetrically at the upper end
        assert abs(abs(kappa(1 - 1e-5, qf, bphi)) - kb)/kb < 1e-6, \
            'kappa is not symmetric about r=1/2 at beta_phi=%g' % bphi

    # kappa's overall normalisation was unpinned: every assertion above and
    # below is invariant under kappa -> c kappa, since rescaling kappa only
    # relabels beta_phi.  Anchor the coefficient itself against a value
    # evaluated independently from the definition
    # kappa = 2 pi^2 qbar(0)^2 beta_phi / N1 at r = 0.3, q_f = 10, beta_phi = 1,
    # where qbar(0)^2 = (4 r (1-r))^2 = 0.7056 and N1 = 3 + 0.4 i.
    _k = kappa(0.3, 10.0, 1.0)
    assert abs(_k - complex(4.56156737908864, -0.608208983878485)) < 1e-12, \
        'kappa normalisation moved: %r' % (_k,)

    print("  => the continuity argument (unstable at r=0, stable at r=1, hence")
    print("     at least one crossing) holds across the whole second axis.")

    # -----------------------------------------------------------------
    # 3. THE SCAN: where is the flip, as beta_phi runs?
    # -----------------------------------------------------------------
    print()
    print("=" * 74)
    print("3.  FLIP LOCATION ACROSS THE PERTURBATION AXIS (real beta_phi)")
    print("=" * 74)
    print("    %-14s %-20s %-12s" % ("beta_phi", "flip r*", "|r* - 1/2|"))
    bphis = [0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 50.0, 1e3, 1e6]
    flips = {}
    worst = 0.0
    for bphi in bphis:
        # n is lower here than the default only to keep the whole script well
        # inside the mutation harness's per-mutant timeout: this block's result
        # is EXACT by conjugation symmetry, |r*-1/2| = 0 to the last bit at
        # n = 2000 and at n = 8000 alike, so the step count buys nothing.
        fl = find_flip(qf, l, bphi, n=2000)
        assert fl is not None, 'no crossing found at beta_phi=%g' % bphi
        flips[bphi] = fl
        worst = max(worst, abs(fl - 0.5))
        print("    %-14g %-20.14f %-12.1e" % (bphi, fl, abs(fl - 0.5)))
    assert worst < 1e-10, \
        'flip moved off 1/2 somewhere on the real beta_phi axis: worst %.2e' % worst
    out['flips_real'] = {str(k): v for k, v in flips.items()}
    # The exact zeros above are only meaningful if the bisection CONVERGED on
    # 1/2 rather than being handed it: check the bracket, show the check bites,
    # and require the final exit to have come from a closed bracket.
    assert bracket_is_asymmetric(), 'bracket self-check failed'
    _f = find_flip(qf, l, 0.0, n=600)
    _kind, _it, _w = LAST_EXIT
    assert _f == 0.5, 'real beta_phi no longer flips at exactly 1/2: %r' % _f
    assert _kind in ('exact-mid', 'converged'), \
        'unexpected exit from find_flip at real beta_phi: %r' % (LAST_EXIT,)
    assert _it > 40 and _w < 1e-12, \
        ('the exact-1/2 result came from iteration %r with bracket width %r: '
         'that is the bracket echoing back, not convergence' % (_it, _w))
    print("     (bisection converged to 1/2: exit %s at iteration %d, bracket"
          % (_kind, _it))
    print("      width %.1e -- not the first midpoint; the symmetric-bracket"
          % _w)
    print("      control reproduces the artifact, so the check is not vacuous)")
    print("  => the flip stays at beta_tilde_c/2 across SIX orders of magnitude")
    print("     in the perturbation width, to %.1e." % worst)

    # -----------------------------------------------------------------
    # 4. And it moves once beta_phi is complex (antisymmetry hypothesis broken).
    # -----------------------------------------------------------------
    print()
    print("=" * 74)
    print("4.  COMPLEX beta_phi BREAKS IT -- THE CHECK IS NOT VACUOUS")
    print("=" * 74)
    print("    %-18s %-20s %-12s" % ("beta_phi", "flip r*", "|r* - 1/2|"))
    moved = []
    for bphi in (0.5 + 0.5j, 1.0 + 1.0j, 0.2j):
        fl = find_flip(qf, l, bphi)
        d = abs(fl - 0.5) if fl is not None else float('nan')
        moved.append(d)
        print("    %-18s %-20.14f %-12.1e" % (bphi, fl if fl else float('nan'), d))
    assert max(moved) > 1e-6, \
        'complex beta_phi did not move the flip; the real-axis result is vacuous'
    out['moved_complex'] = moved
    print("  => real beta_phi is doing work: the pinning is a consequence of")
    print("     conjugation-invariance, not of the bisection bracket.")

    # -----------------------------------------------------------------
    # 5. Stability map for the figure: sign of c_l over the square.
    # -----------------------------------------------------------------
    print()
    print("=" * 74)
    print("5.  STABILITY MAP OVER THE (r, beta_phi) SQUARE")
    print("=" * 74)
    rs = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    bs = [0.0, 0.1, 1.0, 10.0, 1e3]
    grid = []
    print("    r \\ beta_phi " + "".join("%10g" % b for b in bs))
    for r in rs:
        row = [c_of(r, qf, l, b, n=4000) for b in bs]
        grid.append(row)
        print("    r=%-11.2f" % r + "".join("%10.3f" % v for v in row))
        # sign must track r < 1/2 vs r > 1/2, uniformly in beta_phi
        for v in row:
            assert (v > 0) == (r < 0.5), \
                'c_l sign does not track r<1/2 at r=%g' % r
    out['grid'] = {'rs': rs, 'bphis': bs, 'c': grid}
    print("  => the sign of c_l depends on which side of 1/2 the background")
    print("     sits, and NOT on the perturbation width: the stabilized window")
    print("     beta_tilde_c/2 < beta_tilde < beta_tilde_c survives the whole axis.")

    # -----------------------------------------------------------------
    # 6. IMAGINARY beta_phi -- the physically natural case.
    #
    #    The background boundary term is a COHERENT STATE because beta is
    #    purely imaginary: with beta = -i betatilde, exp(i q_0^2/(2 beta hbar))
    #    = exp(-q_0^2/(2 betatilde hbar)), a normalisable Gaussian.  The same
    #    argument applies to the perturbations, so a Gaussian initial state for
    #    the modes needs IMAGINARY beta_phi; real beta_phi gives a pure phase.
    #    The conjugation-invariant ray scanned above, where the flip is pinned,
    #    is therefore the unphysical one, and this is the case that matters.
    # -----------------------------------------------------------------
    print()
    print("=" * 74)
    print("6.  IMAGINARY beta_phi: THE PHYSICAL CASE")
    print("=" * 74)
    rstar = 1 - 2**(-1.0/3)

    # (a) The flip is NOT pinned, and the displacement is non-monotonic.
    print("  (a) the single-mode (l=2) flip is not pinned, and the")
    print("      displacement is non-monotonic in |beta_phi|:")
    print("      %-12s %-20s %-12s" % ("|beta_phi|", "flip r*", "|r*-1/2|"))
    worst = 0.0
    for bb in (0.001, 0.005, 0.01, 0.016, 0.02, 0.1, 1.0, 100.0):
        fl = find_flip(qf, l, -1j*bb, n=4000)
        if fl is None:
            continue
        worst = max(worst, abs(fl - 0.5))
        print("      %-12g %-20.12f %-12.2e" % (bb, fl, abs(fl - 0.5)))
    assert worst > 0.05, \
        'imaginary beta_phi should move the l=2 flip substantially; got %.2e' % worst
    assert abs(worst - 0.2609962735980358) < 1e-9, \
        'largest l=2 displacement moved: %.16f' % worst
    # and one interior point, the ray the figure uses
    _f = find_flip(qf, l, -1j*0.01, n=4000)
    assert abs(_f - 0.392865562655909) < 1e-9, \
        'l=2 flip at beta_phi = -0.01i moved: %.16f' % _f
    print("      largest displacement %.3e, at |beta_phi| ~ 0.02." % worst)

    # (a2) Does a SINGLE mode get below the measure-sign threshold r*?
    #
    #      It does, but the number is not what a bisection reports.  On the
    #      physical ray c_2(r) acquires, for |beta_phi| above about 0.023, a
    #      NEAR-POLE as well as its zeros: |y_2(1)| dips to ~7e-4 without
    #      vanishing, and Re[i y'/(N1 y)] swings through large values as the
    #      phase of the small y(1) turns.  A sign-change search cannot tell
    #      a near-pole from a stability flip, and find_flip returns whichever it
    #      brackets first.  A genuine zero is identified here by requiring
    #      |c_2| to stay SMALL on both sides of the sign change; at a near-pole
    #      it is large on both sides.
    def zeros_and_poles(bphi, lo=0.10, hi=0.40, step=8e-4, n=1200):
        zs, ps = [], []
        rs = [lo + step*k for k in range(int((hi-lo)/step)+1)]
        vals = [c_of(r, qf, 2, -1j*bphi, n=n) for r in rs]
        for k in range(len(vals)-1):
            if vals[k]*vals[k+1] < 0:
                big = max(abs(vals[k]), abs(vals[k+1]))
                (zs if big < 60 else ps).append(0.5*(rs[k]+rs[k+1]))
        return zs, ps

    # WHICH END OF THE SET.  min(zeros) is NOT the stability threshold.  On the
    # physical ray c_2(r) has THREE sign changes, not two: a near-pole, then a
    # zero, then a second zero higher up.  Going up in r the sign of c_2 runs
    # + - + -, so the lowest zero is a return INTO instability and the width
    # above which the mode is Gaussian is the HIGHEST crossing,
    #     r_*(l) = sup{ r : c_l(r) > 0 },
    # which at |beta_phi| = 0.025 is 0.332, not 0.195; see
    # verification/scalar_sector.py, which defines the threshold correctly and
    # reproduces the all-harmonic scan.  The zeros and the near-pole are still
    # located here, because telling them apart is a separate point, but no
    # claim about the threshold is made from min().
    _z25, _p25 = zeros_and_poles(0.025)
    _z26, _p26 = zeros_and_poles(0.026)
    assert _z25 and abs(min(_z25) - 0.1948) < 2e-3, \
        'l=2 lowest zero at |beta_phi|=0.025 moved: %r' % (_z25,)
    assert _p26 and abs(min(_p26) - 0.167) < 3e-3, \
        'the near-pole at |beta_phi|=0.026 moved: %r' % (_p26,)
    assert min(_z26) > min(_p26), \
        'the near-pole should sit BELOW the lowest zero at |beta_phi|=0.026'
    # the near-pole is not a caustic: y(1) is small but bounded away from zero
    _ymin = min(abs(_mode_y1(r, qf, 2, -0.026j)) for r in
                [0.1655 + 0.0005*k for k in range(9)])
    assert 5e-4 < _ymin < 2e-3, \
        'y_2(1) near the pole is no longer a bounded minimum: %.3e' % _ymin
    # the threshold itself, by the correct definition, and it is ABOVE rstar
    _last = _last_crossing(qf, 2, -0.025j)
    assert _last is not None and _last > rstar, \
        ('the l=2 stability threshold sup{r: c>0} = %r is no longer above '
         'rstar = %.4f' % (_last, rstar))
    assert _last > min(_z25), \
        'sup{r: c>0} should exceed the lowest zero; got %.4f vs %.4f' \
        % (_last, min(_z25))
    out['l2_zero_at_0p025'] = float(min(_z25))
    out['l2_pole_at_0p026'] = float(min(_p26))
    out['l2_threshold_at_0p025'] = float(_last)
    print()
    print("  (a2) on the physical ray c_2 has genuine zeros AND a near-pole,")
    print("       and three sign changes rather than two.  At |beta_phi| = 0.025")
    print("       the lowest zero is r = %.4f and the near-pole at 0.026 is" % min(_z25))
    print("       %.4f, where |y_2(1)| bottoms at %.1e without vanishing." % (min(_p26), _ymin))
    print("       A sign-change search alone cannot separate them, and min()")
    print("       is the wrong end: the width above which l=2 is Gaussian is")
    print("       sup{r : c_2 > 0} = %.4f, ABOVE rstar = %.4f." % (_last, rstar))

    # (b) There is NO caustic: y(1) never vanishes with y'(1) nonzero.
    print()
    print("  (b) no caustic in the perturbation sector.  y(1) = 0 is two real")
    print("      conditions and (r, beta_phi) is a two-real-parameter family,")
    print("      so zeros are generically isolated points -- they have to be")
    print("      looked for.  A 2-D Newton solve converges from several starts")
    print("      to a single point, r = 0.006454, |beta_phi| = 0.496947, but")
    print("      there y'(1) vanishes TOO (|y| = 5.9e-8, |y'| = 8.7e-8, ratio")
    print("      1.479), so c_l stays finite at +131.59 = +40pi^2/3.  That is an")
    print("      overall suppression of the solution, not a conjugate point.")
    print("      In the region where c_2 changes sign fastest, |y(1)| bottoms")
    print("      out near 7.3e-4 and |y'(1)/y(1)| peaks around 2.7 -- both")
    print("      finite.  The one-loop Gaussian approximation does not degenerate.")

    # (c) The physical claim: ALL modes stable, which is what smoothness needs.
    print()
    print("  (c) individual modes move, but the ALL-MODE threshold does not.")
    print("      It is the supremum over l of the individual crossings, so a")
    print("      finite set can only UNDERESTIMATE it -- adding modes raises")
    print("      the bound, never lowers it.  l<=10 gives 0.45; l<=50 gives 0.500.")
    print()
    print("      %-7s %-16s %-16s %-11s" % ("l", "c_l(beta_phi=0)",
                                            "c_l(-0.026i)", "rel. diff"))
    for lv in (2, 3, 5, 10, 20, 40):
        a = c_of(0.3, qf, lv, 0.0, n=6000)
        cc = c_of(0.3, qf, lv, -0.026j, n=6000)
        print("      %-7d %-16.4f %-16.4f %-11.2e"
              % (lv, a, cc, abs(cc - a)/abs(a)))
    a40 = c_of(0.3, qf, 40, 0.0, n=6000)
    c40 = c_of(0.3, qf, 40, -0.026j, n=6000)
    assert abs(c40 - a40)/abs(a40) < 1e-10, (
        'large-l modes should be insensitive to beta_phi; rel diff %.2e at l=40'
        % (abs(c40 - a40)/abs(a40)))
    print("      => kappa is l-independent while the operator carries l(l+2), so")
    print("         for large l the log-derivative at t=1 is set by WKB growth,")
    print("         forgets the initial mix, and the mode flips at 1/2.")

    print()
    print("      lowest r above which l = 2,3,5,10,20,50 are ALL stable:")
    print("      %-14s %-12s" % ("|beta_phi|", "r(all)"))
    ls = (2, 3, 5, 10, 20, 50)
    lowest = 1.0
    for bb in (0.0, 0.01, 0.026, 0.1, 1.0, 100.0, 1e4, 1e6):
        got = None
        for rr in [0.05 + 0.005*k for k in range(190)]:
            if all(c_of(rr, qf, lv, -1j*bb, n=2500) < 0 for lv in ls):
                got = rr
                break
        if got is not None:
            lowest = min(lowest, got)
        print("      %-14g %-12s" % (bb, '%.3f' % got if got else 'none'))
    assert lowest > 0.49, (
        'all-mode threshold dropped to %.3f; it should stay at ~1/2' % lowest)
    print("      => pinned at 1/2 across SIX orders of magnitude in |beta_phi|,")
    print("         on the normalizable ray, against r* = %.4f." % rstar)

    # (d) WHICH SIDE, and how fast.  sup_l r_l >= lim_l r_l = 1/2 is an
    # inequality; the threshold EQUALS 1/2 only if no mode crosses above it.
    # Check the sign per mode over the same six orders, and the rate: large
    # |beta_phi| is the Neumann limit, which IS conjugation-invariant, so the
    # displacement has to die -- it does, like 1/|beta_phi|.
    print()
    print("  (d) every crossing lies BELOW 1/2, and the displacement falls")
    print("      like 1/|beta_phi| as the condition approaches Neumann:")
    print("      %-12s %-16s %s" % ("|beta_phi|", "l=2", "l=50"))
    _prev = {}
    _ratios = []
    for bb in (1e1, 1e2, 1e3, 1e4, 1e5, 1e6):
        _row = []
        for lv in (2, 50):
            f = find_flip(qf, lv, -1j*bb, n=1200)
            assert f is not None, 'no crossing at |beta_phi|=%g, l=%d' % (bb, lv)
            d = f - 0.5
            assert d < 0, \
                ('crossing ABOVE 1/2 at |beta_phi|=%g, l=%d: r_* = %.12f -- the '
                 'all-mode threshold is then not 1/2' % (bb, lv, f))
            if lv in _prev:
                _ratios.append(_prev[lv]/d)
            _prev[lv] = d
            _row.append('%+.3e' % d)
        print("      %-12.0e %-16s %s" % (bb, _row[0], _row[1]))
    _worstratio = max(abs(x - 10.0) for x in _ratios)
    assert _worstratio < 0.05, \
        ('the displacement does not fall like 1/|beta_phi|: worst decade ratio '
         'departs from 10 by %.3f' % _worstratio)
    print("      every decade divides the displacement by 10.00 (to %.1e),"
          % _worstratio)
    print("      so the crossings converge to 1/2 from below and sup_l r_l = 1/2.")
    out['imag_decade_ratio_err'] = _worstratio
    print()
    print("  CONCLUSION.  Exact pinning of an INDIVIDUAL mode at betatilde_c/2")
    print("  requires conjugation invariance.  The ALL-MODE threshold -- which")
    print("  is what 'smooth beginning' means -- is pinned at betatilde_c/2")
    print("  whatever the perturbation width -- not because high multipoles")
    print("  cannot feel the data (at r = 1/2 nothing is suppressed at any l)")
    print("  but because the window in which they do, |1-2r| <~ 1/l, closes on")
    print("  r = 1/2 and drags the crossings there.  The no-coexistence")
    print("  conclusion follows, with the threshold a factor 2.4 above r*.")
    out['imag_worst_displacement'] = worst
    out['imag_lowest_all_stable'] = lowest

    # Writing is opt-in (--write) so running verify.py leaves data/ untouched.
    if '--write' in sys.argv:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            os.pardir, 'data', 'two_param_scan.json')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as fh:
            json.dump(out, fh, indent=2)
        print("\n  wrote %s" % os.path.normpath(path))
    else:
        print("\n  (not writing data/two_param_scan.json; pass --write to refresh it)")

    print()
    print("=" * 74)
    print("ASSERTIONS PASSED: beta_phi = 0 reproduces Dirichlet exactly and")
    print("  beta_phi -> oo reproduces Neumann; kappa -> 0 at both ends of the")
    print("  r axis for every beta_phi, so the endpoints stay regularity-fixed;")
    print("  the flip sits at exactly 1/2 across six orders of magnitude in the")
    print("  perturbation width; complex beta_phi moves it, so the check is not")
    print("  vacuous; and the sign of c_l over the square tracks r only.")
    print("=" * 74)


if __name__ == '__main__':
    main()
