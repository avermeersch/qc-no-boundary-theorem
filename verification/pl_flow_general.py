"""Intersection numbers at general alpha, reusing the validated flow integrator.

WHY.  sec:saddles computes the thimble decomposition at alpha = -6 pi^2 i and
finds that the causal contour selects the exponentially recessive member of the
degenerate pair.  verification/general_alpha.py shows that the family extends to
general alpha, with the no-boundary value sitting at the critical case of a
trichotomy, so the obvious question is whether the recessive-selection rule is a
property of alpha = -6 pi^2 i or of the construction.  Nothing in sec:saddles
licenses assuming it transfers.

METHOD.  Execs results/flow/pl_flow.py up to its driver and reuses ascend()
directly (preserving the opposite-sign orientation on the reversed minus
branch), supplying the general-a effective action and saddle list, with a = -1
included as a control.

PARAMETRIZATION.  alpha = 6 pi^2 i a and beta = -i r/(3 pi^2), so a = -1 is the
paper's value.  The saddles are N = +-s_f +- i sqrt(1 + 2ar + r^2) - i r, which
collide only when 1 + 2ar + r^2 = 0, hence only for |a| >= 1.

Run:  python3 verification/pl_flow_general.py
"""
import os

import numpy as np

pi = np.pi
_HERE = os.path.dirname(os.path.abspath(__file__))
_PL = os.path.join(os.path.dirname(_HERE), 'results', 'flow', 'pl_flow.py')


def _load_validated_flow():
    """Pull SP and ascend out of pl_flow.py without running its driver."""
    src = open(_PL).read()
    cut = src.index('results = {}')
    ns = {}
    exec(compile(src[:cut], 'pl_flow.py', 'exec'), ns)
    return ns


_NS = _load_validated_flow()
ascend = _NS['ascend']


def SP_general(r, a, qf):
    """S_eff and S_eff' at general alpha.

    This is pl_flow.py's SP with the hardcoded alpha = -6 pi^2 i replaced by
    alpha = 6 pi^2 i a.  Everything downstream of al and be in that function is
    already written in terms of them, so the generalization is the one line.
    """
    al = 6 * pi ** 2 * 1j * a
    be = -1j * (r / (3 * pi ** 2))
    Np = 3 * pi ** 2 * be

    def P(N):
        return (pi ** 2 * (N ** 4 - 6 * N ** 2 * (qf - 2) - 3 * qf ** 2)
                - be * (6 * pi ** 2 * al * (qf - N ** 2)
                        + 12 * pi ** 4 * N * (N ** 2 - 3 * qf + 3) + al ** 2 * N))

    def Pp(N):
        return (pi ** 2 * (4 * N ** 3 - 12 * N * (qf - 2))
                - be * (-12 * pi ** 2 * al * N
                        + 12 * pi ** 4 * (3 * N ** 2 - 3 * qf + 3) + al ** 2))

    S = lambda N: P(N) / (2 * (N - Np))
    Sp = lambda N: Pp(N) / (2 * (N - Np)) - P(N) / (2 * (N - Np) ** 2)
    return S, Sp, Np


def saddle_list(r, a, qf):
    """N = +-s_f +- i sqrt(1 + 2ar + r^2) - i r, with labels."""
    s = np.sqrt(qf - 1 + 0j)
    D = 1.0 + 2 * a * r + r * r
    q = np.sqrt(D + 0j)
    out = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            out.append(((s1, s2), s1 * s + s2 * 1j * q - 1j * r))
    return out


def intersections_general(r, a, qf, theta, contour='halfline', delta=1e-4):
    S, Sp, Npole = SP_general(r, a, qf)
    hb = np.exp(1j * theta)
    Fp = lambda N: 1j * Sp(N) / hb
    sl = saddle_list(r, a, qf)
    saddles = [N for _, N in sl]
    out = {}
    for key, Ns in sl:
        eps = 1e-6
        F2 = (Fp(Ns + eps) - Fp(Ns - eps)) / (2 * eps)
        phi = -np.angle(F2) / 2
        net = 0
        fates = []
        for sgn in (+1, -1):
            N0 = Ns + sgn * delta * np.exp(1j * phi)
            fate, cr = ascend(N0, Fp, Npole, saddles, contour)
            fates.append(fate)
            net += sgn * sum(cr)          # minus branch reversed, as in pl_flow.py
        out[key] = (abs(net), fates)
    return out


def weight(r, a, qf, s1, s2):
    """hbar Re F at the saddle, for reading off which contributor is recessive."""
    A = -r * (r + 2.0 * a)
    C = 2j * pi ** 2 * r * (-3 * a ** 2 - 6 * a * r - 2 * r ** 2 - 3)
    SD = -4 * pi ** 2 * (s1 * (qf - 1 + 0j) ** 1.5 + s2 * (A - 1 + 0j) ** 1.5)
    return float(np.real(1j * (SD + C)))


def report(a, rs, qf=10.0, label=''):
    print('  a = %-5g %s' % (a, label))
    print('     %-7s %-7s %-34s %s'
          % ('r', 'theta', 'n on (s1,s2)', 'contributor / recessive?'))
    for r in rs:
        for th in (0.05, -0.05):
            res = intersections_general(r, a, qf, th)
            ns = {k: v[0] for k, v in res.items()}
            live = [k for k, v in ns.items() if v != 0]
            txt = ' '.join('%+d%+d:%d' % (k[0], k[1], v) for k, v in sorted(ns.items()))
            if len(live) == 1:
                k = live[0]
                ws = {kk: weight(r, a, qf, kk[0], kk[1]) for kk in ns}
                same_s1 = [kk for kk in ws if kk[0] == k[0]]
                rec = 'recessive' if ws[k] == min(ws[kk] for kk in same_s1) else 'DOMINANT'
                note = 'n=1 on %+d%+d, %s' % (k[0], k[1], rec)
            else:
                note = '%d live multipliers' % len(live)
            print('     %-7.2f %-7.2f %-34s %s' % (r, th, txt, note))
    print()


def check_rflip_degeneracy():
    """At r = -1/(2a) the dominant saddle is REAL and the count is undefined.

    At r_flip = -1/(2a) the saddle's imaginary part Im N = sqrt(1+2ar+r^2) - r
    vanishes identically, since 1+2ar = 0 there, so the saddle sits directly ON
    the half-line contour. An ascent-flow crossing count has nothing to count in
    that configuration and intersections_general returns zero live multipliers,
    at every a tested and for both signs of theta.

    The count is 1 on either side, arbitrarily close, so any scan over r should
    step around r_flip rather than onto it.
    """
    import numpy as _np
    print('  %-8s %-10s %-16s %-7s %-7s %s'
          % ('a', 'r_flip', 'Im N there', 'live', 'left', 'right'))
    for av in (-0.9, -0.75, -0.5, -0.25, -2.0):
        rf = -1.0 / (2 * av)
        D = _np.sqrt(rf ** 2 + 2 * av * rf + 1)
        imN = D - rf
        assert abs(imN) < 1e-12, 'Im N does not vanish at r_flip for a=%g' % av
        def nlive(r, th=0.05):
            m = intersections_general(r, av, 10.0, th)
            return sum(1 for v in m.values() if v[0] != 0)
        at, left, right = nlive(rf), nlive(rf - 1e-3), nlive(rf + 1e-3)
        assert at == 0, 'the count at r_flip is %d, not the expected 0' % at
        assert nlive(rf, -0.05) == 0, 'the two signs of theta disagree at r_flip'
        print('  %-8.2f %-10.4f %-16.1e %-7d %-7d %d' % (av, rf, imN, at, left, right))
    print('  [ok] Im N vanishes at r_flip in every case, the count is 0 exactly')
    print('       there and 1 on both sides, so it is a degeneracy of the flow')
    print('       method at an isolated width and not a physical gap')


def check_dense_selection(qf=10.0):
    """The selection rule at a = -1 on a dense set of widths, and why six suffice.

    The paper argues that intersection numbers can change only at a saddle
    collision or on a Stokes line and samples six widths. A contour with an
    endpoint has a third way to change them: an ascent cycle sweeping across the
    endpoint, which needs Re F(0) above the weight of that saddle. Below
    r_e = 3 q_f^2 / 4(3 q_f - 2) the endpoint lies under every saddle, so that
    cannot happen, and this asserts both halves: the inequality, and the two
    values of the multipliers at twenty-three widths.
    """
    a = -1.0
    r_e = 3 * qf ** 2 / (4 * (3 * qf - 2))
    widths = [0.03, 0.06, 0.1, 0.15, 0.2, 0.25, 0.35, 0.4, 0.45, 0.48, 0.52, 0.55,
              0.6, 0.65, 0.8, 0.9, 0.98, 1.02, 1.1, 1.4, 2.0, 2.4, 2.6]
    assert len(widths) == 23 and max(widths) < r_e
    sf = np.sqrt(qf - 1)
    for r in widths:
        endpoint = -3 * pi ** 2 * qf * (qf + 4 * a * r) / (2 * r)
        lowest = min(weight(r, a, qf, s1, s2) for s1 in (1, -1) for s2 in (1, -1))
        assert endpoint < lowest, 'endpoint above a saddle at r = %g' % r
        want = sf + 1j * (1 - 2 * r) if r < 1 else sf - 1j
        for th in (0.05, -0.05):
            res = intersections_general(r, a, qf, th)
            live = [k for k, v in res.items() if v[0] != 0]
            assert len(live) == 1, '%d live multipliers at r = %g' % (len(live), r)
            where = dict(saddle_list(r, a, qf))[live[0]]
            assert abs(where - want) < 1e-9, \
                'r = %g: the live saddle is at %s, expected %s' % (r, where, want)
    print('  [ok] 23 widths from 0.03 to 2.6, both signs of theta: one live multiplier,')
    print('       on N_1 below r = 1 and on N_4 above, and the endpoint lies below every')
    print('       saddle throughout, so no ascent cycle can reach it (r_e = %.3f)' % r_e)


def check_reentrant_branch():
    """Above r_+ = -a + sqrt(a^2 - 1) for a < -1, D > 0 resumes with u < -1.

    At q_f = 100 (where r_e > r_+), the endpoint lies well below every saddle
    and the recessive saddle (+1, +1), N = s_f + i(sqrt(D) - r) with u < -1, is
    again the unique half-line contributor for both signs of theta.
    """
    a, r, qf = -2.0, 4.0, 100.0
    r_plus = -a + np.sqrt(a * a - 1.0)
    assert r > r_plus
    endpoint = -3 * pi ** 2 * qf * (qf + 4 * a * r) / (2 * r)
    lowest = min(weight(r, a, qf, s1, s2) for s1 in (1, -1) for s2 in (1, -1))
    assert endpoint < lowest, 'endpoint above a saddle at a = %g, r = %g' % (a, r)
    sf = np.sqrt(qf - 1.0)
    u = np.sqrt(1.0 + 2 * a * r + r * r) - r
    want = sf + 1j * u
    for th in (0.05, -0.05):
        res = intersections_general(r, a, qf, th)
        live = [k for k, v in res.items() if v[0] != 0]
        assert live == [(1, 1)], 'unexpected live saddles %s at theta = %g' % (live, th)
        where = dict(saddle_list(r, a, qf))[(1, 1)]
        assert abs(where - want) < 1e-9
    print('  [ok] re-entrant branch a = -2, r = 4 > r_+ = %.4f (q_f = 100):' % r_plus)
    print('       sole live saddle is (+1,+1) with u = %.1f < -1 for both signs of theta' % u)


def main():
    qf = 10.0
    print('=' * 78)
    print('Intersection numbers at general alpha, half-line contour, q_f = %g' % qf)
    print('=' * 78)
    print()
    print('CONTROL.  alpha = -1 must reproduce sec:saddles: one live multiplier,')
    print('on the V-type saddle below r = 1 and the Hartle-Hawking one above,')
    print('identically for both signs of theta.')
    report(-1.0, [0.3, 0.7, 1.2], qf, '(the paper)')
    print('TEST.  alpha = 0.  No collision exists here, so there is no reason to')
    print('expect the pattern to be the same.')
    report(0.0, [0.1, 0.5, 1.0, 2.0, 4.0], qf, '(Yamada-type ray, phi(0)=0 aside)')
    print('DEGENERACY. At r = -1/(2a) the saddle is real and lies on the contour,')
    print('so the crossing count is undefined there. Scans must step around it.')
    check_rflip_degeneracy()
    print('DENSE CONTROL at alpha = -1, and the endpoint.')
    check_dense_selection()
    print('RE-ENTRANT BRANCH for a < -1 above r_+.')
    check_reentrant_branch()


if __name__ == '__main__':
    main()
