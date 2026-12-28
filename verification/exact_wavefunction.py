"""The exact wave function of the Robin family, eq:exact of the paper.

CLAIM.  For every real Robin coefficient a and width r with A < q_f,

    Psi = int_0^inf dN (N + ir)^(-1/2) exp(i S_eff/hbar) = e^{iC/hbar} [ G_D(A, q_f) - E ],

    G_D = 2 pi^(3/2) k^(-1/6) e^(-i pi/4) Ai(z_A) [Ai(z_f) + i Bi(z_f)],
    E   = int_0^{ir} dX X^(-1/2) exp(i S_D(X; A, q_f)/hbar),

with k = 6 pi^2/hbar, z_q = k^(2/3)(1 - q), A = -r(r + 2a) and
C = -2 pi^2 i r (3a^2 + 6ar + 2r^2 + 3).  G_D is the Dirichlet half-line
propagator of Feldbrugge, Lehners and Turok, arXiv:1703.02076, eq. (85), written
with Airy functions of real argument (their footnote 4 gives the conversion).
E is the piece of contour between the pole X = 0 and the start X = ir of the
Robin half-line, i.e. the contribution of the endpoint N = 0.

WHAT IS ASSERTED.
 (1) Psi from direct quadrature equals e^{iC}(G_D - E), with phase, to 1e-35,
     at five coefficients, two final sizes and two values of hbar.
 (2) The same at two widths where E is the larger term by many orders of
     magnitude, at 260 digits.
 (3) E is negligible at moderate width and dominant beyond the edge.
 (5) For a = -2 and -3, below the first crossing, the exact wave function is
     the contribution of the single saddle N = s_f + i u of eq:udef, with
     phase and Gaussian prefactor, up to a remainder proportional to hbar.
 (4) The uniform Airy law is G_D with
     Ai(z_f) + i Bi(z_f) replaced by its leading large-argument form: its
     relative error in modulus is one constant, 3.06e-8 at q_f = 10, hbar = 1,
     at every width and every coefficient.

THE QUADRATURE runs along the real N axis, where the integrand decays like a
Gaussian because X = N + ir has Im X = r > 0, in pieces of length 1/8.  It is
independent of everything else in this file.  It needs more digits than the
cancellation between the integrand and the result, which grows with the width;
the points used here were chosen so that 70 digits (260 in part 2) suffice.

Writes nothing.  About two minutes.
"""
import mpmath as mp

pi = mp.pi


def _third():
    """1/3 at the CURRENT working precision.  A module-level constant would be
    frozen at the 15 digits in force at import time and cost thirteen digits."""
    return mp.mpf(1)/3


def SD(X, A, qf):
    """The Dirichlet effective lapse action, eq:SDdef."""
    return pi**2*(X**3/2 - 3*X*(qf + A - 2) - 3*(qf - A)**2/(2*X))


def consts(r, a):
    A = -r*(r + 2*a)
    C = -2j*pi**2*r*(3*a**2 + 6*a*r + 2*r**2 + 3)
    return A, C


def psi_quad(r, a, qf, hb):
    A, C = consts(r, a)
    f = lambda N: mp.exp(1j*SD(N + 1j*r, A, qf)/hb)/mp.sqrt(N + 1j*r)
    top = 6 + 8/mp.sqrt(r)
    pts = [mp.mpf(i)/8 for i in range(0, int(8*top) + 1)]
    return mp.exp(1j*C/hb)*mp.quad(f, pts, maxdegree=8)


def endpoint_piece(r, a, qf, hb):
    """E of the header, without the factor e^{iC/hbar}."""
    A, C = consts(r, a)
    g = lambda y: 1j*mp.exp(1j*SD(1j*y, A, qf)/hb)/mp.sqrt(1j*y)
    pts = [r*mp.mpf(i)/40 for i in range(0, 41)]
    return mp.quad(g, pts, maxdegree=8)


def exact(r, a, qf, hb):
    """e^{iC/hbar} G_D(A, q_f)."""
    A, C = consts(r, a)
    k = 6*pi**2/hb
    zA = k**(2*_third())*(1 - A); zf = k**(2*_third())*(1 - qf)
    return (2*pi**mp.mpf(1.5)*k**(-mp.mpf(1)/6)*mp.exp(-1j*pi/4)*mp.exp(1j*C/hb)
            *mp.airyai(zA)*(mp.airyai(zf) + 1j*mp.airybi(zf)))


def uniform_law(r, a, qf, hb):
    """G_D with the final-size factor in its leading large-argument form."""
    A, C = consts(r, a)
    k = 6*pi**2/hb; Xs = mp.sqrt(qf - 1)
    F = 1j*(SD(Xs, A, qf) + C)/hb
    return 2*pi*mp.exp(F)/mp.sqrt(Xs)*k**(-_third())*mp.airyai(k**(2*_third())*(1 - A))


def main():
    print('=' * 74)
    print('The exact wave function of the Robin family')
    print('=' * 74)
    mp.mp.dps = 70
    cases = [(-1, 10, 1, ['0.2', '0.6', '1.0', '1.4', '1.8']),
             (-1, 10, '0.3', ['0.2', '0.6', '1.0']),
             (-1, 3, 1, ['0.3', '1.0', '1.5']),
             (0, 10, 1, ['0.5']),
             ('-0.5', 10, 1, ['0.5', '1.0']),
             (-2, 10, 1, ['0.2', '0.3', '0.4', '0.8', '2.0']),
             (-3, 10, 1, ['0.1', '0.2', '0.5'])]
    print('(1) quadrature against e^{iC}(G_D - E), 70 digits')
    print('    %5s %4s %4s %5s | %-12s %-10s %s' % ('a', 'q_f', 'hbar', 'r', 'rel. diff', '|E/G_D|', 'law/|Psi| - 1'))
    worst, law_devs = mp.mpf(0), []
    ratio = {}
    for a, qf, hb, rs in cases:
        a, qf, hb = mp.mpf(a), mp.mpf(qf), mp.mpf(hb)
        for r in rs:
            r = mp.mpf(r)
            A, C = consts(r, a)
            q = psi_quad(r, a, qf, hb)
            G = exact(r, a, qf, hb)
            E = mp.exp(1j*C/hb)*endpoint_piece(r, a, qf, hb)
            d = abs((G - E)/q - 1)
            eg = abs(E/G)
            law = abs(uniform_law(r, a, qf, hb))/abs(q) - 1
            worst = max(worst, d)
            ratio[(float(a), float(qf), float(r))] = eg
            if qf == 10 and hb == 1 and eg < mp.mpf(10)**-20:
                law_devs.append(law)
            print('    %5s %4s %4s %5s | %-12s %-10s %s' % (mp.nstr(a, 3), mp.nstr(qf, 3), mp.nstr(hb, 2),
                  mp.nstr(r, 3), mp.nstr(d, 3), mp.nstr(eg, 3), mp.nstr(law, 4)))
    assert worst < mp.mpf(10)**-35, 'the exact formula departs from quadrature: %s' % mp.nstr(worst, 3)
    print('    [ok] agreement to %s at %d points' % (mp.nstr(worst, 2), sum(len(c[3]) for c in cases)))

    print('(2) where the endpoint piece dominates, 260 digits')
    mp.mp.dps = 260
    for a, r in ((-1, '2.9'), (-2, '1.4')):
        a, r, qf, hb = mp.mpf(a), mp.mpf(r), mp.mpf(10), mp.mpf(1)
        A, C = consts(r, a)
        q = psi_quad(r, a, qf, hb); G = exact(r, a, qf, hb)
        E = mp.exp(1j*C/hb)*endpoint_piece(r, a, qf, hb)
        d = abs((G - E)/q - 1)
        print('    a = %s, r = %s: |E/G_D| = %s, rel. diff = %s' % (mp.nstr(a, 2), mp.nstr(r, 3), mp.nstr(abs(E/G), 3), mp.nstr(d, 3)))
        assert abs(E/G) > mp.mpf(10)**10, 'the endpoint piece should dominate here'
        assert d < mp.mpf(10)**-60, 'the exact formula fails where the endpoint dominates: %s' % mp.nstr(d, 3)
    mp.mp.dps = 70
    print('    [ok] the identity holds with E larger than G_D by more than ten orders of magnitude')

    print('(3) the endpoint piece is negligible at moderate width and dominant beyond the edge')
    assert ratio[(-1.0, 10.0, 1.0)] < mp.mpf(10)**-100
    assert ratio[(-1.0, 3.0, 1.5)] > 1          # r_e = 27/28 at q_f = 3
    assert ratio[(-2.0, 10.0, 2.0)] > 1         # beyond r = 1.3263 at a = -2
    print('    [ok] |E/G_D| = %s at a = -1, q_f = 10, r = 1; %s at q_f = 3, r = 1.5'
          % (mp.nstr(ratio[(-1.0, 10.0, 1.0)], 2), mp.nstr(ratio[(-1.0, 3.0, 1.5)], 2)))

    print('(4) the uniform law is the large-q_f form of the exact result')
    spread = max(law_devs) - min(law_devs)
    assert spread < mp.mpf(10)**-12, 'its error varies with the width or the coefficient: %s' % mp.nstr(spread, 3)
    assert mp.mpf('3.0e-8') < law_devs[0] < mp.mpf('3.1e-8'), mp.nstr(law_devs[0], 6)
    print('    [ok] relative error %s at all %d points with q_f = 10, hbar = 1 (spread %s)'
          % (mp.nstr(law_devs[0], 4), len(law_devs), mp.nstr(spread, 2)))
    print('(5) below the first crossing for a < -1 the contributing saddle is N = s_f + i u, eq:udef')
    # The exact wave function against the contribution of that one saddle, with
    # phase and Gaussian prefactor: the relative difference must vanish like hbar.
    mp.mp.dps = 60
    qf = mp.mpf(10)
    devs_0125 = []
    for a, rs in ((-2, ['0.1', '0.2', '0.25']), (-3, ['0.05', '0.1', '0.15'])):
        a = mp.mpf(a)
        for r in rs:
            r = mp.mpf(r)
            A, C = consts(r, a)
            assert 1 - A > 0 and r < -a - mp.sqrt(a*a - 1)
            X = mp.sqrt(qf - 1) + 1j*mp.sqrt(1 - A)          # N + i r with N = s_f + i (sqrt(D) - r)
            assert abs(mp.diff(lambda x: SD(x, A, qf), X)) < mp.mpf(10)**-40
            S2 = mp.diff(lambda x: SD(x, A, qf), X, 2)
            dev = []
            for hb in ('0.2', '0.05', '0.0125'):
                hb = mp.mpf(hb)
                sp = mp.exp(1j*(SD(X, A, qf) + C)/hb)*mp.sqrt(2*pi*1j*hb/S2)/mp.sqrt(X)
                dev.append(abs(exact(r, a, qf, hb)/sp - 1))
            devs_0125.append(dev[2])
            print('    a = %s, r = %s: |Psi/Psi_saddle - 1| = %s at hbar = 0.2, 0.05, 0.0125'
                  % (mp.nstr(a, 2), mp.nstr(r, 3), ', '.join(mp.nstr(d, 3) for d in dev)))
            assert dev[2] < mp.mpf('2e-3') and 3.5 < dev[0]/dev[1] < 4.5 and 3.5 < dev[1]/dev[2] < 4.5
    print('    [ok] one saddle, with phase and prefactor; at hbar = 0.0125 relative error spans %s to %s'
          % (mp.nstr(min(devs_0125), 2, min_fixed=0, max_fixed=-1),
             mp.nstr(max(devs_0125), 3, min_fixed=0, max_fixed=-1)))
    mp.mp.dps = 70
    print()
    print('ASSERTIONS PASSED.')


if __name__ == '__main__':
    main()
