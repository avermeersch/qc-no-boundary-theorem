"""Full-line lapse integral of the Robin integrand against the Ai x Ai form.

Ailiga, Mallik and Narain (arXiv:2308.01310, eq. (106)) integrate the lapse
over the whole real line and obtain a product of two Airy functions Ai.  Here:
the SAME integrand as in eq:exact of the paper, integrated over
-inf < N < inf, should equal

    Psi_full = 4 pi^(3/2) k^(-1/6) e^(-i pi/4) e^{iC/hbar} Ai(z_A) Ai(z_f),

i.e. the half-line result with Ai + i Bi -> 2 Ai in the q_f factor and no
endpoint piece.  (Argument: the X < 0 half of the line gives -i conj(G_D).)
sec:exactwf of the paper.  Writes nothing.  Under a minute.
"""
import sys, os
import mpmath as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_wavefunction as ex
pi = mp.pi
mp.mp.dps = 70

def psi_full_quad(r, a, qf, hb):
    A, C = ex.consts(r, a)
    f = lambda N: mp.exp(1j*ex.SD(N + 1j*r, A, qf)/hb)/mp.sqrt(N + 1j*r)
    top = 6 + 8/mp.sqrt(r)
    n = int(8*top)
    pts = [mp.mpf(i)/8 for i in range(-n, n + 1)]
    return mp.exp(1j*C/hb)*mp.quad(f, pts, maxdegree=8)

def full_exact(r, a, qf, hb):
    A, C = ex.consts(r, a)
    k = 6*pi**2/hb; t = mp.mpf(2)/3
    return (4*pi**mp.mpf(1.5)*k**(-mp.mpf(1)/6)*mp.exp(-1j*pi/4)*mp.exp(1j*C/hb)
            *mp.airyai(k**t*(1 - A))*mp.airyai(k**t*(1 - qf)))

worst = 0
print('%5s %4s %4s %5s | %-12s %s' % ('a', 'q_f', 'hbar', 'r', 'rel. diff', '|half-line/full-line|'))
for a, qf, hb, rs in [(-1, 10, 1, ['0.2', '0.6', '1.0', '1.4']), (-1, 3, 1, ['0.3', '1.0']),
                      (-1, 10, '0.3', ['0.6']), (0, 10, 1, ['0.5']), ('-0.5', 10, 1, ['0.5', '1.0']),
                      (-2, 10, 1, ['0.3', '0.8'])]:
    a, qf, hb = mp.mpf(a), mp.mpf(qf), mp.mpf(hb)
    for r in rs:
        r = mp.mpf(r)
        q = psi_full_quad(r, a, qf, hb); e = full_exact(r, a, qf, hb)
        d = abs(e/q - 1); worst = max(worst, d)
        half = ex.exact(r, a, qf, hb)
        print('%5s %4s %4s %5s | %-12s %s' % (mp.nstr(a, 3), mp.nstr(qf, 3), mp.nstr(hb, 2), mp.nstr(r, 3),
                                              mp.nstr(d, 3), mp.nstr(abs(half/e), 12)))
assert worst < mp.mpf(10)**-30, mp.nstr(worst, 3)
print('[ok] full line = 4 pi^(3/2) k^(-1/6) e^(-i pi/4) e^{iC} Ai(z_A) Ai(z_f), worst %s' % mp.nstr(worst, 2))

# Dictionary to AMN eq. (106): second Airy argument, with k_AMN = 1, Lambda = 3,
# P_i = 3 i a, beta = -i Lambda/(2 r)  [x = 1/r]; overall scale V_3/(8 pi G hbar) = 2 pi^2/hbar.
print()
for a, r in [(-1, '0.3'), (-1, '1.7'), ('-0.5', '0.8'), (-2, '0.4'), (0, '0.5')]:
    a, r = mp.mpf(a), mp.mpf(r); Lam = mp.mpf(3)
    P = 3j*a; beta = -1j*Lam/(2*r)
    amn = (3/Lam - P/beta - 3*Lam/(4*beta**2))        # = (3/Lam)(1 - A) expected
    A, _ = ex.consts(r, a)
    assert abs(amn - (3/Lam)*(1 - A)) < mp.mpf(10)**-60
    # scale: (9 V/(8 pi G hbar Lam))^(2/3) (k - ...) of 2507.10537 eq. (50), with V/(8 pi G) = 2 pi^2
    scale = (9*2*pi**2/Lam)**(mp.mpf(2)/3)
    assert abs(scale - (6*pi**2)**(mp.mpf(2)/3)) < mp.mpf(10)**-60
print('[ok] AMN argument 3k/Lam - P_i/beta - 3 Lam/(4 beta^2) = (3/Lam)(1 - A) with P_i = 3 i a, beta = -i Lam/(2r);')
print('     scale (9 V_3/(8 pi G hbar Lam))^(2/3) = k^(2/3) for Lam = 3, V_3/(8 pi G) = 2 pi^2')
print(); print('ASSERTIONS PASSED.')
