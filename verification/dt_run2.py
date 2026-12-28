"""The direct test with an initial STATE for the mode instead of phi(0) = 0.

With the Gaussian exp(i phi0^2/(2 beta_phi hbar)) integrated over phi0, the perturbation
factor for g equal amplitudes is

    P_g(N) = [kappa(N)/y_k(1;N)]^(g/2) exp(i g pi^2 q_f^2 y_k'(1;N) phi1^2/(N y_k(1;N) hbar)),

where y_k solves the mode equation with data (kappa, 1), kappa = 2 pi^2 q(0;N)^2 beta_phi/N.
  fixed width:  beta_phi = -i b                      (b > 0, the same at every lapse)
  vacuum type:  beta_phi = -i gamma/(2 pi^2 q(0;N) L)  ->  kappa = -i gamma q(0;N)/(L N)
"""
import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, HERE)
import dt_oneloop as o, dt_run1 as run1
import thimble_zero_defence as tz
PI = np.pi

def mode_k(N, r, kfn, ell=2, qf=10.0, n=6000):
    N = np.asarray(N, dtype=complex)
    c0, c1 = o.background(N, r, qf)
    q = lambda t: N*N*t*t + c1*t + c0
    L2 = ell*(ell + 2)
    kap = kfn(N, c0, ell)
    y = kap + 0j*N; p = c0**2 + 0j
    f = lambda t, y, p: (p/q(t)**2, -N*N*L2*y)
    t, h = 0.0, 1.0/n
    for _ in range(n):
        k1 = f(t, y, p); k2 = f(t + h/2, y + h/2*k1[0], p + h/2*k1[1])
        k3 = f(t + h/2, y + h/2*k2[0], p + h/2*k2[1]); k4 = f(t + h, y + h*k3[0], p + h*k3[1])
        y = y + h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]); p = p + h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1]); t += h
    return y, p, kap

def fixed(b):  return lambda N, c0, ell: 2*PI**2*c0**2*(-1j*b)/N
def vacuum(g): return lambda N, c0, ell: -1j*g*c0/(np.sqrt(ell*(ell + 2))*N)

def integrate(x, w, r, hb, cases, kfn, n, ell, fref):
    S = o.Seff(x, r); X = x + 1j*r
    base = np.exp(1j*S/hb - fref/hb)/np.sqrt(X)
    y, p, kap = mode_k(x, r, kfn, ell, n=n)
    out = [np.sum(w*base)]
    for g, phi1 in cases:
        out.append(np.sum(w*base*(kap/y)**(g//2)*np.exp(1j*g*PI**2*p*phi1**2/(x*y*hb))))
    return out

if __name__ == '__main__':
    r = float(sys.argv[1]); ell = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    hbs = [float(v) for v in sys.argv[2].split(',')]
    sad = 3.0 + 1j*(1 - 2*r)
    fref = (1j*o.Seff(sad, r)).real
    th, Ns, F2 = tz.thimble(r)
    xt, wt = run1.nodes_poly(th, 4); keep = np.abs(xt) < 11.0; xt, wt = xt[keep], wt[keep]
    for name, kfn in (('fixed width b = 0.025', fixed(0.025)), ('fixed width b = 0.1', fixed(0.1)),
                      ('fixed width b = 1', fixed(1.0)), ('vacuum type, gamma = 1', vacuum(1.0))):
        ys, ps, ks = mode_k(np.array([sad]), r, kfn, ell, n=40000)
        cs = (1j*PI**2*ps/(sad*ys))[0].real
        print('\nr = %.5f, l = %d, %s: c_l at the saddle = %+.2f (%s)' % (r, ell, name, cs, 'stable' if cs < 0 else 'unstable'))
        print('  hbar   g  g|c|phi^2/hbar  |I_half|/|saddle|  mesh   shift -0.05  shift +0.05   |I_thimble|/|saddle|')
        for hb in hbs:
            cases = [(g, np.sqrt(hb*xx/(g*abs(cs)))) for g in (2, 10) for xx in (0.0, 1.5)]
            Ps = [((ks/ys)**(g//2)*np.exp(1j*g*PI**2*ps*phi1**2/(sad*ys*hb)))[0] for g, phi1 in cases]
            x, w = run1.nodes_line(1.2, 8.0, 0.02); a = integrate(x, w, r, hb, cases, kfn, 6000, ell, fref)
            x, w = run1.nodes_line(1.2, 8.0, 0.01); b = integrate(x, w, r, hb, cases, kfn, 12000, ell, fref)
            dn = integrate(x - 0.05j, w, r, hb, cases, kfn, 12000, ell, fref)
            up = integrate(x + 0.05j, w, r, hb, cases, kfn, 12000, ell, fref)
            t = integrate(xt, wt, r, hb, cases, kfn, 12000, ell, fref)
            for k, (g, phi1) in enumerate(cases, start=1):
                pred = b[0]*Ps[k - 1]
                print('  %.1f   %2d      %.1f        %12.5e    %.0e    %.0e       %.0e       %12.5e'
                      % (hb, g, g*abs(cs)*phi1**2/hb, abs(b[k]/pred), abs(a[k]/b[k] - 1), abs(dn[k]/b[k] - 1), abs(up[k]/b[k] - 1), abs(t[k]/pred)))
