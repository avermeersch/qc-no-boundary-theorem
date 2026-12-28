"""Direct evaluation of the one-loop lapse integral on the half-line, against the saddle
prediction and against the same integrand on the steepest-descent contour."""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, HERE)
import dt_oneloop as o
import thimble_zero_defence as tz
PI = np.pi
GX, GW = np.polynomial.legendre.leggauss(12)

def nodes_line(a, b, h):
    m = int(np.ceil(abs(b - a)/h)); edges = np.linspace(a, b, m + 1)
    A, B = edges[:-1], edges[1:]
    x = (0.5*(A + B)[:, None] + 0.5*(B - A)[:, None]*GX[None, :]).ravel()
    w = (0.5*(B - A)[:, None]*GW[None, :]).ravel()
    return x, w

def nodes_poly(P, k=4):
    gx, gw = np.polynomial.legendre.leggauss(k)
    A, B = P[:-1], P[1:]
    x = (0.5*(A + B)[:, None] + 0.5*(B - A)[:, None]*gx[None, :]).ravel()
    w = (0.5*(B - A)[:, None]*gw[None, :]).ravel()
    return x, w

def integrate(x, w, r, hb, cases, n):
    """cases: list of (g, phi1).  Returns Psi0 and the list of I_g(phi1), with a common
    factor exp(-Fref/hb) removed (Fref = Re F at the saddle) to keep numbers in range."""
    S = o.Seff(x, r); X = x + 1j*r
    base = np.exp(1j*S/hb - FREF/hb)/np.sqrt(X)
    y, p, c0 = o.mode(x, r, n=n)
    m0 = 2*PI**2*c0**2/x
    out = [np.sum(w*base)]
    for g, phi1 in cases:
        P = (m0/(2j*PI*hb*y))**(g//2)*np.exp(1j*g*PI**2*p*phi1**2/(x*y*hb))
        out.append(np.sum(w*base*P))
    return out

def saddle_P(sad, r, hb, cases, n=40000):
    N = np.array([sad]); y, p, c0 = o.mode(N, r, n=n); m0 = 2*PI**2*c0**2/N
    return [((m0/(2j*PI*hb*y))**(g//2)*np.exp(1j*g*PI**2*p*phi1**2/(N*y*hb)))[0] for g, phi1 in cases], (1j*PI**2*p/(N*y))[0]

if __name__ == '__main__':
    r = float(sys.argv[1]) if len(sys.argv) > 1 else 0.29051
    hbs = [float(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else [1.0, 0.7, 0.5]
    sad = 3.0 + 1j*(1 - 2*r) if r < 1 else 3.0 - 1j
    FREF = (1j*o.Seff(sad, r)).real
    _, iS2 = saddle_P(sad, r, 1.0, [(2, 0.0)])
    c2 = iS2.real
    print('r = %.5f, saddle %s, Re F_s = %.3f, c_2 at the saddle = %+.3f' % (r, sad, FREF, c2))
    th, Ns, F2 = tz.thimble(r)
    print('thimble: %d points, from %s to %s' % (len(th), np.round(th[0], 3), np.round(th[-1], 3)))
    for hb in hbs:
        cases = []
        for g in (2, 10):
            for xx in (0.0, 0.5, 1.5):
                cases.append((g, np.sqrt(hb*xx/(g*abs(c2)))))
        Psad, _ = saddle_P(sad, r, hb, cases)
        res = {}
        for tag, h, n in (('h=0.02,n=6000', 0.02, 6000), ('h=0.01,n=12000', 0.01, 12000)):
            x, w = nodes_line(1.2, 8.0, h)
            res[tag] = integrate(x, w, r, hb, cases, n)
        # the same line shifted off the real axis, away from the crossed zero
        x, w = nodes_line(1.2, 8.0, 0.01); sh = -0.05j if r < 0.5 else +0.05j
        res['shifted'] = integrate(x + sh, w, r, hb, cases, 12000)
        xt, wt = nodes_poly(th, 4)
        keep = np.abs(xt) < 11.0
        res['thimble'] = integrate(xt[keep], wt[keep], r, hb, cases, 12000)
        a, b = res['h=0.02,n=6000'], res['h=0.01,n=12000']
        print('\nhbar = %g   |Psi0| = %.6e (two meshes agree to %.1e; shifted line %.1e; thimble %.1e)'
              % (hb, abs(b[0]), abs(a[0]/b[0] - 1), abs(res['shifted'][0]/b[0] - 1), abs(res['thimble'][0]/b[0] - 1)))
        print('   g  g|c|phi^2/hbar   |I_half|/|Psi0 P(saddle)|   arg diff    mesh agreement  shifted-line   |I_thimble|/|Psi0 P(saddle)|')
        for k, (g, phi1) in enumerate(cases, start=1):
            pred = b[0]*Psad[k - 1]
            R = b[k]/pred; Rt = res['thimble'][k]/pred
            print('  %2d     %.1f              %12.5e          %+.3f       %.1e        %.1e        %12.5e'
                  % (g, g*abs(c2)*phi1**2/hb, abs(R), np.angle(R), abs(a[k]/b[k] - 1), abs(res['shifted'][k]/b[k] - 1), abs(Rt)))
