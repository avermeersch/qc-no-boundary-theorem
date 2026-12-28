"""Where are the zeros of the mode determinant y_k(1;N), for a given initial state of the
mode, and which of them does the deformation of the half-line into the thimble cross?"""
import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, HERE)
import dt_oneloop as o, dt_run2 as run2
import thimble_zero_defence as tz
PI = np.pi

def zeros(r, kfn, ell=2, box=(1.0, 6.0, -1.9, 0.9), h=0.02, n=4000):
    xs = np.arange(box[0], box[1] + h/2, h); ys = np.arange(box[2], box[3] + h/2, h)
    X, Y = np.meshgrid(xs, ys, indexing='ij'); N = X + 1j*Y
    y, p, kap = run2.mode_k(N.ravel(), r, kfn, ell, n=n); y = y.reshape(N.shape)
    ph = np.angle(y); d = lambda a, b: np.angle(np.exp(1j*(b - a)))
    w = (d(ph[:-1, :-1], ph[1:, :-1]) + d(ph[1:, :-1], ph[1:, 1:]) + d(ph[1:, 1:], ph[:-1, 1:]) + d(ph[:-1, 1:], ph[:-1, :-1]))/(2*PI)
    out = []
    for i, j in np.argwhere(np.abs(w) > 0.5):
        z = N[i, j] + 0.5*h*(1 + 1j)
        ok = True
        for _ in range(12):
            y0 = run2.mode_k(np.array([z]), r, kfn, ell, n=12000)[0][0]
            dy = (run2.mode_k(np.array([z + 1e-6]), r, kfn, ell, n=12000)[0][0] - run2.mode_k(np.array([z - 1e-6]), r, kfn, ell, n=12000)[0][0])/2e-6
            step = y0/dy
            if abs(step) > 0.05: ok = False; break
            z = z - step
        if ok and abs(y0) < 1e-6*abs(dy) and not any(abs(z - q) < 1e-4 for q in out):
            out.append(z)
    return out

if __name__ == '__main__':
    states = [('Dirichlet', run2.fixed(0.0))] + [('fixed b=%g' % b, run2.fixed(b)) for b in (0.01, 0.025, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0)] \
           + [('vacuum g=%g' % g, run2.vacuum(g)) for g in (0.3, 1.0, 3.0)]
    for r in [float(v) for v in sys.argv[1].split(',')]:
        ell = int(sys.argv[2]) if len(sys.argv) > 2 else 2
        sad = 3.0 + 1j*(1 - 2*r) if r < 1 else 3.0 - 1j; fs = (1j*o.Seff(sad, r)).real
        cyc, th, Ns = tz.cycle(r)
        print('\nr = %.5f (u = %+.2f), l = %d' % (r, max(1 - 2*r, -1.0), ell))
        print('  state           c_l at saddle   zeros in box   crossed   excess Re F of the crossed ones        nearest zero to the real axis')
        for name, kfn in states:
            sad_ = sad if r < 1 else sad + 1e-3   # at r > 1 the data degenerate at the saddle itself
            ys, ps, ks = run2.mode_k(np.array([sad_]), r, kfn, ell, n=40000)
            cs = (1j*PI**2*ps/(sad_*ys))[0].real
            zs = zeros(r, kfn, ell)
            cr = [(z, (1j*o.Seff(z, r)).real - fs) for z in zs if tz.winding(cyc, z) != 0]
            near = min(zs, key=lambda z: abs(z.imag)) if zs else None
            print('  %-14s  %+9.2f        %2d            %d        %-38s %s'
                  % (name, cs, len(zs), len(cr), ', '.join('%+.2f' % e for _, e in sorted(cr, key=lambda t: -t[1])) or '-',
                     ('%.3f%+.3fi' % (near.real, near.imag)) if near is not None else '-'))
