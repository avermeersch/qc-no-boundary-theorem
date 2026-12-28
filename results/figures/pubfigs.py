# ================================================================================
#  pubfigs.py -- Generate publication figures fig:saddles, fig:flows, fig:phases, fig:twoparam into figs_pub/.
#  Shared style: serif + Computer Modern mathtext, Okabe-Ito colorblind-safe
#  palette, unified harmonic colors (l=2,3,5,10), subtle reference grids,
#  consistent top-left panel labels, no in-figure titles (captions in paper).
# ================================================================================
import json, os, sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
pi = np.pi

OI = dict(blue='#0072B2', verm='#D55E00', green='#009E73', orange='#E69F00',
          purp='#CC79A7', sky='#56B4E9', black='#000000', grey='#888888')
HARM_COLS = [OI['blue'], OI['orange'], OI['green'], OI['purp']]   # l = 2, 3, 5, 10

plt.rcParams.update({
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
    'axes.labelsize': 9.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 7.0, 'axes.linewidth': 0.75,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3.2, 'ytick.major.size': 3.2,
    'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'lines.solid_capstyle': 'round', 'legend.frameon': False,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.025,
})

def add_grid(ax):
    ax.grid(True, which='major', color=OI['grey'], lw=0.45, ls=':', alpha=0.35, zorder=0)

_ONLY = set(sys.argv[1:])       # e.g. `pubfigs.py fig5_perturbations` rewrites only that one
def save(fig, name):
    if _ONLY and name not in _ONLY:
        plt.close(fig); print('   (skipped)', name); return
    fig.savefig(f'figs_pub/{name}.pdf')
    fig.savefig(f'figs_pub/{name}.png', dpi=400)
    plt.close(fig); print('  ', name)

# ---------------- fig:saddles: saddle motion (single column) ----------------
fig, ax = plt.subplots(figsize=(3.5, 2.95))
s = 3.0
rr = np.linspace(0, 1.8, 200)
ax.axvline(0, color=OI['grey'], lw=0.4, alpha=0.5, zorder=0)
ax.axhline(0, color=OI['grey'], lw=0.45, alpha=0.6, zorder=0)
ax.plot([0, 7.4], [0, 0], color=OI['green'], lw=2.8, alpha=0.42, zorder=1)
ax.text(5.35, 0.19, r'contour $(0,\infty)$', color=OI['green'], fontsize=7.4, ha='center')
ax.plot(s + 0*rr, 1 - 2*rr, color=OI['blue'], lw=1.45, zorder=3)
ax.plot(-s + 0*rr, 1 - 2*rr, color=OI['blue'], lw=1.0, alpha=0.45, zorder=2)
ax.plot(0*rr, -rr, color=OI['black'], lw=1.15, ls=(0, (2.2, 1.5)), zorder=3)

# Subtle downward arrowheads showing direction of increasing width r
ax.annotate('', xy=(s, -2.55), xytext=(s, -2.20),
            arrowprops=dict(arrowstyle='-|>', color=OI['blue'], lw=1.1, mutation_scale=8), zorder=4)
ax.annotate('', xy=(0.0, -1.92), xytext=(0.0, -1.62),
            arrowprops=dict(arrowstyle='-|>', color=OI['black'], lw=1.0, mutation_scale=7.5), zorder=4)

for r_val, m in [(0, 'o'), (0.5, 's'), (1.0, 'D'), (1.5, '^')]:
    ax.plot([s], [1 - 2*r_val], m, color=OI['blue'], ms=4.5, mec='white', mew=0.35, zorder=5)
    ax.plot([0], [-r_val], m, color=OI['black'], ms=3.5, mec='white', mew=0.3, zorder=5)
    ax.annotate(f'$r={r_val:g}$' + (' (collision)' if r_val == 1.0 else ''),
                (s + 0.36, 1 - 2*r_val - (0.24 if r_val == 0.5 else 0)),
                fontsize=6.6, color=OI['blue'], va='center')

ax.plot([s], [-1], '*', color=OI['verm'], ms=11.5, mec='white', mew=0.35, zorder=6)
ax.plot([-s], [-1], '*', color=OI['verm'], ms=7.8, alpha=0.5, zorder=6)
ax.annotate(r'$\bar N_4$', (s - 0.40, -1.0), fontsize=7.6, color=OI['verm'], ha='right', va='center')
ax.annotate(r'$\bar N_3$', (-s + 0.35, -1.0), fontsize=7.6, color=OI['verm'], ha='left', va='center', alpha=0.6)
ax.annotate(r'$\bar N_1$', (s - 0.32, 1.0), fontsize=7.6, color=OI['blue'], ha='right', va='center')
ax.annotate(r'$\bar N_2$', (-s + 0.18, 0.85), fontsize=7.6, color=OI['blue'], alpha=0.6)
ax.annotate(r'pole $-i\,r$', (0.22, -1.86), fontsize=7.4, va='center')
ax.set_xlabel(r'$\mathrm{Re}\,N$'); ax.set_ylabel(r'$\mathrm{Im}\,N$')
ax.set_xlim(-4.6, 7.4); ax.set_ylim(-2.9, 1.5)
save(fig, 'fig1_saddles')
print('fig:saddles done')

# ---------------- fig:phases (fig5_perturbations): perturbation phase diagram ----------------
d = json.load(open('data/pert_sweep.json'))
r = np.array([x['r'] for x in d])
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75))
fig.subplots_adjust(wspace=0.26)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'verification'))
import two_param_scan as _tps                                         # noqa: E402

ax = axs[0]
add_grid(ax)
ax.axvspan(0, 0.5, color=OI['verm'], alpha=0.09, lw=0, zorder=0)
ax.axvspan(0.5, 1.0, color=OI['sky'], alpha=0.10, lw=0, zorder=0)
ax.axvspan(1.0, 1.55, color=OI['green'], alpha=0.08, lw=0, zorder=0)
ax.text(0.24, -1.55, r'$r<1/2$' + '\ninv.-Gaussian',
        fontsize=6.4, ha='center', va='center', linespacing=1.35, color=OI['verm'])
ax.text(0.76, 1.66, r'$1/2<r<1$' + '\nGaussian',
        fontsize=6.4, ha='center', va='center', linespacing=1.35, color='#1f6f9f')
ax.text(1.28, 1.66, r'$r>1$' + '\nGaussian',
        fontsize=6.4, ha='center', va='center', linespacing=1.35, color=OI['green'])

_rd = np.concatenate([np.linspace(0.015, 0.40, 42), np.linspace(0.402, 0.598, 99),
                      np.linspace(0.60, 0.985, 42), [0.99, 0.995]])
_absy_dense = {}
for (l, c) in zip((2, 3, 5, 10), HARM_COLS):
    nrm = pi**2 * l * (l + 1) * (l + 2)
    dense = []
    ay_d = []
    for _r in _rd:
        dense.append(_tps.c_of(_r, 10.0, l, 0.0, n=3000) / nrm)
        ay_d.append(abs(_tps.LAST_Y1[0]))
    _absy_dense[l] = np.array(ay_d)
    frozen = -10.0 / (10.0 + l * (l + 2))
    ax.plot(np.concatenate([_rd, [1.0, 1.55]]), np.concatenate([dense, [frozen, frozen]]),
            '-', color=c, lw=1.1, zorder=3)
    cl = np.array([x[f'c{l}'] for x in d]) / nrm
    ax.plot(r, cl, 'o', color=c, ms=2.8, mec='white', mew=0.3, zorder=4)
    # Clean combined line+marker legend handle
    ax.plot([], [], 'o-', color=c, ms=3.0, lw=1.1, mec='white', mew=0.3, label=rf'$\ell={l}$')

ax.axhline(0, color=OI['black'], lw=0.55, zorder=2)
ax.axvline(0.5, color=OI['grey'], lw=0.6, ls=':', zorder=2)
ax.axvline(1.0, color=OI['grey'], lw=0.6, zorder=2)
ax.set_xlabel(r'$r=\tilde\beta/\tilde\beta_c$')
ax.set_ylabel(r'$c_\ell\,/\,\pi^2\ell(\ell+1)(\ell+2)$')
ax.set_xlim(0, 1.55); ax.set_ylim(-2.0, 2.0)
ax.legend(loc='lower right', ncol=2, columnspacing=0.9, handlelength=1.4,
          frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
ax.text(0.025, 0.92, '(a)', transform=ax.transAxes, fontsize=8.8, va='top')

ax = axs[1]
add_grid(ax)
for (l, c) in zip((2, 3, 5, 10), HARM_COLS):
    ax.semilogy(_rd, _absy_dense[l], '-', color=c, lw=1.1, zorder=3)
    ay = np.array([x[f'absy{l}'] for x in d])
    m = r < 1
    ax.semilogy(r[m], ay[m], 'o', color=c, ms=2.8, mec='white', mew=0.3, zorder=4)
ax.axvline(0.5, color=OI['grey'], lw=0.6, ls=':', zorder=2)
ax.axvline(1.0, color=OI['grey'], lw=0.6, zorder=2)
ax.set_xlim(0.0, 1.02)
ax.set_xlabel(r'$r=\tilde\beta/\tilde\beta_c$')
ax.set_ylabel(r'$|y_\ell(1)|$')
ax.text(0.025, 0.92, '(b)', transform=ax.transAxes, fontsize=8.8, va='top')
ax.text(0.52, 0.87, r'$|y_\ell(1)|\sim[4r(1-r)]^{-(\ell-2)/2}$',
        transform=ax.transAxes, fontsize=7.4, ha='center',
        bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='none', alpha=0.85))
save(fig, 'fig5_perturbations')

# ---------------- fig:flows (fig6_pl_flows): PL ascent cycles ----------------
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       '..', 'flow', 'pl_flow.py')).read()
exec(src.split('results = {}')[0])
def ascend_path(N0, Fp, Npole, smax=60., Rmax=8.5):
    def v(z):
        g = Fp(z); return np.conj(g) / abs(g)
    N = N0; sarc = 0.; pts = [N]
    while sarc < smax and abs(N) < Rmax and abs(N - Npole) > 0.02:
        ds = 0.01 * max(1., abs(N))
        dp = abs(N - Npole)
        if dp < 0.6: ds = min(ds, 0.08 * dp + 1e-3)
        k1 = v(N); k2 = v(N + ds/2*k1); k3 = v(N + ds/2*k2); k4 = v(N + ds*k3)
        N = N + ds/6 * (k1 + 2*k2 + 2*k3 + k4); sarc += ds
        pts.append(N)
    return np.array(pts)

fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
fig.subplots_adjust(wspace=0.10)
for idx_p, (ax, rr_, lab) in enumerate(zip(axs, (0.7, 1.2), ('(a)', '(b)'))):
    qf = 10.0; bt = rr_ / (3 * pi**2)
    S, Sp, Npole = SP(bt, qf)
    Fp = lambda N: 1j * Sp(N) / np.exp(1j * 0.05)
    s0 = np.sqrt(qf - 1 + 0j)
    sads = [s0 + 1j*(1 - 2*rr_), -s0 + 1j*(1 - 2*rr_), -1j - s0, -1j + s0]
    names = [r'$\bar N_1$', r'$\bar N_2$', r'$\bar N_3$', r'$\bar N_4$']
    cols6 = [OI['blue'], OI['blue'], OI['verm'], OI['verm']]
    ax.axhline(0, color=OI['grey'], lw=0.4, alpha=0.4, zorder=0)
    ax.axvline(0, color=OI['grey'], lw=0.4, alpha=0.4, zorder=0)
    ax.plot([0, 8.4], [0, 0], color=OI['green'], lw=2.8, alpha=0.42, zorder=1)
    ax.plot(Npole.real, Npole.imag, 's', color=OI['black'], ms=4.5, mec='white', mew=0.35, zorder=6)
    for Ns, nm, c in zip(sads, names, cols6):
        eps = 1e-6; F2 = (Fp(Ns + eps) - Fp(Ns - eps)) / (2*eps)
        phi = -np.angle(F2) / 2
        for sgn in (+1, -1):
            p = ascend_path(Ns + sgn*1e-4*np.exp(1j*phi), Fp, Npole)
            ax.plot(p.real, p.imag, color=c, lw=1.0, alpha=0.92, zorder=3)
        ax.plot(Ns.real, Ns.imag, 'o', color=c, ms=3.9, mec='white', mew=0.35, zorder=6)
        dx = 0.48 if (rr_ > 1 and nm == r'$\bar N_1$') else 0.14
        dy = -0.18 if (rr_ > 1 and nm == r'$\bar N_1$') else (0.16 if Ns.imag > -1 else -0.35)
        ax.annotate(nm, (Ns.real + dx, Ns.imag + dy), fontsize=7.6, color=c)
    ax.annotate('pole', (Npole.real + 0.28, Npole.imag - 0.10), fontsize=7.0, va='center')
    ax.text(5.8, 0.20, 'contour', color=OI['green'], fontsize=7.5, ha='center')
    ax.text(0.025, 0.93, lab + rf'  $r={rr_}$', transform=ax.transAxes, fontsize=8.8, va='top')
    if idx_p == 0:
        ax.plot([], [], '-', color=OI['blue'], lw=1.2, label=r'$\bar N_{1,2}$ ascent')
        ax.plot([], [], '-', color=OI['verm'], lw=1.2, label=r'HH ($\bar N_{3,4}$) ascent')
        ax.legend(loc='upper right', fontsize=6.6, handlelength=1.4,
                  frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
    ax.set_xlim(-6.4, 8.4); ax.set_ylim(-4.4, 3.4)
    ax.set_xlabel(r'$\mathrm{Re}\,N$')
axs[0].set_ylabel(r'$\mathrm{Im}\,N$')
save(fig, 'fig6_pl_flows')
print('fig:phases, fig:flows done')

# ---------------- fig:twoparam (fig7_twoparam): two-parameter Robin scan ----------------
if _ONLY and 'fig7_twoparam' not in _ONLY:
    print('   (skipped) fig7_twoparam')
    sys.exit(0)
_QF, _L = 10.0, 2
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75))
fig.subplots_adjust(wspace=0.28)

ax = axs[0]
add_grid(ax)
ax.axvspan(0.0, 0.5, color=OI['verm'], alpha=0.075, lw=0, zorder=0)
ax.axvspan(0.5, 1.0, color=OI['sky'], alpha=0.10, lw=0, zorder=0)
_rs = np.concatenate([np.linspace(0.015, 0.36, 20), np.linspace(0.37, 0.63, 53),
                      np.linspace(0.64, 0.985, 20)])
for (_b, _c, _lab) in [(0.0, OI['blue'], r'$\beta_\phi=0$ (Dirichlet)'),
                       (0.01, OI['green'], r'$\beta_\phi=0.01$'),
                       (0.05, OI['orange'], r'$\beta_\phi=0.05$'),
                       (1e6, OI['purp'], r'$\beta_\phi\to\infty$ (Neumann)')]:
    _vals = [_tps.c_of(_r, _QF, _L, _b, n=3000) for _r in _rs]
    ax.plot(_rs, _vals, '-', color=_c, lw=1.15, label=_lab, zorder=3)
ax.axhline(0, color=OI['black'], lw=0.55, zorder=2)
ax.axvline(0.5, color=OI['black'], lw=0.65, ls=':', zorder=2)
ax.set_xlim(0.0, 1.0)
ax.set_xlabel(r'$r=\tilde\beta/\tilde\beta_c$')
ax.set_ylabel(r'$c_2$')
ax.legend(fontsize=6.3, loc='upper right', handlelength=1.4,
          frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
ax.text(0.025, 0.92, '(a)', transform=ax.transAxes, fontsize=8.8, va='top')

def _last_crossing(l, b, lo=0.05, hi=0.62, step=0.005):
    rs = np.arange(lo, hi + step/2, step)
    v = [_tps.c_of(_r, _QF, l, b, n=3000) for _r in rs]
    idx = [i for i in range(len(rs)) if v[i] > 0]
    if not idx or idx[-1] == len(rs) - 1:
        return None
    a_, b_ = rs[idx[-1]], rs[idx[-1] + 1]
    for _ in range(40):
        m_ = 0.5 * (a_ + b_)
        if _tps.c_of(m_, _QF, l, b, n=3000) > 0: a_ = m_
        else: b_ = m_
    return 0.5 * (a_ + b_)

ax = axs[1]
add_grid(ax)
_ls = [2, 3, 5, 8, 12, 20, 32, 50]
for (_b, _mk, _cc, _lab) in [(-0.01j, 'o', OI['verm'], r'$\beta_\phi=-0.01\,i$'),
                             (-0.026j, 's', OI['orange'], r'$\beta_\phi=-0.026\,i$'),
                             (-1.0j, '^', OI['purp'], r'$\beta_\phi=-i$')]:
    _fl = [_last_crossing(_l, _b) for _l in _ls]
    _x = [l for l, f in zip(_ls, _fl) if f is not None]
    _y = [f for f in _fl if f is not None]
    ax.semilogx(_x, _y, _mk + '-', color=_cc, ms=3.8, lw=1.1, mec='white', mew=0.35, label=_lab, zorder=3)
ax.axhline(0.5, color=OI['black'], lw=0.75, ls=':', zorder=2)
ax.text(4.2, 0.511, r'$r=1/2$ (all-mode threshold)', fontsize=6.5, color=OI['black'])
ax.set_xticks(_ls)
ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
ax.set_xticks([], minor=True)
ax.set_xlabel(r'multipole $\ell$')
ax.set_ylabel(r'threshold $r_*(\ell)$')
ax.set_ylim(0.30, 0.538)
ax.legend(fontsize=6.5, loc='lower right', handlelength=1.4,
          frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
ax.text(0.025, 0.92, '(b)', transform=ax.transAxes, fontsize=8.8, va='top')
save(fig, 'fig7_twoparam')
print('fig:twoparam done')
