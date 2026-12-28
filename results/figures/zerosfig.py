"""fig:zeros (fig9_zeros): determinant zeros crossed by the contour deformation.

Reads data/thimble_zero_defence.json (written by verification/thimble_zero_defence.py) and
plots, for every width and each harmonic l = 2, 3, 5, 10, the largest excess
Re F(N_b) - Re F(saddle) among the zeros enclosed by the half-line, the thimble and the arc.
Writes figs_pub/fig9_zeros.pdf and .png.  Run from the repository root.
"""
import json, math, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OI = dict(blue='#0072B2', verm='#D55E00', green='#009E73', orange='#E69F00',
          purp='#CC79A7', black='#000000', grey='#888888')
plt.rcParams.update({
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8.5,
    'axes.labelsize': 9.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.linewidth': 0.75, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3.2, 'ytick.major.size': 3.2,
    'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'legend.frameon': False, 'legend.fontsize': 7.2,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.025,
})

d = json.load(open(os.path.join(ROOT, 'data', 'thimble_zero_defence.json')))
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.grid(True, which='major', color=OI['grey'], lw=0.45, ls=':', alpha=0.35, zorder=0)
ax.axhspan(0, 86, color=OI['verm'], alpha=0.05, lw=0, zorder=0)
ax.axhspan(-12, 0, color=OI['blue'], alpha=0.06, lw=0, zorder=0)

# Unified harmonic colors matching fig5_perturbations: l = 2, 3, 5, 10
specs = ((2, OI['blue'], 'o'), (3, OI['orange'], 's'),
         (5, OI['green'], '^'), (10, OI['purp'], 'D'))
for ell, col, mk in specs:
    xs, ys = [], []
    for e in d.values():
        if e['l'] != ell: continue
        sw = [z['ReF'] - e['ReFsaddle'] for z in e['zeros'] if z['winding'] != 0]
        if sw:
            xs.append(e['r']); ys.append(max(sw))
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ax.plot([xs[i] for i in order], [ys[i] for i in order], mk, color=col,
            ms=4.0, mec='white', mew=0.38, label=r'$\ell=%d$' % ell, zorder=4)

# Exact universal upper bound 2 pi^2 u^2 (3 r + 2 u) for a = -1
r_grid = np.linspace(0.0, 2.0, 500)
u_grid = np.where(r_grid < 1.0, 1.0 - 2.0 * r_grid, -1.0)
env_grid = 2.0 * math.pi**2 * u_grid**2 * (3.0 * r_grid + 2.0 * u_grid)
ax.plot(r_grid, env_grid, color=OI['black'], lw=1.25, ls='--', zorder=3,
        label=r'limit $2\pi^2 u^2(3r+2u)$')

ax.axhline(0, color=OI['black'], lw=0.6, zorder=2)
ax.axvline(0.5, color=OI['grey'], lw=0.65, ls=':', zorder=2)
ax.axvline(1.0, color=OI['grey'], lw=0.65, ls='-', zorder=2)
ax.text(0.515, 53.0, r'$r=1/2$', fontsize=6.6, color='#555555', va='top')
ax.text(1.015, 53.0, r'$r=1$', fontsize=6.6, color='#555555', va='top')
ax.text(1.96, 3.0, 'zero dominates', fontsize=6.5, color=OI['verm'], ha='right', va='bottom')
ax.text(1.96, -3.2, 'saddle dominates', fontsize=6.5, color=OI['blue'], ha='right', va='top')

ax.set_xlabel(r'$r=\tilde\beta/\tilde\beta_c$')
ax.set_ylabel(r'$\mathrm{Re}\,F(N_b)-\mathrm{Re}\,F(\bar N)$')
ax.set_xlim(0, 2.0); ax.set_ylim(-12, 86)
ax.legend(loc='upper left', ncol=2, handletextpad=0.35, columnspacing=0.9,
          frameon=True, facecolor='white', framealpha=0.90, edgecolor='none')

os.makedirs(os.path.join(ROOT, 'figs_pub'), exist_ok=True)
fig.savefig(os.path.join(ROOT, 'figs_pub', 'fig9_zeros.pdf'))
fig.savefig(os.path.join(ROOT, 'figs_pub', 'fig9_zeros.png'), dpi=400)
print('fig9_zeros written')
