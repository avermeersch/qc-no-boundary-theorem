# ================================================================================
#  weightfig.py -- fig:weight (fig8_weight): leading weight and Lambda-derivative.
#  Output: figs_pub/fig8_weight.pdf and .png.  Run from the repository root.
# ================================================================================
import os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'verification'))
from two_param_scan import c_of                                    # noqa: E402

OI = dict(blue='#0072B2', verm='#D55E00', green='#009E73', orange='#E69F00',
          black='#000000', grey='#888888')
plt.rcParams.update({
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
    'axes.labelsize': 9.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 6.7, 'axes.linewidth': 0.75,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3.2, 'ytick.major.size': 3.2,
    'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'lines.solid_capstyle': 'round', 'legend.frameon': False,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.025,
})
pi = np.pi
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75))
fig.subplots_adjust(wspace=0.26)

ax = axs[0]
ax.grid(True, which='major', color=OI['grey'], lw=0.45, ls=':', alpha=0.35, zorder=0)
r = np.linspace(0, 1.6, 400)
u = np.where(r < 1, 1 - 2*r, -1.0)
raw = np.where(r < 1, 1 - 2*(1 - r)**3, 1.0)
norm = -u**2 * (3*r + 2*u) / 2
ax.plot(r, raw, '--', color=OI['grey'], lw=1.1, label='boundary action as written', zorder=3)
ax.plot(r, norm, '-', color=OI['blue'], lw=1.4, label='initial state normalized', zorder=4)
ax.axhline(0, color=OI['black'], lw=0.55, zorder=2)
ax.axvline(0.5, color=OI['grey'], lw=0.6, ls=':', zorder=2)
ax.axvline(1.0, color=OI['grey'], lw=0.6, zorder=2)
ax.set_xlim(0, 1.6); ax.set_ylim(-1.6, 1.25)
ax.set_xlabel(r'$r=\tilde\beta/\tilde\beta_c$')
ax.set_ylabel(r'$\hbar\ln|\Psi|\,/\,4\pi^2$')
ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
ax.text(0.025, 0.92, '(a)', transform=ax.transAxes, fontsize=8.8, va='top')

ax = axs[1]
ax.grid(True, which='major', color=OI['grey'], lw=0.45, ls=':', alpha=0.35, zorder=0)
uu = np.linspace(-0.98, 0.98, 197)
ax.axvspan(0, 1, color=OI['verm'], alpha=0.08, lw=0, zorder=0)
ax.axvspan(-1, 0, color=OI['blue'], alpha=0.06, lw=0, zorder=0)
ax.plot(uu, uu * (3 - uu**2) / 2, '-', color=OI['green'], lw=1.4,
        label=r'$\partial_\Lambda\ln|\Psi|\,/\,(12\pi^2/\Lambda^2)$', zorder=3)
c2 = np.array([c_of((1 - x)/2, 10.0, 2, 0.0, n=3000) for x in uu]) / (pi**2 * 24 * 10 / 18)
ax.plot(uu, c2, '-', color=OI['orange'], lw=1.15, label=r'$c_2\,/\,|c_2^{\rm HH}|$', zorder=4)
ax.axhline(0, color=OI['black'], lw=0.55, zorder=2)
ax.axvline(0, color=OI['grey'], lw=0.6, ls=':', zorder=2)
ax.set_xlim(1, -1); ax.set_ylim(-3.2, 3.2)
ax.set_xlabel(r'$u=\mathrm{Im}\,\bar N\;\;(\mathrm{increasing}\; r \rightarrow)$')
ax.set_ylabel('')
ax.text(0.52, -2.68, 'tunneling-like\nunstable', ha='center', va='center',
        fontsize=6.5, color=OI['verm'], linespacing=1.3)
ax.text(-0.50, 2.68, 'no-boundary-like\nstable', ha='center', va='center',
        fontsize=6.5, color=OI['blue'], linespacing=1.3)
ax.legend(loc='lower left', bbox_to_anchor=(0.01, 0.20), fontsize=6.2,
          handlelength=1.2, handletextpad=0.45,
          frameon=True, facecolor='white', framealpha=0.90, edgecolor='none')
ax.text(0.025, 0.92, '(b)', transform=ax.transAxes, fontsize=8.8, va='top')

fig.savefig('figs_pub/fig8_weight.pdf')
fig.savefig('figs_pub/fig8_weight.png', dpi=400)
print('   fig8_weight')
