"""
Three separate publication-ready figures — all 5 fixes applied.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LightSource, Normalize
from matplotlib.ticker import MultipleLocator

# ── Simulation data (n=8, 300 trials) ────────────────────────────────────────
t_data = np.array([0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75])
D_cl   = np.array([0.9978, 0.9979, 0.9982, 0.9983, 0.9978, 0.9983, 0.9980])
D_id   = np.array([0.9961, 0.9961, 0.9961, 0.9961, 0.9961, 0.9961, 0.9961])
D_hp   = np.array([0.9975, 0.9969, 0.9959, 0.9931, 0.9833, 0.9463, 0.8083])
bound  = np.array([0.375,  0.3125, 0.250,  0.1875, 0.125,  0.0625, 0.000 ])
I_t_n  = np.array([-0.75, -0.50, -0.25,  0.00, +0.25, +0.50, +0.75])

BG = "#FFFFFF"
ls = LightSource(azdeg=210, altdeg=45)

t_fine   = np.linspace(t_data.min(), t_data.max(), 200)
lam_fine = np.linspace(0, 1, 200)
T, L     = np.meshgrid(t_fine, lam_fine)

Dcl_t  = np.interp(t_fine, t_data, D_cl)
Dhp_t  = np.interp(t_fine, t_data, D_hp)
Gap_row = Dcl_t - Dhp_t


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10
})


def style_3d(ax):
    ax.set_facecolor('white')
    ax.tick_params(colors='black', labelsize=8)

    # remove dark panes
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    # clean axes
    for spine in [ax.xaxis, ax.yaxis, ax.zaxis]:
        spine.line.set_color('black')

    ax.xaxis.label.set_color('black')
    ax.yaxis.label.set_color('black')
    ax.zaxis.label.set_color('black')
    ax.title.set_color('black')

    ax.grid(True, alpha=0.15)

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Raw distortion surface (left panel)
# Fix 4: clear label explaining why it's nearly flat
# ════════════════════════════════════════════════════════════════════════════
fig1, ax1 = plt.subplots(1, 1, figsize=(7, 6),
                          subplot_kw={'projection': '3d'})
fig1.patch.set_facecolor(BG)
style_3d(ax1)

Z = np.outer(1 - lam_fine, Dcl_t) + np.outer(lam_fine, Dhp_t)

z_min, z_max = 0.78, 1.01
norm1 = Normalize(vmin=z_min, vmax=z_max)
rgb1  = ls.shade(Z, cmap=cm.plasma_r, norm=norm1, vert_exag=0.35, blend_mode='soft')

ax1.plot_surface(T, L, Z, facecolors=rgb1, rstride=2, cstride=2,
                 linewidth=0, antialiased=True, alpha=0.95)

ax1.plot(t_fine, np.zeros_like(t_fine), np.interp(t_fine, t_data, D_cl),
         color='#FF4444', lw=2.5, zorder=10, label='Classical  (λ = 0)')
ax1.plot(t_fine, np.ones_like(t_fine),  np.interp(t_fine, t_data, D_hp),
         color='#44FF88', lw=2.5, ls='--', zorder=10, label='HP decoder  (λ = 1)')

ax1.set_zlim(z_min, z_max)
ax1.set_xlabel('t / t_Page',       labelpad=8, fontsize=10)
ax1.set_ylabel('Decoder power λ',  labelpad=8, fontsize=10)
ax1.set_zlabel('Distortion D*',    labelpad=8, fontsize=10)

# Fix 4: honest subtitle explaining the near-flatness
ax1.set_title('Raw Distortion  D*(t, λ)\n'
              '(nearly maximal — strong scrambling suppresses recovery)',
              fontsize=10, fontweight='bold', pad=10)

ax1.view_init(elev=28, azim=-55)
ax1.legend(fontsize=9, loc='upper right',
            labelcolor='black', facecolor='white', edgecolor='black')

sm1 = cm.ScalarMappable(cmap=cm.plasma_r, norm=norm1)
sm1.set_array(Z)
cb1 = fig1.colorbar(sm1, ax=ax1, shrink=0.55, pad=0.09, format='%.3f')
cb1.ax.yaxis.set_tick_params(color='black', labelsize=7)
cb1.ax.set_ylabel('D*(t, λ)', color='black', fontsize=9)
# ax1.set_box_aspect((1.2, 1.0, 0.6))

plt.setp(cb1.ax.yaxis.get_ticklabels(), color='black')

# Fix 5: caption
fig1.text(0.5, -0.04,
    r" Raw distortion $D^*(t,\lambda)$ across evaporation time and decoder power "
    r"($n=8$ qubits, 300 trials).""\n"
    r"$\lambda=0$: classical decoder.  $\lambda=1$: approximate HP decoder.  "
    r"The surface remains close to unity throughout""\n"
    r"due to strong Haar-random scrambling; the gap opens only at late times (high $t/t_P$, $\lambda=1$).",
    ha='center', fontsize=8, color="#131313", wrap=True,
    transform=fig1.transFigure)

plt.tight_layout()
plt.savefig('./fig1_raw_distortion.png',
            dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print("✓ Figure 1 saved")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — QC-gap surface  ΔD(t, λ)
# Fix 2: unified notation  ΔD(t) = D_cl(t) − D_HP(t)
# ════════════════════════════════════════════════════════════════════════════
fig2, ax2 = plt.subplots(1, 1, figsize=(7, 6),
                          subplot_kw={'projection': '3d'})
fig2.patch.set_facecolor(BG)
style_3d(ax2)

G = np.outer(lam_fine, Gap_row)   # (200, 200)

norm2 = Normalize(vmin=0, vmax=Gap_row.max())
rgb2  = ls.shade(G, cmap=cm.viridis, norm=norm2, vert_exag=1.0, blend_mode='soft')

ax2.plot_surface(T, L, G, facecolors=rgb2, rstride=2, cstride=2,
                 linewidth=0, antialiased=True, alpha=0.95)

# Fix 2: unified label  ΔD(t)
ax2.plot(t_fine, np.ones_like(t_fine), Gap_row,
         color='#FFFF44', lw=2.5, zorder=10,
         label=r'$\Delta D(t) = D_\mathrm{cl}(t) - D_\mathrm{HP}(t)$  at  λ = 1')
ax2.plot(t_fine, np.zeros_like(t_fine), np.zeros_like(t_fine),
         color='black', lw=1.5, ls=':', alpha=0.5, zorder=10,
         label='No gap (λ = 0, classical only)')

# Page-time marker
ax2.plot([1, 1], [0, 1], [0, 0], color='#FF8844', lw=1.5, ls='--', alpha=0.8)
ax2.text(1.02, 0.5, 0.003, 'Page time', color='#FF8844', fontsize=8)

# Fix 2: max ΔD annotation
max_gap = Gap_row.max()
idx_max = np.argmax(Gap_row)
ax2.text(t_fine[idx_max], 1.05, max_gap + 0.005,
         f'max ΔD ≈ {max_gap:.2f}',
         color='#FFFF44', fontsize=8, ha='center')
ax2.set_box_aspect((1.2, 1.0, 0.6))
ax2.set_zlim(0, 0.22)
ax2.set_xlabel('t / t_Page',               labelpad=8, fontsize=10)
ax2.set_ylabel('Decoder power λ',           labelpad=8, fontsize=10)
ax2.set_zlabel(r'QC-gap  $\Delta D(t,\lambda)$', labelpad=8, fontsize=10)

ax2.set_title(r'QC-Gap Surface  $\Delta D(t,\lambda) = D_\mathrm{cl}(t) - D_\mathrm{HP}(t)$'
              '\nGap emerges post-Page; classical decoders cannot close it',
              fontsize=10, fontweight='bold', pad=10)

ax2.view_init(elev=28, azim=-55)
ax2.legend(fontsize=8.5, loc='upper left',
           labelcolor='black', facecolor="#ffffff", edgecolor='#000000')

sm2 = cm.ScalarMappable(cmap=cm.viridis, norm=norm2)
sm2.set_array(G)
cb2 = fig2.colorbar(sm2, ax=ax2, shrink=0.55, pad=0.09, format='%.3f')
cb2.ax.yaxis.set_tick_params(color='black', labelsize=7)
cb2.ax.set_ylabel(r'$\Delta D(t,\lambda)$', color='black', fontsize=9)
plt.setp(cb2.ax.yaxis.get_ticklabels(), color='black')

# Fix 5: caption
fig2.text(0.5, -0.04,
    r"  QC-gap surface $\Delta D(t,\lambda) = D_\mathrm{cl}(t) - D(t,\lambda)$ "
    r"measuring the improvement of a $\lambda$-powered decoder""\n"
    r"over classical decoding.  The gap is zero before the Page time and rises to "
    r"$\max\,\Delta D \approx 0.19$ at complete evaporation,""\n"
    r"demonstrating that quantum decoders gain access to information inaccessible to any classical agent.",
    ha='center', fontsize=8, color="#1A1A1A", wrap=True,
    transform=fig2.transFigure)

plt.tight_layout()
plt.savefig('./fig2_qcgap_surface.png',
            dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print("✓ Figure 2 saved")
# ════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — 2D summary (FINAL FIXED VERSION)
# ════════════════════════════════════════════════════════════════════════════
fig3, ax3 = plt.subplots(figsize=(8, 6))
fig3.patch.set_facecolor(BG)
ax3.set_facecolor(BG)

# Axes styling
ax3.tick_params(colors='black', labelsize=9)
for sp in ax3.spines.values():
    sp.set_color('black')

ax3.xaxis.label.set_color('black')
ax3.yaxis.label.set_color('black')
ax3.title.set_color('black')

# ── Decoder curves ───────────────────────────────────────────
ax3.plot(t_data, D_id, 'o--', color="#616161", lw=1.8, ms=6,
         label='Identity decoder (floor)')
ax3.plot(t_data, D_cl, 's--', color="#C62828", lw=2.0, ms=7,
         label=r'Classical decoder  $D_\mathrm{cl}(t)$')
ax3.plot(t_data, D_hp, '^-',  color="#1565C0", lw=2.4, ms=8,
         label=r'HP decoder  $D_\mathrm{HP}(t)$')

# ── Theorem 1 bound ─────────────────────────────────────────
ax3.plot(t_data, bound, '-', color='black', lw=2.5,
         label='Theorem 1 Bound A (dynamic)')

# ── QC-gap shading ──────────────────────────────────────────
gap_max = max(D_cl - D_hp)
ax3.fill_between(t_data, D_cl, D_hp,
                 alpha=0.30, color="#90CAF9",
                 label=rf'$\Delta D(t)$ (max ≈ {gap_max:.2f})')

# ── Excluded region ─────────────────────────────────────────
ax3.fill_between(t_data, bound, 0.75,
                 alpha=0.15, color='#9E9E9E',
                 label='Region excluded by Theorem 1')

# ── Page time marker ────────────────────────────────────────
ax3.axvline(1, color="#424242", ls='--', lw=1.8)
ax3.text(1.02, 0.762, 'Page time', color='#F57C00', fontsize=9, va='bottom')

# ── Bound annotation ────────────────────────────────────────
ax3.annotate(
    'Bound A tracks coherent\ninformation $I_t = 2k - n$\n(Page curve)',
    xy=(1.0, 0.1875),
    xytext=(0.38, 0.815),
    fontsize=8.5, color='black',
    arrowprops=dict(arrowstyle='->', color='black', lw=1.4,
                    connectionstyle='arc3,rad=0.25'),
    bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#9E9E9E', alpha=0.95)
)

# ── QC-gap arrow ────────────────────────────────────────────
ax3.annotate('',
    xy=(t_data[-1], D_hp[-1]),
    xytext=(t_data[-1], D_cl[-1]),
    arrowprops=dict(arrowstyle='<->', color="#F9A825", lw=2.2))

ax3.text(t_data[-1] + 0.03,
         (D_cl[-1] + D_hp[-1]) / 2,
         f'ΔD = {D_cl[-1] - D_hp[-1]:.3f}',
         color="#F9A825", fontsize=9, va='center', fontweight='bold')

# ── Labels & title ──────────────────────────────────────────
ax3.set_xlabel('Evaporation time   $t / t_{\\mathrm{Page}}$', fontsize=11)
ax3.set_ylabel('Trace Distance  $D^*$', fontsize=11)

ax3.set_title(
    'Distortion–Time Structure and QC-Gap in Black Hole Evaporation\n'
    r'$n = 8$ qubits, 300 trials; Theorem 1 bound tracks Page curve',
    fontsize=11, fontweight='bold', pad=10
)

# ── Limits & grid ───────────────────────────────────────────
ax3.set_xlim(0.10, 1.97)
ax3.set_ylim(0.75, 1.02)
ax3.yaxis.set_major_locator(MultipleLocator(0.05))
ax3.grid(True, alpha=0.15, color='#BDBDBD')

# ── Legend ─────────────────────────────────────────────────
ax3.legend(fontsize=8.5, loc='lower left',
           labelcolor='black', facecolor='white',
           edgecolor='black', framealpha=0.9)

# ── Caption ─────────────────────────────────────────────────
fig3.text(0.5, -0.07,
    r"2D summary of decoder performance and the dynamic lower bound ($n=8$ qubits). "
    r"The black curve (Bound A) is derived from Theorem 1 via the quantum Fano inequality "
    r"and tracks the Page curve through coherent information $I_t = 2k - n$. "
    r"The shaded region $\Delta D(t) = D_\mathrm{cl}(t) - D_\mathrm{HP}(t)$ quantifies "
    r"the quantum-over-classical advantage (QC-gap), which emerges after the Page time "
    r"and reaches $\max\,\Delta D \approx 0.19$ at late evaporation.",
    ha='center', fontsize=8.5, color="#262626", wrap=True,
    transform=fig3.transFigure)

plt.tight_layout()
plt.savefig('./fig3_2d_summary.png',
            dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()


print("✓ Figure 3 saved")
print("\nAll three figures complete.")