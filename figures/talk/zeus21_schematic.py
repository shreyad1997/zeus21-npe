"""Schematic: zeus21 UVLF = halo mass function x brightness per halo.

Curves are computed (not hand-drawn) so the panels are mutually consistent:
  * HMF: Press-Schechter-like, sigma(M) power law, two sigma8 values (z~9,
    so every relevant halo is rare -> higher sigma8 raises counts at all M).
  * Brightness: SFR = f*(M) * Mdot(M), f* a double power law bending at M_c.
  * UVLF: sum over halos with Gaussian scatter sigma_UV (not a literal product).
UVLF uses the standard convention: bright (negative M_UV) on the left.
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BG, RED, RED2, BAND = "#EFEBE4", "#B5262A", "#C96A6A", "#E2C7C4"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Georgia", "DejaVu Serif"],
    "mathtext.fontset": "stix", "text.color": RED, "axes.edgecolor": RED,
    "axes.labelcolor": RED, "axes.linewidth": 1.4,
})

lm = np.linspace(9, 12, 400)                      # log10 halo mass
dlm = lm[1] - lm[0]


def hmf(s8):
    sig = 0.95 * (s8 / 0.81) * 10 ** (-0.16 * (lm - 9))   # sigma(M) at z~9
    nu = 1.686 / sig
    return np.log10(nu * np.exp(-nu**2 / 2) / 10**lm)    # dn/dlnM (arb.)


def log_sfr(lm, eps=0.1, alpha=0.5, beta=-0.5, lmc=11.5):
    x = 10 ** (lm - lmc)
    fstar = 2 * eps / (x**-alpha + x**-beta)
    return np.log10(fstar * 10 ** (1.1 * lm))             # Mdot ~ M^1.1


def uvlf(muv, s8=0.81, sig_uv=0.4):
    m_mean = -2.5 * log_sfr(lm)
    m_mean += -20.0 - np.interp(11.0, lm, m_mean)         # 1e11 halo -> -20
    n = 10 ** hmf(s8)
    p = np.exp(-0.5 * ((muv[:, None] - m_mean) / sig_uv) ** 2)
    return np.log10((p * n).sum(1) * dlm)


fig = plt.figure(figsize=(11.04, 7.24), facecolor=BG)
fig.text(0.5, 0.885, r"zeus21: how many halos $\times$ how bright each one is",
         ha="center", fontsize=20, style="italic")
boxes = [0.065, 0.385, 0.705]
axs = [fig.add_axes([x, 0.36, 0.21, 0.40], facecolor=BG) for x in boxes]
for ax, t in zip(axs, ["Halo mass function", "Brightness per halo",
                       "UV luminosity function"]):
    ax.set_title(t, fontsize=17, fontweight="bold", pad=22)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

# 1. halo mass function
a = axs[0]
hi, lo = hmf(0.95), hmf(0.70)
a.plot(lm, hi, color=RED, lw=2.4, label=r"clumpier ($\sigma_8$ high)")
a.plot(lm, lo, color=RED2, lw=2.4, ls=(0, (4, 2.5)),
       label=r"smoother ($\sigma_8$ low)")
a.set_xlim(8.9, 12.05); a.set_ylim(hi.min() - 0.3, hi.max() + 0.6)
a.set_xlabel("halo mass", fontsize=13); a.set_ylabel("number of halos", fontsize=13)
a.legend(loc="upper right", frameon=False, fontsize=10.5, handlelength=2.2)

# 2. brightness per halo
a = axs[1]
y = log_sfr(lm)
a.fill_between(lm, y - 0.45, y + 0.45, color=BAND, lw=0)
a.plot(lm, y, color=RED, lw=2.4)
a.axvline(11.5, color=RED, lw=0.9, ls=":", alpha=0.7)
a.text(11.45, y.max() + 0.45, r"bend at $M_{\rm c}$", fontsize=10.5, ha="right", va="top")
a.set_xlim(9, 12); a.set_ylim(y.min() - 0.5, y.max() + 0.6)
a.set_xlabel("halo mass", fontsize=13); a.set_ylabel("galaxy brightness", fontsize=13)
for i, s in enumerate([r"$\epsilon_*$  sets the height",
                       r"$\alpha_*$  sets the slope",
                       r"$\sigma_{\rm UV}$  sets the spread"]):
    a.text(0.03, 0.86 - 0.085 * i, s, transform=a.transAxes, fontsize=10.5)

# 3. UV luminosity function (bright on the left)
a = axs[2]
muv = np.linspace(-23, -16, 300)
phi = uvlf(muv)
a.plot(muv, phi, color=RED, lw=2.4)
a.set_xlim(-23.2, -15.8); a.set_ylim(phi.min() - 0.3, phi.max() + 0.5)
a.set_xlabel(r"$M_{\rm UV}$  ($\leftarrow$ brighter)", fontsize=13)
a.set_ylabel("number of galaxies", fontsize=13)

for x, s in [(0.316, r"$\times$"), (0.636, "=")]:
    fig.text(x, 0.56, s, ha="center", va="center", fontsize=34)

for x, head, sub in [
        (boxes[0], "COSMOLOGY", r"$\sigma_8,\ \Omega_{\rm m}$"),
        (boxes[1], "GALAXY PHYSICS", r"$\epsilon_*,\ \alpha_*,\ \sigma_{\rm UV}$"),
        (boxes[2], "WHAT WE OBSERVE", r"the $z \sim 9$ catalogue")]:
    fig.text(x + 0.105, 0.215, head, ha="center", fontsize=12.5, fontweight="bold")
    fig.text(x + 0.105, 0.16, sub, ha="center", fontsize=15)
fig.text(boxes[1] + 0.105, 0.115, r"(+ halo growth rate, set by $\Omega_{\rm m}$)",
         ha="center", fontsize=10.5, style="italic", alpha=0.85)

out = Path(__file__).with_name("zeus21_schematic.png")
fig.savefig(out, dpi=200, facecolor=BG)
print(out)
