"""Methods schematic: train once on simulations, then infer per field (MCMC).

Matches the deck's METHODS slide style (off-white, blue serif, rounded boxes).
No title: the slide carries it.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse
from pathlib import Path

BG, BLUE, PALE = "#ECEBE4", "#0B4DA2", "#B9C9E2"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Georgia", "DejaVu Serif"],
    "mathtext.fontset": "stix", "text.color": BLUE,
})

ax = None


def new(ylo, yhi):
    global ax
    f = plt.figure(figsize=(14, 0.1404 * (yhi - ylo)), facecolor=BG)
    ax = f.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(-0.5, 100.8); ax.set_ylim(ylo, yhi); ax.axis("off")
    return f


def save(f, name):
    out = Path(__file__).with_name(name)
    f.savefig(out, dpi=200, facecolor=BG)
    print(out)

W, H = 20, 15
TOP, BOT = 0, 0


def box(x, y, num, head, body, w=W, h=H, fill=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=fill or BG, ec=BLUE, lw=2))
    lab = f"{num}   {head}" if num else head
    ax.text(x + 1.6, y + h - 2.1, lab, fontsize=17, fontweight="bold", va="center")
    ax.plot([x + 1.6, x + w - 1.6], [y + h - 4.0] * 2, color=BLUE, lw=1)
    ax.text(x + 1.6, y + h - 5.4, body, fontsize=12.5, va="top", linespacing=1.55)


def arrow(p, q, conn="arc3"):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2,
                                          mutation_scale=18, connectionstyle=conn,
                                          shrinkA=0, shrinkB=0))


def row_label(y, s):
    ax.text(2, y, s, fontsize=11.5, fontweight="bold", va="center")


# ---- panel A: training -----------------------------------------------------
fig = new(-2, H + 6)
row_label(TOP + H + 3.2, "TRAIN ONCE, ON SIMULATIONS")
xs = [2, 28, 54, 80]
box(xs[0], TOP, "1", "Draw",
    r"$\sigma_8,\ \Omega_{\rm m},\ \epsilon_*,\ \alpha_*,\ \sigma_{\rm UV}$" "\nfrom wide priors")
box(xs[1], TOP, "2", "Simulate",
    "zeus21 UVLF\n" r"$\rightarrow$ galaxies + errors" "\n"
    r"$\rightarrow$ survey selection" "\n" r"$\approx$10,000 mock catalogues")
box(xs[2], TOP, "3", "Compress",
    "Deep Sets network:\nany number, any order\n" r"$\rightarrow$ fixed-length summary")
box(xs[3], TOP, "4", "Learn",
    "normalizing flow\n" r"$\rightarrow q(\theta\,|\,{\rm galaxies})$" "\n"
    "count emulator\n" r"$\rightarrow$ expected $N(\theta)$")
for a, b in zip(xs[:-1], xs[1:]):
    arrow((a + W + 0.8, TOP + H / 2), (b - 0.8, TOP + H / 2))

save(fig, "methods_A_training.png")

# ---- panel B: inference ----------------------------------------------------
fig = new(-2, H + 10)
row_label(BOT + H + 6.0, "THEN, FOR EACH OBSERVED FIELD")
CX, CW = 34, 32
box(2, BOT, "", "Observed field", r"mock $z \approx 9$ catalogue" "\n" r"$N = 775$ galaxies" "\n" "(truth known)")
box(CX, BOT, "5", "Combine (MCMC)",
    r"$p(\theta\,|\,{\rm data}) \;\propto\; q(\theta\,|\,{\rm galaxies})\ \times\ {\rm Poisson}(N\,|\,\theta)$"
    "\n\n\n" "sampled with emcee",
    w=CW)
for x, s in [(45.9, "the network:\nwhich galaxies"), (55.2, "the count:\nhow many")]:
    ax.text(x, BOT + H - 8.0, s, fontsize=11, style="italic", ha="center", va="top", alpha=0.85)
box(80, BOT, "", "Result",
    r"$\sigma_8,\ \Omega_{\rm m}$ posterior" "\n" r"$\sigma_{\rm UV}$ averaged out")
arrow((22.8, BOT + H / 2), (CX - 0.8, BOT + H / 2))
arrow((CX + CW + 0.8, BOT + H / 2), (79.2, BOT + H / 2))

# trained models (from panel A, box 4 sits directly above x=90) feed the MCMC
YT, YE = H + 10, H + 4.2
ax.plot([90, 90, CX + CW / 2], [YT, YE, YE], color=BLUE, lw=2, solid_capstyle="butt")
arrow((CX + CW / 2, YE), (CX + CW / 2, H + 0.6))
ax.text(70, YE + 0.9, "trained models (from step 4)", fontsize=11.5, style="italic", ha="center")

# small icons ---------------------------------------------------------------
rng = np.random.default_rng(3)
px, py = 14 + 6 * rng.random(40), 1.5 + 5 * rng.beta(2, 1.3, 40)
ax.scatter(px, py, s=9, color=BLUE, alpha=0.75, lw=0)
for s, a in [(1.0, 0.55), (2.0, 0.25)]:
    ax.add_patch(Ellipse((95.5, 4.2), 3.4 * s, 1.6 * s, angle=30, fc=BLUE, alpha=a, lw=0))
ax.plot(95.6, 4.3, "o", color="k", ms=4)

save(fig, "methods_B_inference.png")
