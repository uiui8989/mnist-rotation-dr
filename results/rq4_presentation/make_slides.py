"""Slide figures for the RQ4 findings (16:9, large fonts). Data: results/rq4_noise_ae_tuning/paper_numbers_by_split.csv."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path("/tmp/repo"); OUT = ROOT / "results" / "rq4_presentation"; OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(ROOT / "results" / "rq4_noise_ae_tuning" / "paper_numbers_by_split.csv")
SIG = [0.0, 0.2, 0.4, 0.6]
SHOW = [("pixel", "pixels (baseline)", "#222222", "o", "-"),
        ("PCA q=50", "PCA (q = 50)", "#1b9e77", "s", "-"),
        ("LE q=5, tuned (Gaussian k=20)", "Laplacian eigenmaps (q = 5)", "#7570b3", "^", "-"),
        ("UMAP q=5, tuned (k=50)", "UMAP (q = 5)", "#1f78b4", "v", "-"),
        ("AE q=32", "autoencoder (q = 32)", "#d95f02", "P", "-")]
plt.rcParams.update({"font.size": 18, "axes.titlesize": 22, "axes.labelsize": 20, "legend.fontsize": 16,
                     "xtick.labelsize": 17, "ytick.labelsize": 17, "axes.spines.top": False, "axes.spines.right": False})
def style(ax):
    ax.set_xticks(SIG); ax.set_xlabel("noise level $\\sigma$"); ax.grid(alpha=.25)
def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white"); plt.close(fig)

# (1) tilt error
fig, ax = plt.subplots(figsize=(12.8, 7.2))
g = d.groupby(["code", "sigma"]).angle_error
for code, lab, col, mk, ls in SHOW:
    mu, lo, hi = g.mean()[code][SIG], g.min()[code][SIG], g.max()[code][SIG]
    ax.plot(SIG, mu, ls, color=col, marker=mk, ms=11, lw=3.2, label=lab)
    ax.fill_between(SIG, lo, hi, color=col, alpha=.12)
pc = [np.load(ROOT / "results" / "rq4_noise_pca" / "cache" / f"split{s}.npz")["phi"] for s in range(5)]
guess0 = np.mean([np.median(np.abs(p[::20])) for p in pc])
ax.axhline(guess0, color="gray", ls="--", lw=2.2, label="always answer 0°")
style(ax); ax.set_ylabel("median tilt error (degrees)"); ax.set_ylim(0, None)
ax.set_title("Tilt error on test forms of 20 digits")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); save(fig, "slide_tilt_error")

# (2) pixel 5-NN accuracy after correction
fig, ax = plt.subplots(figsize=(12.8, 7.2))
a = d.groupby(["code", "sigma"]).mean(numeric_only=True)
ref = d[d.code == "pixel"].groupby("sigma")[["pix_uncorrected", "pix_oracle"]].mean()
ax.plot(SIG, ref.pix_oracle[SIG], color="#9a9a9a", lw=3, ls="-", label="true tilt undone (best possible)")
for code, lab, col, mk, ls in SHOW:
    ax.plot(SIG, a.loc[code].pix_corrected[SIG], ls, color=col, marker=mk, ms=11, lw=3.2, label=lab)
ax.plot(SIG, ref.pix_uncorrected[SIG], color="#9a9a9a", lw=3, ls=":", marker="x", ms=11, label="no correction")
style(ax); ax.set_ylabel("digits recognised (pixel 5-NN)")
ax.set_ylim(0.70, 0.93); ax.set_yticks(np.arange(0.70, 0.931, 0.02)); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_title("Accuracy after each method's correction")
ax.legend(frameon=False, loc="lower left", ncol=2)
fig.tight_layout(); save(fig, "slide_accuracy")
print(a.loc[[c for c, *_ in SHOW]].pix_corrected.unstack().round(3)); print(ref.round(3)); print("guess0", round(guess0, 1))
