"""Slide version of Workflow A: tuning (q, eta) on the validation angle error C(q, eta).

Run: conda run -n nldr python results/rq4_presentation/make_tuning_workflow.py
Writes tuning_workflow.pdf / .png next to this file.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "cm"})

BOXES = [  # (title, body, face colour)
    ("1  Candidate",
     r"$(q,\eta)$ from the grid:  $q$ = embedding dimension,  $\eta$ = method settings"
     "\n" r"(e.g. LE: $\eta$ = neighbours, weighting)", "#e3ecf7"),
    ("2  Fit",
     r"on 2,000 clean training digits  $\rightarrow$  $f_{q,\eta}:\mathbb{R}^{784}\to\mathbb{R}^{q}$", "#fdf1d6"),
    ("3  Estimate the angle of each validation form",
     r"form $b$ = 20 digits rotated by an unknown $\varphi_b$, plus noise $\sigma$"
     "\n" r"$\hat\varphi_b=\arg\max_{\psi}\ \sum_{i\in b}-\log r_5\!\left(f_{q,\eta}(R_{-\psi}\,x_i)\right)$", "#e2f0e3"),
    ("4  Score",
     r"$C(q,\eta)$ = median error $|\hat\varphi_b-\varphi_b|$ over forms,"
     "\n" r"averaged over 5 splits $\times$ 4 noise levels $\sigma$  (degrees)", "#e2f0e3"),
    ("5  Select, then test once",
     r"smallest $q$ with $C(q,\eta)\leq \min C+0.5^\circ$  $\rightarrow$  $(q^\ast,\eta^\ast)$"
     "\n" r"refit $(q^\ast,\eta^\ast)$ and report on the untouched test forms", "#fbf6c8"),
]

H, GAP, W = 1.2, 0.38, 9.0
fig_h = len(BOXES) * (H + GAP) + 0.4
fig, ax = plt.subplots(figsize=(W, fig_h))
ax.set_xlim(0, W); ax.set_ylim(0, fig_h); ax.axis("off")

y = fig_h - 0.25
centres = []
for title, body, col in BOXES:
    y0 = y - H
    ax.add_patch(FancyBboxPatch((0.3, y0), W - 0.6, H, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=col, ec="#444444", lw=1.2))
    ax.text(0.5, y0 + H - 0.2, title, ha="left", va="center", fontsize=11, weight="bold")
    ax.text(W / 2, y0 + H / 2 - 0.15, body, ha="center", va="center", fontsize=11.5, linespacing=2.0)
    centres.append((y0, y))
    y = y0 - GAP

for (lo, _), (_, hi) in zip(centres[:-1], centres[1:]):
    ax.annotate("", xy=(W / 2, hi + 0.02), xytext=(W / 2, lo - 0.02),
                arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#444444"))

# loop: steps 2-4 repeated for every candidate
top, bot = centres[1][1], centres[3][0]
ax.annotate("", xy=(W - 0.12, top - 0.15), xytext=(W - 0.12, bot + 0.15),
            arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#888888", connectionstyle="arc3,rad=0"))
ax.text(W - 0.02, (top + bot) / 2, "for every candidate in the grid", rotation=90,
        ha="right", va="center", fontsize=9, color="#666666", style="italic")

fig.tight_layout()
fig.savefig(OUT / "tuning_workflow.pdf"); fig.savefig(OUT / "tuning_workflow.png", dpi=200)
print("wrote", OUT / "tuning_workflow.pdf")
