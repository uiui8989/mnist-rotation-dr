"""Full (formal) version of the joint tuning workflow on C(q, h), following Eileen's sketch.

Run: conda run -n nldr python results/rq4_presentation/make_tuning_workflow_full.py
Writes tuning_workflow_full.pdf / .png next to this file.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "cm"})

W, FH = 10.0, 13.95
fig, ax = plt.subplots(figsize=(W, FH))
ax.set_xlim(0, W); ax.set_ylim(0, FH); ax.axis("off")


def box(y_top, h, title, body, col, x0=1.1, x1=W - 1.1, fs=11.5):
    ax.add_patch(FancyBboxPatch((x0, y_top - h), x1 - x0, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc=col, ec="#444444", lw=1.2, zorder=3))
    ax.text(x0 + 0.18, y_top - 0.24, title, ha="left", va="center", fontsize=11, weight="bold", zorder=4)
    ax.text((x0 + x1) / 2, y_top - h / 2 - 0.13, body, ha="center", va="center", fontsize=fs,
            linespacing=1.9, zorder=4)
    return y_top - h


def frame(y_top, y_bot, x0, x1, label, col, z=1):
    ax.add_patch(FancyBboxPatch((x0, y_bot), x1 - x0, y_top - y_bot, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=col, ec="#777777", lw=1.1, ls="--", zorder=z))
    ax.text(x0 + 0.15, y_top - 0.2, label, ha="left", va="center", fontsize=10.5, style="italic",
            color="#444444", zorder=2)


def arrow(y_from, y_to, x=W / 2):
    ax.annotate("", xy=(x, y_to), xytext=(x, y_from), zorder=5,
                arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#444444"))


G = 0.32
y = FH - 0.2
y = box(y, 1.15, "0  Search grid (one per method)",
        r"$\mathcal{G}=\{(q,h)\}$:  $q$ = embedding dimension,  $h$ = method hyperparameters"
        "\n" r"e.g. LE: $q\in\{2,3,5,10,20\}$,  $h=(k_{\mathrm{LE}},\ \mathrm{weighting})$", "#e3ecf7")
arrow(y, y - G - 0.1)

outer_top = y - G - 0.1
inner_top = outer_top - 0.5
y = inner_top - 0.5
y = box(y, 1.2, "1  Fit on the training block",
        r"$T_s$: 2,000 clean, upright digits   $\longrightarrow$   $f^{(s)}_{q,h}:\mathbb{R}^{784}\to\mathbb{R}^{q}$,"
        "\n" r"reference cloud $Y_s=f^{(s)}_{q,h}(T_s)$", "#fdf1d6", x0=1.5, x1=W - 1.5)
arrow(y, y - G)
y = box(y - G, 1.85, "2  Build the validation forms (same for every candidate)",
        r"$V_s$ (2,000 digits) $\to$ 100 forms $b$ of 20 digits"
        "\n" r"all digits of form $b$ rotated by one angle $\varphi^{(s)}_b\sim\mathcal{U}[-30^\circ,30^\circ]$"
        "\n" r"noisy scans $\tilde x_i=\mathrm{clip}\!\left(R_{\varphi_b}x_i+\sigma Z_i\right)$,  $\sigma\in\{0,0.2,0.4,0.6\}$",
        "#e2f0e3", x0=1.5, x1=W - 1.5, fs=11)
arrow(y, y - G)
y = box(y - G, 1.5, r"3  Estimate each angle and score the pair $(s,\sigma)$",
        r"$\hat\varphi^{(s,\sigma)}_b(q,h)=\arg\max_{\psi\in\Psi}\ \sum_{i\in b}-\log r_5\!\left(f^{(s)}_{q,h}(R_{-\psi}\tilde x_i);\,Y_s\right)$,"
        r"  $\Psi=\{-40^\circ,-38^\circ,\dots,40^\circ\}$"
        "\n" r"$e_{s,\sigma}(q,h)=\mathrm{median}_{\,b}\ \left|\hat\varphi^{(s,\sigma)}_b(q,h)-\varphi^{(s)}_b\right|$",
        "#e2f0e3", x0=1.5, x1=W - 1.5, fs=10.5)
inner_bot = y - 0.25
frame(inner_top, inner_bot, 1.3, W - 1.3, r"for each split $s=0,\dots,4$  (disjoint $T_s$, $V_s$, $E_s$)", "#eef1f4")
arrow(inner_bot, inner_bot - G)
y = box(inner_bot - G, 1.1, "4  Validation criterion",
        r"$C(q,h)=\dfrac{1}{5\cdot 4}\ \sum_{s=0}^{4}\ \sum_{\sigma}\ e_{s,\sigma}(q,h)$   (degrees, lower is better)",
        "#e2f0e3", x0=1.5, x1=W - 1.5)
outer_bot = y - 0.25
frame(outer_top, outer_bot, 0.8, W - 0.8, r"for each $(q,h)\in\mathcal{G}$", "#fbfbfb", z=0)
# loop-back arrow on the right of the outer frame
ax.annotate("", xy=(W - 0.45, outer_top - 0.3), xytext=(W - 0.45, outer_bot + 0.3), zorder=5,
            arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#888888"))
ax.text(W - 0.25, (outer_top + outer_bot) / 2, "next pair $(q,h)$", rotation=90, ha="center", va="center",
        fontsize=10, color="#666666", style="italic")

arrow(outer_bot, outer_bot - G - 0.05)
y = box(outer_bot - G - 0.05, 1.75, "5  Selection (validation only)",
        r"$\mathcal{A}=\{(q,h)\in\mathcal{G}:\ C(q,h)\leq\min_{(q',h')\in\mathcal{G}}C(q',h')+0.5^\circ\}$"
        "\n" r"$(q^\ast,h^\ast)$ = smallest $q$ in $\mathcal{A}$ (ties: smallest $C$)"
        "\n" r"if $(q^\ast,h^\ast)$ or the best pair lies on the edge of $\mathcal{G}$: extend $\mathcal{G}$ and repeat",
        "#fbf6c8", fs=10.5)
arrow(y, y - G)
box(y - G, 1.15, "6  Test once",
    r"refit $(q^\ast,h^\ast)$ on each $T_s$; run step 3 on new forms from the test block $E_s$"
    "\n" r"report: median angle error, pixel 5-NN accuracy after correction", "#ececec")

fig.savefig(OUT / "tuning_workflow_full.pdf", bbox_inches="tight")
fig.savefig(OUT / "tuning_workflow_full.png", dpi=200, bbox_inches="tight")
print("wrote", OUT / "tuning_workflow_full.pdf")
