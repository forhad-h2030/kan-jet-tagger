#!/usr/bin/env python3
"""Figure 1: Pair Feature Saturation Before Normalization.

Shows tanh(mean) for each physics pair feature, highlighting which features
saturate the Chebyshev basis used in KAN-Pair.

Outputs:
  results/pair_feature_normalization.pdf
  paper/figures/pair_feature_normalization.pdf
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE        = Path(__file__).parent
ROOT        = HERE.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "paper" / "figures"

# ── Feature data ───────────────────────────────────────────────────────────────
FEATURES = [
    r"$\Delta R_{ij}$",
    r"$\log \Delta R_{ij}$",
    r"$\log z_i$",
    r"$\log z_j$",
    r"$\log(z_i z_j)$",
    r"$\mathrm{EC2}_{ij}$",
    r"$\Delta R_i$",
    r"$\Delta R_j$",
]

MEANS = np.array([0.207, -1.912, -5.055, -4.732, -9.787, -13.610, 0.326, 0.258])
TANH_MEANS = np.tanh(MEANS)

SAT_THRESH = 0.99

# ── Plotting ───────────────────────────────────────────────────────────────────
def make_plot(out_path):
    saturated = np.abs(TANH_MEANS) > SAT_THRESH
    colors = ["#c0392b" if s else "#2980b9" for s in saturated]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))

    y_pos = np.arange(len(FEATURES))
    bars = ax.barh(y_pos, TANH_MEANS, color=colors, height=0.62,
                   edgecolor="black", linewidth=0.6, zorder=3)

    # Saturation threshold lines
    for xv in [SAT_THRESH, -SAT_THRESH]:
        ax.axvline(xv, color="#555555", lw=1.2, ls="--", zorder=4)

    # Label threshold on the positive side only (right side of plot)
    ax.text(SAT_THRESH + 0.002, len(FEATURES) - 0.65,
            "saturation\nthreshold",
            fontsize=7.5, color="#555555", va="top", ha="left",
            fontfamily="serif")

    # Annotate bar values
    for i, (val, sat) in enumerate(zip(TANH_MEANS, saturated)):
        xoff = 0.012 if val >= 0 else -0.012
        ha   = "left" if val >= 0 else "right"
        label = f"{val:+.3f}"
        ax.text(val + xoff, i, label, va="center", ha=ha,
                fontsize=7.5, color="black", fontfamily="serif")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(FEATURES, fontsize=10, fontfamily="serif")
    ax.set_xlabel(r"$\tanh(\mu_f)$ — value seen by Chebyshev basis",
                  fontsize=10, fontfamily="serif")
    ax.set_xlim(-1.12, 1.12)
    ax.set_title("Pair Feature Saturation Before Normalization",
                 fontsize=11, fontfamily="serif", pad=8)

    # Remove top/right spines; keep subtle x-grid
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axvline(0, color="black", lw=0.5, zorder=2)
    ax.tick_params(axis="both", labelsize=9)

    # Legend proxy patches
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#c0392b", edgecolor="black", linewidth=0.6,
              label=r"Saturated ($|\tanh(\mu)| > 0.99$)"),
        Patch(facecolor="#2980b9", edgecolor="black", linewidth=0.6,
              label=r"Unsaturated"),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc="lower right",
              framealpha=0.9, prop={"family": "serif"})

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    out = RESULTS_DIR / "pair_feature_normalization.pdf"
    make_plot(out)
    import shutil
    shutil.copy(out, FIGURES_DIR / "pair_feature_normalization.pdf")
    print(f"[COPY ] {FIGURES_DIR / 'pair_feature_normalization.pdf'}")
