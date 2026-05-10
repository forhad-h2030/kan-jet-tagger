#!/usr/bin/env python3
"""Figure 2: KAN-Pair Ablation Study — AUC bar chart.

Compares single-particle only (S1), pairwise only (S2), and combined (S1+S2)
modes, with reference lines for KAN-PFN and ParticleNet.

Outputs:
  results/kan_pair_ablation.pdf
  paper/figures/kan_pair_ablation.pdf
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

HERE        = Path(__file__).parent
ROOT        = HERE.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "paper" / "figures"


def _load_aucs(prefix):
    """Return array of per-seed AUC values for result files matching prefix_sN."""
    paths = sorted(RESULTS_DIR.glob(f"{prefix}_s*.y_preds.npz"))
    aucs = []
    for p in paths:
        d = np.load(p)
        aucs.append(roc_auc_score(d["y_true"], d["y_score"]))
    return np.array(aucs)


# ── Ablation data (5 seeds each, computed from results files) ──────────────────
LABELS = [
    "Single-particle\n($S_1$ only)",
    "Pairwise\n($S_2$ only)",
    "Combined\n($S_1 + S_2$)",
]
_single  = _load_aucs("kan_pair_single")
_pair    = _load_aucs("kan_pair_pair")
_combined = _load_aucs("kan_pair_deep")
AUCS = np.array([_single.mean(), _pair.mean(), _combined.mean()])
STDS = np.array([_single.std(),  _pair.std(),  _combined.std()])

# Reference horizontal lines
REF_LINES = {
    "KAN-PFN":     (0.9810, "#8c564b", "--"),
    "ParticleNet": (0.9858, "#2c2c2c", "--"),
}

# ── Plotting ───────────────────────────────────────────────────────────────────
def make_plot(out_path):
    fig, ax = plt.subplots(figsize=(5.8, 4.4))

    x = np.arange(len(LABELS))
    bar_color   = "#aec6e8"   # light blue
    edge_color  = "#1f4e79"

    ax.bar(x, AUCS, yerr=STDS, width=0.52,
           color=bar_color, edgecolor=edge_color, linewidth=0.8,
           error_kw=dict(ecolor="black", elinewidth=1.2, capsize=4, capthick=1.2),
           zorder=3)

    # Reference lines with right-side labels
    y_min, y_max = 0.940, 0.990
    for name, (val, color, ls) in REF_LINES.items():
        ax.axhline(val, color=color, lw=1.5, ls=ls, zorder=4)
        ax.text(len(LABELS) - 0.5 + 0.08, val + 0.0004, name,
                fontsize=8.5, color=color, va="bottom", ha="left",
                fontfamily="serif")

    # Bar value labels
    for xi, (auc, std) in enumerate(zip(AUCS, STDS)):
        ax.text(xi, auc + std + 0.0008, f"{auc:.4f}",
                ha="center", va="bottom", fontsize=8.5,
                fontfamily="serif", color="black")

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=11, fontfamily="serif")
    ax.set_ylabel("Test AUC", fontsize=13, fontfamily="serif")
    ax.set_xlabel("KAN-Pair mode", fontsize=13, fontfamily="serif")
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(-0.55, len(LABELS) - 0.55 + 0.8)   # extra right margin for labels

    # Clean spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=10)
    ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))

    # Subtle horizontal grid on major ticks only
    ax.yaxis.grid(True, which="major", color="gray", alpha=0.18, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    ax.set_title("KAN-Pair Ablation Study", fontsize=14, fontfamily="serif", pad=12)

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    out = RESULTS_DIR / "kan_pair_ablation.pdf"
    make_plot(out)
    import shutil
    shutil.copy(out, FIGURES_DIR / "kan_pair_ablation.pdf")
    print(f"[COPY ] {FIGURES_DIR / 'kan_pair_ablation.pdf'}")
