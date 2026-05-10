#!/usr/bin/env python3
"""Figure 3: ROC curve comparison — KAN-Pair vs references.

Axes: x = signal efficiency ε_s (linear), y = background efficiency ε_b (log scale).

Models shown:
  - KAN-Pair deep  (5 seeds, solid blue + band)
  - KAN-Pair pair-only (5 seeds, dashed blue, no band)
  - ParticleNet    (single run, solid black)
  - KAN-PFN        (single run, dashed brown)

Outputs:
  results/roc_comparison.pdf
  paper/figures/roc_comparison.pdf
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.metrics import roc_curve, roc_auc_score

HERE        = Path(__file__).parent
ROOT        = HERE.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "paper" / "figures"

# Common signal-efficiency grid (FPR axis is interpolated onto this)
TPR_GRID = np.linspace(1e-4, 1.0, 1000)


# ── Data helpers ───────────────────────────────────────────────────────────────

def load_single(path):
    d = np.load(path)
    return d["y_true"], d["y_score"]


def fpr_on_tpr_grid(y_true, y_score):
    """Return FPR interpolated onto TPR_GRID (log-safe, monotone)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return np.interp(TPR_GRID, tpr, fpr)


def ensemble_roc(paths):
    """Mean ± std FPR across seeds, all interpolated on TPR_GRID."""
    fprs = []
    aucs = []
    for p in paths:
        y_true, y_score = load_single(p)
        fprs.append(fpr_on_tpr_grid(y_true, y_score))
        aucs.append(roc_auc_score(y_true, y_score))
    fprs = np.array(fprs)
    return fprs.mean(0), fprs.std(0, ddof=1), np.mean(aucs), np.std(aucs, ddof=1)


# ── Main plot ─────────────────────────────────────────────────────────────────

def make_plot(out_path):
    fig, ax = plt.subplots(figsize=(6.5, 5.0))

    # 1. KAN-Pair deep (solid blue + shaded band)
    deep_paths = sorted(RESULTS_DIR.glob("kan_pair_deep_s*.y_preds.npz"))
    if deep_paths:
        mean_fpr, std_fpr, auc, auc_std = ensemble_roc(deep_paths)
        n = len(deep_paths)
        ax.plot(TPR_GRID, mean_fpr,
                color="#1f77b4", lw=2.0, ls="-", zorder=5,
                label=fr"KAN-Pair deep (AUC = {auc:.4f}$\pm${auc_std:.4f}, n={n})")
        ax.fill_between(TPR_GRID,
                        np.clip(mean_fpr - std_fpr, 1e-5, None),
                        mean_fpr + std_fpr,
                        color="#1f77b4", alpha=0.18, zorder=4)
    else:
        print("[WARN] No kan_pair_deep_s*.y_preds.npz found")

    # 2. KAN-Pair pair-only (dashed blue, no band)
    pair_paths = sorted(RESULTS_DIR.glob("kan_pair_pair_s*.y_preds.npz"))
    if pair_paths:
        mean_fpr, std_fpr, auc, auc_std = ensemble_roc(pair_paths)
        n = len(pair_paths)
        ax.plot(TPR_GRID, mean_fpr,
                color="#1f77b4", lw=1.6, ls="--", zorder=5,
                label=fr"KAN-Pair $S_2$ only (AUC = {auc:.4f}$\pm${auc_std:.4f}, n={n})")
    else:
        print("[WARN] No kan_pair_pair_s*.y_preds.npz found")

    # 3. ParticleNet — prefer particlenet_official, fall back to particlenet_baseline_256
    pn_candidates = [
        RESULTS_DIR / "particlenet_official.y_preds.npz",
        RESULTS_DIR / "particlenet_baseline_256.y_preds.npz",
        RESULTS_DIR / "particlenet_baseline_1024.y_preds.npz",
    ]
    pn_path = next((p for p in pn_candidates if p.exists()), None)
    if pn_path is None:
        # Try any particlenet file
        pn_found = sorted(RESULTS_DIR.glob("particlenet*.y_preds.npz"))
        pn_path = pn_found[0] if pn_found else None
    if pn_path:
        y_true, y_score = load_single(pn_path)
        fpr_pn = fpr_on_tpr_grid(y_true, y_score)
        auc_pn = roc_auc_score(y_true, y_score)
        label  = f"ParticleNet (AUC = {auc_pn:.4f})"
        ax.plot(TPR_GRID, fpr_pn,
                color="black", lw=2.0, ls="-", zorder=6,
                label=label)
        print(f"[INFO] ParticleNet from {pn_path.name}")
    else:
        print("[WARN] No ParticleNet prediction file found")

    # 4. KAN-PFN — prefer kan_jet_opt, fall back to kan_jet
    kan_pfn_path = RESULTS_DIR / "kan_jet_opt.y_preds.npz"
    if not kan_pfn_path.exists():
        kan_pfn_path = RESULTS_DIR / "kan_jet.y_preds.npz"
    if kan_pfn_path.exists():
        y_true, y_score = load_single(kan_pfn_path)
        fpr_kpfn = fpr_on_tpr_grid(y_true, y_score)
        auc_kpfn = roc_auc_score(y_true, y_score)
        ax.plot(TPR_GRID, fpr_kpfn,
                color="#8c564b", lw=1.6, ls="--", zorder=3,
                label=f"KAN-PFN (AUC = {auc_kpfn:.4f})")
    else:
        print("[WARN] No KAN-PFN prediction file found")

    # ── Axes styling ──────────────────────────────────────────────────────────
    ax.set_yscale("log")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1e-3, 1.0)

    plt.rcParams.update({'font.size': 11})
    ax.set_xlabel(r"Signal efficiency $\varepsilon_s$",
                  fontsize=13, fontfamily="serif")
    ax.set_ylabel(r"Background efficiency $\varepsilon_b$",
                  fontsize=13, fontfamily="serif")
    ax.set_title("Top Tagging ROC Curve Comparison",
                 fontsize=14, fontfamily="serif", pad=12)

    # Subtle minor grid on y only
    ax.yaxis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))
    ax.grid(True, which="major", axis="y", color="gray", alpha=0.18, lw=0.6)
    ax.grid(False, which="minor")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=10, which="both")

    ax.legend(fontsize=9, loc="upper left", framealpha=0.92,
              prop={"family": "serif"})

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    out = RESULTS_DIR / "roc_comparison.pdf"
    make_plot(out)
    import shutil
    shutil.copy(out, FIGURES_DIR / "roc_comparison.pdf")
    print(f"[COPY ] {FIGURES_DIR / 'roc_comparison.pdf'}")
