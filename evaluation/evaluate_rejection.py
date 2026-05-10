#!/usr/bin/env python3
"""Evaluation script: comparison table + background rejection ROC curve.

Reads all results/*.y_preds.npz files and produces:
  1. Console table  — Accuracy, AUC, 1/eps_b @ eps_s=50%, 1/eps_b @ eps_s=30%
  2. results/rejection_table.txt  — plain-text version of the table
  3. results/roc_rejection.pdf    — eps_s vs 1/eps_b plot (paper style)

Paper reference values (Table II, arXiv:1902.08570v3):
  ParticleNet : AUC=0.9858, 1/eps_b@50%=397±7,  1/eps_b@30%=1615±93
  P-CNN       : AUC=0.9803, 1/eps_b@50%=201±4,  1/eps_b@30%=759±24
  ResNeXt-50  : AUC=0.9837, 1/eps_b@50%=302±5,  1/eps_b@30%=1147±58
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score

HERE        = Path(__file__).parent
RESULTS_DIR = HERE.parent / "results"

# ─── Paper reference values ───────────────────────────────────────────────────
PAPER_REFS = {
    "ParticleNet (paper)": dict(acc=0.940, auc=0.9858, rej50=397,  rej30=1615),
    "ParticleNet-Lite":    dict(acc=0.937, auc=0.9844, rej50=325,  rej30=1262),
    "PFN":                 dict(acc=None,  auc=0.9819, rej50=247,  rej30=888),
    "P-CNN":               dict(acc=0.930, auc=0.9803, rej50=201,  rej30=759),
    "ResNeXt-50":          dict(acc=0.936, auc=0.9837, rej50=302,  rej30=1147),
}

# Friendly display names for our model files
MODEL_LABELS = {
    "particlenet_official":      "ParticleNet (ours)",
    "particlenet_baseline_256":  "P-CNN config (ours)",
    "particlenet_baseline_1024": "ResNeXt config (ours)",
    "particlenet_qec":           "PN + QEC",
    "particlenet_tda":           "PN + TDA",
    "particlenet_attention":     "PN + Attention",
    "particlenet_mamba":         "PN + Mamba",
    "particlenet_tda_attn":      "PN + TDA + Attn",
    "particlenet_flow":          "PN + Flow",
    "nflow_tda":                 "NFlow-TDA",
    "kan_jet":                   "KAN (degree=5, hidden=128)",
    "kan_jet_opt":               "KAN (degree=7, hidden=256)",
    "kan_edgeconv":              "KAN-EdgeConv 1-layer",
    "kan_edgeconv_a100":         "KAN-EdgeConv 1-layer",
    "kan_edgeconv3":             "KAN-EdgeConv 3-layer",
    "kan_edgeconv_50ep":         "KAN-EdgeConv 1-layer (50ep)",
}


# ─── Metric helpers ───────────────────────────────────────────────────────────

TPR_GRID = np.linspace(0.01, 1.0, 500)   # shared x-axis for all curves

def rejection_at(y_true, y_score, sig_eff):
    """1/eps_b at a given signal efficiency (eps_s)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(tpr, sig_eff)
    idx = min(idx, len(fpr) - 1)
    eps_b = fpr[idx]
    return 1.0 / eps_b if eps_b > 0 else float("inf")


def roc_curve_dense(y_true, y_score):
    """Returns (tpr_grid, 1/fpr) interpolated onto TPR_GRID."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fpr_interp = np.interp(TPR_GRID, tpr, fpr)
    with np.errstate(divide="ignore"):
        rejection = np.where(fpr_interp > 0, 1.0 / fpr_interp, np.nan)
    return TPR_GRID, rejection


def compute_metrics(y_true, y_score):
    auc   = roc_auc_score(y_true, y_score)
    acc   = accuracy_score(y_true, (y_score >= 0.5).astype(int))
    rej50 = rejection_at(y_true, y_score, 0.50)
    rej30 = rejection_at(y_true, y_score, 0.30)
    return dict(acc=acc, auc=auc, rej50=rej50, rej30=rej30,
                tpr=roc_curve_dense(y_true, y_score))


def compute_ensemble_metrics(npz_paths):
    """Load multiple seed runs and return mean ± std ROC band + mean scalars."""
    all_rej = []
    aucs, accs, rej50s, rej30s = [], [], [], []
    for path in npz_paths:
        d = np.load(path)
        y_true, y_score = d["y_true"], d["y_score"]
        _, rej = roc_curve_dense(y_true, y_score)
        all_rej.append(rej)
        aucs.append(roc_auc_score(y_true, y_score))
        accs.append(accuracy_score(y_true, (y_score >= 0.5).astype(int)))
        rej50s.append(rejection_at(y_true, y_score, 0.50))
        rej30s.append(rejection_at(y_true, y_score, 0.30))
    all_rej = np.array(all_rej)          # (n_seeds, n_points)
    mean_rej = np.nanmean(all_rej, axis=0)
    std_rej  = np.nanstd(all_rej,  axis=0)
    return dict(
        auc=np.mean(aucs), auc_std=np.std(aucs),
        acc=np.mean(accs),
        rej50=np.mean(rej50s), rej50_std=np.std(rej50s),
        rej30=np.mean(rej30s), rej30_std=np.std(rej30s),
        tpr=(TPR_GRID, mean_rej, std_rej),
        n_seeds=len(npz_paths),
    )


# ─── Table formatting ─────────────────────────────────────────────────────────

def fmt_acc(v):   return f"{v:.3f}" if v is not None else "—"
def fmt_auc(v):   return f"{v:.4f}" if v is not None else "—"
def fmt_rej(v):   return f"{v:.0f}" if v < 1e6 else "—"

def print_table(rows):
    header = f"{'Model':<28} {'Acc':>7} {'AUC':>8} {'1/eb@50%':>10} {'1/eb@30%':>10}"
    sep    = "─" * len(header)
    lines  = [sep, header, sep]
    for name, m in rows:
        lines.append(
            f"{name:<28} {fmt_acc(m.get('acc')):>7} {fmt_auc(m.get('auc')):>8}"
            f" {fmt_rej(m.get('rej50', 0)):>10} {fmt_rej(m.get('rej30', 0)):>10}"
        )
    lines.append(sep)
    text = "\n".join(lines)
    print(text)
    return text


# ─── Plot ─────────────────────────────────────────────────────────────────────

COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]

def make_plot(our_rows, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))

    for i, (name, m) in enumerate(our_rows):
        color = COLORS[i % len(COLORS)]
        if "tpr" not in m:
            continue

        tpr_data = m["tpr"]
        if len(tpr_data) == 3:
            # Ensemble: (tpr_grid, mean_rej, std_rej)
            tpr, mean_rej, std_rej = tpr_data
            n = m.get("n_seeds", "?")
            auc_std = m.get("auc_std", 0)
            label = (f"{name}  AUC={m['auc']:.4f}±{auc_std:.4f}"
                     f"  (n={n})")
            ax.plot(tpr, mean_rej, color=color, lw=1.8, label=label)
            ax.fill_between(tpr,
                            mean_rej - std_rej,
                            mean_rej + std_rej,
                            color=color, alpha=0.20)
        else:
            # Single run: (tpr_grid, rej)
            tpr, rej = tpr_data
            ax.plot(tpr, rej, color=color, lw=1.8,
                    label=f"{name}  AUC={m['auc']:.4f}")

    # Paper reference markers at two published operating points (50% and 30%)
    ref_styles = {
        "ParticleNet (paper)": dict(color="black",   marker="*", ms=10),
        "P-CNN":               dict(color="dimgray",  marker="s", ms=7),
        "ResNeXt-50":          dict(color="dimgray",  marker="^", ms=7),
    }
    for name, ref in PAPER_REFS.items():
        if name not in ref_styles:
            continue
        style = ref_styles[name]
        pts_x = [0.30, 0.50]
        pts_y = [ref["rej30"], ref["rej50"]]
        ax.plot(pts_x, pts_y, ls="--", lw=1.2, alpha=0.5, color=style["color"])
        ax.scatter(pts_x, pts_y, zorder=5, alpha=0.85,
                   color=style["color"], marker=style["marker"], s=style["ms"]**2,
                   label=f"{name}  AUC={ref['auc']:.4f}")

    ax.set_yscale("log")
    ax.set_xlabel(r"Signal efficiency $\varepsilon_s$", fontsize=12)
    ax.set_ylabel(r"Background rejection $1/\varepsilon_b$", fontsize=12)
    ax.set_title("Top Tagging: Background Rejection vs Signal Efficiency", fontsize=11)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1, None)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Saved → {out_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    pred_files = sorted(RESULTS_DIR.glob("*.y_preds.npz"))
    if not pred_files:
        print(f"[ERROR] No *.y_preds.npz files found in {RESULTS_DIR}")
        print("        Run training first, then re-run this script.")
        sys.exit(1)

    # Separate ensemble seed files (e.g. kan_edgeconv_s1..s5) from single runs
    import re
    ensemble_pattern = re.compile(r"^(.+)_s(\d+)$")
    ensemble_groups  = {}   # stem → [path, ...]
    single_files     = []

    for path in pred_files:
        stem = path.stem.replace(".y_preds", "")
        m = ensemble_pattern.match(stem)
        if m:
            base = m.group(1)
            ensemble_groups.setdefault(base, []).append(path)
        else:
            single_files.append(path)

    our_rows = []

    # Single-run models
    for path in single_files:
        stem  = path.stem.replace(".y_preds", "")
        label = MODEL_LABELS.get(stem, stem)
        data  = np.load(path)
        try:
            m = compute_metrics(data["y_true"], data["y_score"])
            our_rows.append((label, m))
            print(f"  [OK] {label}")
        except Exception as e:
            print(f"  [SKIP] {label}: {e}")

    # Ensemble models — grouped into mean ± std curves
    for base, paths in sorted(ensemble_groups.items()):
        label = MODEL_LABELS.get(base, base) + f" (ensemble)"
        try:
            m = compute_ensemble_metrics(sorted(paths))
            our_rows.append((label, m))
            print(f"  [OK] {label}  n={m['n_seeds']}"
                  f"  AUC={m['auc']:.4f}±{m['auc_std']:.4f}")
        except Exception as e:
            print(f"  [SKIP] {label}: {e}")

    if not our_rows:
        print("[ERROR] No valid prediction files could be processed.")
        sys.exit(1)

    print()
    print("=" * 62)
    print("  OUR RESULTS")
    print("=" * 62)
    table_text = print_table(our_rows)

    print()
    print("=" * 62)
    print("  PAPER REFERENCE (Table II, arXiv:1902.08570v3)")
    print("=" * 62)
    ref_rows = [(name, {**m, "tpr": None}) for name, m in PAPER_REFS.items()]
    print_table(ref_rows)

    # Save table
    table_path = RESULTS_DIR / "rejection_table.txt"
    table_path.write_text(table_text)
    print(f"\n[SAVED] {table_path}")

    # Save plot
    make_plot(our_rows, RESULTS_DIR / "roc_rejection.pdf")


if __name__ == "__main__":
    main()
