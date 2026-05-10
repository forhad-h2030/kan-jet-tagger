#!/usr/bin/env python3
"""Compute mean ± std across the 5 KAN-EdgeConv ensemble runs.

Usage:
  python3 evaluation/ensemble_stats.py
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE        = Path(__file__).parent
RESULTS_DIR = HERE.parent / "results"


def rejection_at(y_true, y_score, sig_eff):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx  = np.searchsorted(tpr, sig_eff)
    idx  = min(idx, len(fpr) - 1)
    eps_b = fpr[idx]
    return 1.0 / eps_b if eps_b > 0 else float("inf")


import argparse
_p = argparse.ArgumentParser()
_p.add_argument("prefix", nargs="?", default="kan_edgeconv3")
PREFIX = _p.parse_args().prefix
seeds  = [1, 2, 3, 4, 5]
aucs, accs, rej50s, rej30s = [], [], [], []

print("KAN-EdgeConv ensemble results")
print("─" * 52)
print(f"{'Seed':>6} {'AUC':>8} {'Acc':>7} {'1/eb@50%':>10} {'1/eb@30%':>10}")
print("─" * 52)

missing = []
for seed in seeds:
    npz_path  = RESULTS_DIR / f"{PREFIX}_s{seed}.y_preds.npz"
    json_path = RESULTS_DIR / f"{PREFIX}_s{seed}.summary.json"

    if not npz_path.exists():
        missing.append(seed)
        print(f"  s{seed}    [MISSING] {npz_path.name}")
        continue

    d     = np.load(npz_path)
    auc   = roc_auc_score(d["y_true"], d["y_score"])
    acc   = (d["y_true"] == (d["y_score"] >= 0.5)).mean()
    r50   = rejection_at(d["y_true"], d["y_score"], 0.50)
    r30   = rejection_at(d["y_true"], d["y_score"], 0.30)

    aucs.append(auc); accs.append(acc)
    rej50s.append(r50); rej30s.append(r30)

    print(f"  s{seed}  {auc:.4f}  {acc:.4f}  {r50:10.0f}  {r30:10.0f}")

print("─" * 52)

if len(aucs) > 1:
    print(f"  mean  {np.mean(aucs):.4f}  {np.mean(accs):.4f}"
          f"  {np.mean(rej50s):10.0f}  {np.mean(rej30s):10.0f}")
    print(f"  std   {np.std(aucs):.4f}  {np.std(accs):.4f}"
          f"  {np.std(rej50s):10.0f}  {np.std(rej30s):10.0f}")
    print()
    print(f"  AUC  = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"  1/eb@50% = {np.mean(rej50s):.0f} ± {np.std(rej50s):.0f}")
    print(f"  1/eb@30% = {np.mean(rej30s):.0f} ± {np.std(rej30s):.0f}")
elif missing:
    print(f"\n  [{len(missing)} seeds still missing: {missing}]")
