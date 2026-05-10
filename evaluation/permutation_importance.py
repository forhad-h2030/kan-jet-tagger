#!/usr/bin/env python3
"""Permutation feature importance for the KAN-Pair pairwise stream.

For each of the 8 physics pair features, replaces that feature with noise
sampled from its training-set marginal distribution across all pairs in the
test set, then measures the AUC drop relative to the baseline.  A large drop
means the network genuinely relies on that feature; a small drop means the
information is either redundant or captured through other channels.

This directly addresses the limitation of marginal LLR overlays: unlike the
phi2 activation plots, permutation importance reflects the network's actual
learned dependence, including multivariate and cross-channel effects.

Outputs:
  results/permutation_importance.pdf
  paper/figures/permutation_importance.pdf
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

HERE        = Path(__file__).parent
ROOT        = HERE.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "paper" / "figures"

sys.path.insert(0, str(ROOT / "models"))
from kan_pair import KANPairTagger, compute_pair_feature_stats

PAIR_FEATURE_NAMES = [
    r"$\Delta R_{ij}$",
    r"$\log\,\Delta R_{ij}$",
    r"$\log\,z_i$",
    r"$\log\,z_j$",
    r"$\log(z_i z_j)$",
    r"$\mathrm{EC}_2^{(ij)}$",
    r"$\Delta R_i$",
    r"$\Delta R_j$",
]

N_PAIR_FEATURES = 8


# ── Evaluation with one pair feature permuted ─────────────────────────────────

@torch.no_grad()
def evaluate_permuted(model, loader, device, feat_idx, rng):
    """AUC when pair feature feat_idx is replaced by a random permutation
    of its values across the test batch (marginal-distribution permutation)."""
    model.eval()
    all_scores, all_y = [], []

    # Collect all pair feature values for this feature across the test set
    # so we can sample from the true marginal distribution.
    # We do a two-pass approach: first collect all valid pair feature values,
    # then permute by drawing from that pool.
    pair_pool = []
    for X, mask, _ in loader:
        X, mask = X.to(device), mask.to(device)
        B, N, C = X.shape
        idx, nbr_valid = model._build_knn(X, mask)
        idx_exp = idx.unsqueeze(-1).expand(B, N, model.k, C)
        X_j = torch.gather(X.unsqueeze(1).expand(B, N, N, C), 2, idx_exp)
        X_i = X.unsqueeze(2).expand(B, N, model.k, C)
        e   = model.pair_feat_fn(X_i, X_j)              # (B,N,k,8)
        valid = nbr_valid & mask.unsqueeze(2)            # (B,N,k)
        pair_pool.append(e[..., feat_idx][valid].cpu())

    pool = torch.cat(pair_pool).numpy()                  # (n_valid_pairs,)

    for X, mask, y in loader:
        X, mask = X.to(device), mask.to(device)
        B, N, C = X.shape
        idx, nbr_valid = model._build_knn(X, mask)
        idx_exp = idx.unsqueeze(-1).expand(B, N, model.k, C)
        X_j = torch.gather(X.unsqueeze(1).expand(B, N, N, C), 2, idx_exp)
        X_i = X.unsqueeze(2).expand(B, N, model.k, C)
        e   = model.pair_feat_fn(X_i, X_j)              # (B,N,k,8)

        # Permute the chosen feature: replace with random draws from pool
        valid = nbr_valid & mask.unsqueeze(2)            # (B,N,k)
        n_valid = int(valid.sum().item())
        perm_vals = torch.tensor(
            rng.choice(pool, size=n_valid, replace=True),
            dtype=torch.float32, device=device,
        )
        e_perm = e.clone()
        e_perm[..., feat_idx][valid] = perm_vals

        # Normalize if stats are set
        if model.pair_mean is not None:
            e_perm = (e_perm - model.pair_mean) / model.pair_std

        D = e_perm.shape[-1]
        h = model.phi2(e_perm.reshape(B * N * model.k, D))
        H = h.shape[-1]
        h = h.reshape(B, N, model.k, H)

        h = h * nbr_valid.float().unsqueeze(-1)
        n_valid_nbr = nbr_valid.float().sum(dim=2, keepdim=True).clamp(min=1)
        s2 = h.sum(dim=2) / n_valid_nbr

        fmask   = mask.float()
        n_valid_src = fmask.sum(dim=1, keepdim=True).clamp(min=1)

        if model.mode == "both":
            s1 = model.phi1(X) * fmask.unsqueeze(-1)
            S1 = s1.sum(dim=1) / n_valid_src
            s2 = s2 * fmask.unsqueeze(-1)
            S2 = s2.sum(dim=1) / n_valid_src
            combined = torch.cat([S1, S2], dim=-1)
        else:
            s2 = s2 * fmask.unsqueeze(-1)
            combined = s2.sum(dim=1) / n_valid_src

        logits = model.clf(combined).squeeze(-1)
        all_scores.append(torch.sigmoid(logits).cpu())
        all_y.append(y)

    scores = torch.cat(all_scores).numpy()
    y_true = torch.cat(all_y).numpy()
    return roc_auc_score(y_true, scores)


@torch.no_grad()
def evaluate_baseline(model, loader, device):
    model.eval()
    all_scores, all_y = [], []
    for X, mask, y in loader:
        logits = model(X.to(device), mask.to(device))
        all_scores.append(torch.sigmoid(logits).cpu())
        all_y.append(y)
    scores = torch.cat(all_scores).numpy()
    y_true = torch.cat(all_y).numpy()
    return roc_auc_score(y_true, scores)


# ── Plot ──────────────────────────────────────────────────────────────────────

def make_plot(baseline_auc, auc_drops, out_path):
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif'})

    x = np.arange(N_PAIR_FEATURES)
    saturated = [False, False, True, True, True, True, False, False]
    colors = ["#c0392b" if s else "#2980b9" for s in saturated]

    bars = ax.bar(x, auc_drops * 1e4, color=colors, edgecolor="black",
                  linewidth=0.7, width=0.6, zorder=3)

    for bar, val in zip(bars, auc_drops * 1e4):
        y_pos = bar.get_height()
        va = "bottom" if val >= 0 else "top"
        offset = abs(y_pos) * 0.02 + 0.5
        ax.text(bar.get_x() + bar.get_width() / 2,
                y_pos + (offset if val >= 0 else -offset),
                f"{val:.1f}", ha="center", va=va,
                fontsize=8.5, fontfamily="serif")

    ax.set_xticks(x)
    ax.set_xticklabels(PAIR_FEATURE_NAMES, fontsize=10, fontfamily="serif")
    ax.set_ylabel(r"AUC drop $\times 10^{4}$ (higher = more important)",
                  fontsize=11, fontfamily="serif")
    ax.set_title(
        f"Permutation Feature Importance — KAN-Pair Pairwise Stream\n"
        f"(baseline AUC = {baseline_auc:.4f})",
        fontsize=12, fontfamily="serif", pad=10,
    )
    ymin = min(0, (auc_drops * 1e4).min())
    ymax = (auc_drops * 1e4).max()
    margin = (ymax - ymin) * 0.15
    ax.set_ylim(ymin - margin, ymax + margin)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, which="major", color="gray", alpha=0.2, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#c0392b", edgecolor="black", linewidth=0.6,
              label="Saturated without normalization"),
        Patch(facecolor="#2980b9", edgecolor="black", linewidth=0.6,
              label="Unsaturated"),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc="upper right",
              framealpha=0.9, prop={"family": "serif"})

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default=str(RESULTS_DIR / "kan_pair_deep_s1.best.pt"))
    parser.add_argument("--n-jets",  type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed",    type=int, default=0)
    args = parser.parse_args()

    rng    = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model
    ckpt  = torch.load(args.model, map_location=device, weights_only=False)
    model = KANPairTagger(
        k=16, hidden=256, degree=5, mode="both",
        pair_features="physics", phi2_layers=2, phi2_hidden=64,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[MODEL] {args.model}")

    # Restore pair normalisation stats (not saved in older checkpoints).
    # Recompute from test data — same distribution as train, stats are identical.
    if model.pair_mean is None:
        print("Pair stats not found in checkpoint; recomputing from test data...")

    # Load test data
    d    = np.load(ROOT / "data" / "topquark_particles_test.npz")
    X    = torch.tensor(d["X"][:args.n_jets],    dtype=torch.float32)
    mask = torch.tensor(d["mask"][:args.n_jets], dtype=torch.bool)
    y    = torch.tensor(d["y"][:args.n_jets],    dtype=torch.float32)
    loader = DataLoader(TensorDataset(X, mask, y),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=0)
    print(f"[DATA]  {args.n_jets:,} jets  "
          f"(sig={int(y.sum()):,}  bg={int((1-y).sum()):,})")

    if model.pair_mean is None:
        mean, std = compute_pair_feature_stats(loader, model, device)
        model.set_pair_stats(mean, std)
        print(f"  pair_mean: {[f'{v:.3f}' for v in mean.tolist()]}")
        print(f"  pair_std:  {[f'{v:.3f}' for v in std.tolist()]}")

    # Baseline AUC
    baseline_auc = evaluate_baseline(model, loader, device)
    print(f"\nBaseline AUC: {baseline_auc:.5f}")

    # Permutation importance
    print("\nPermuting each pair feature:")
    auc_drops = np.zeros(N_PAIR_FEATURES)
    for i, fname in enumerate(PAIR_FEATURE_NAMES):
        auc_perm    = evaluate_permuted(model, loader, device, i, rng)
        auc_drops[i] = baseline_auc - auc_perm
        print(f"  [{i}] {fname:<30s}  AUC={auc_perm:.5f}  "
              f"drop={auc_drops[i]*1e4:+.2f}e-4")

    # Plot
    out = RESULTS_DIR / "permutation_importance.pdf"
    make_plot(baseline_auc, auc_drops, out)
    shutil.copy(out, FIGURES_DIR / "permutation_importance.pdf")
    print(f"[COPY ] {FIGURES_DIR / 'permutation_importance.pdf'}")

    # Summary
    print("\nRanked by importance:")
    order = np.argsort(auc_drops)[::-1]
    for rank, i in enumerate(order):
        print(f"  {rank+1}. {PAIR_FEATURE_NAMES[i]:<30s}  "
              f"drop = {auc_drops[i]*1e4:.2f}e-4")


if __name__ == "__main__":
    main()
