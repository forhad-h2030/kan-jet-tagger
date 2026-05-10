#!/usr/bin/env python3
"""Optimized unified permutation feature importance for KAN-Pair.

Speed-ups:
1. Caches stream outputs (S1/S2) to avoid redundant computations.
2. Pre-calculates pair features and k-NN graph once.
3. Performs inference in batches with cached components.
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
import matplotlib.patches as mpatches
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

HERE        = Path(__file__).parent
ROOT        = HERE.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "paper" / "figures"

sys.path.insert(0, str(ROOT / "models"))
from kan_pair import KANPairTagger, compute_pair_feature_stats

# ── Feature name lists ────────────────────────────────────────────────────────

S1_FEATURE_NAMES = [
    r"$\Delta\eta_i$",
    r"$\Delta\phi_i$",
    r"$\log p_{T,i}$",
    r"$\log E_i$",
    r"$\log z_i$",
    r"$\log(E_i/E^{\rm jet})$",
    r"$\Delta R_i$",
]
N_S1 = len(S1_FEATURE_NAMES)

S2_FEATURE_NAMES = [
    r"$\Delta R_{ij}$",
    r"$\log\,\Delta R_{ij}$",
    r"$\log\,z_i$",
    r"$\log\,z_j$",
    r"$\log(z_i z_j)$",
    r"$\mathrm{EC}_2^{(ij)}$",
    r"$\Delta R_i$",
    r"$\Delta R_j$",
]
N_S2 = len(S2_FEATURE_NAMES)

SATURATED_S2 = {2, 3, 4, 5}

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(RESULTS_DIR / "kan_pair_deep_s1.best.pt"))
    parser.add_argument("--n-jets", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────────────
    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    model = KANPairTagger(
        k=16, hidden=256, degree=5, mode="both",
        pair_features="physics", phi2_layers=2, phi2_hidden=64,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[MODEL] {args.model}")

    # ── Load test data ────────────────────────────────────────────────────────
    d = np.load(ROOT / "data" / "topquark_particles_test.npz")
    X_all = torch.tensor(d["X"][:args.n_jets], dtype=torch.float32)
    mask_all = torch.tensor(d["mask"][:args.n_jets], dtype=torch.bool)
    y_all = torch.tensor(d["y"][:args.n_jets], dtype=torch.float32)
    print(f"[DATA]  {args.n_jets:,} jets")

    # Restore pair stats
    if model.pair_mean is None:
        print("Pair stats not in checkpoint — computing...")
        tmp_loader = DataLoader(TensorDataset(X_all, mask_all, y_all), batch_size=args.batch_size)
        mean, std = compute_pair_feature_stats(tmp_loader, model, device)
        model.set_pair_stats(mean, std)

    # ── Pre-calculate everything ──────────────────────────────────────────────
    print("Pre-calculating baseline components...")
    S1_base = []
    S2_base = []
    e_feat_all = []
    nbr_valid_all = []
    
    loader = DataLoader(TensorDataset(X_all, mask_all, y_all), batch_size=args.batch_size, shuffle=False)
    
    for X, mask, _ in loader:
        X, mask = X.to(device), mask.to(device)
        B, N, C = X.shape
        fmask = mask.float()
        n_valid_jet = fmask.sum(dim=1, keepdim=True).clamp(min=1)

        # S1
        s1 = model.phi1(X) * fmask.unsqueeze(-1)
        S1 = s1.sum(dim=1) / n_valid_jet
        S1_base.append(S1)

        # S2
        idx, nbr_valid = model._build_knn(X, mask)
        idx_exp = idx.unsqueeze(-1).expand(B, N, model.k, C)
        X_j = torch.gather(X.unsqueeze(1).expand(B, N, N, C), 2, idx_exp)
        X_i = X.unsqueeze(2).expand(B, N, model.k, C)
        e = model.pair_feat_fn(X_i, X_j) # (B,N,k,8)
        
        e_feat_all.append(e.cpu())
        nbr_valid_all.append(nbr_valid.cpu())

        # Baseline S2 for AUC
        e_norm = e
        if model.pair_mean is not None:
            e_norm = (e - model.pair_mean) / model.pair_std
        
        D = e_norm.shape[-1]
        h = model.phi2(e_norm.reshape(B * N * model.k, D))
        H = h.shape[-1]
        h = h.reshape(B, N, model.k, H)
        h = h * nbr_valid.float().unsqueeze(-1)
        n_valid_nbr = nbr_valid.float().sum(dim=2, keepdim=True).clamp(min=1)
        node_rep = h.sum(dim=2) / n_valid_nbr
        node_rep = node_rep * fmask.unsqueeze(-1)
        S2 = node_rep.sum(dim=1) / n_valid_jet
        S2_base.append(S2)

    S1_base = torch.cat(S1_base)
    S2_base = torch.cat(S2_base)
    
    # Baseline AUC
    combined_base = torch.cat([S1_base, S2_base], dim=-1)
    logits_base = model.clf(combined_base).squeeze(-1)
    scores_base = torch.sigmoid(logits_base).cpu().numpy()
    baseline_auc = roc_auc_score(y_all.numpy(), scores_base)
    print(f"Baseline AUC: {baseline_auc:.5f}")

    # Pools for permutations
    s1_pools = [X_all[mask_all][:, i].numpy() for i in range(N_S1)]
    
    s2_pools = []
    print("Building S2 feature pools...")
    for i in range(N_S2):
        col_vals = []
        for batch_e, batch_nv, batch_m in zip(e_feat_all, nbr_valid_all, mask_all.split(args.batch_size)):
            valid = batch_nv & batch_m.unsqueeze(2)
            col_vals.append(batch_e[..., i][valid])
        s2_pools.append(torch.cat(col_vals).numpy())

    # ── S1 Permutations ───────────────────────────────────────────────────────
    print("\n── S1 Features ──")
    s1_drops = np.zeros(N_S1)
    for i in range(N_S1):
        all_scores = []
        curr_ptr = 0
        for X, mask, _ in loader:
            X, mask = X.to(device), mask.to(device)
            B = X.shape[0]
            n_valid = int(mask.sum().item())

            X_perm = X.clone()
            # X_perm is (B, N, C); mask is (B, N) — must index via a 2-D slice
            feat_col = X_perm[:, :, i]                   # (B, N) view
            feat_col[mask] = torch.tensor(
                rng.choice(s1_pools[i], size=n_valid), dtype=torch.float32, device=device
            )
            X_perm[:, :, i] = feat_col
            
            fmask = mask.float()
            n_valid_jet = fmask.sum(dim=1, keepdim=True).clamp(min=1)
            s1_perm = model.phi1(X_perm) * fmask.unsqueeze(-1)
            S1_p = s1_perm.sum(dim=1) / n_valid_jet
            
            combined = torch.cat([S1_p, S2_base[curr_ptr:curr_ptr+B]], dim=-1)
            logits = model.clf(combined).squeeze(-1)
            all_scores.append(torch.sigmoid(logits).cpu())
            curr_ptr += B
            
        auc_p = roc_auc_score(y_all.numpy(), torch.cat(all_scores).numpy())
        s1_drops[i] = baseline_auc - auc_p
        print(f"  [{i}] {S1_FEATURE_NAMES[i]:<30s}  AUC={auc_p:.5f}  drop={s1_drops[i]*1e4:+.2f}e-4")

    # ── S2 Permutations ───────────────────────────────────────────────────────
    print("\n── S2 Features ──")
    s2_drops = np.zeros(N_S2)
    for i in range(N_S2):
        all_scores = []
        curr_ptr = 0
        for batch_idx, (X, mask, _) in enumerate(loader):
            X, mask = X.to(device), mask.to(device)
            B, N, _ = X.shape
            fmask = mask.float()
            n_valid_jet = fmask.sum(dim=1, keepdim=True).clamp(min=1)
            
            e = e_feat_all[batch_idx].to(device)
            nv = nbr_valid_all[batch_idx].to(device)
            
            valid = nv & mask.unsqueeze(2)
            n_valid_pairs = int(valid.sum().item())
            
            e_perm = e.clone()
            e_perm[..., i][valid] = torch.tensor(rng.choice(s2_pools[i], size=n_valid_pairs), dtype=torch.float32, device=device)
            
            if model.pair_mean is not None:
                e_perm = (e_perm - model.pair_mean) / model.pair_std
            
            D = e_perm.shape[-1]
            h = model.phi2(e_perm.reshape(B * N * model.k, D))
            H = h.shape[-1]
            h = h.reshape(B, N, model.k, H)
            h = h * nv.float().unsqueeze(-1)
            n_valid_nbr = nv.float().sum(dim=2, keepdim=True).clamp(min=1)
            node_rep = h.sum(dim=2) / n_valid_nbr
            node_rep = node_rep * fmask.unsqueeze(-1)
            S2_p = node_rep.sum(dim=1) / n_valid_jet
            
            combined = torch.cat([S1_base[curr_ptr:curr_ptr+B], S2_p], dim=-1)
            logits = model.clf(combined).squeeze(-1)
            all_scores.append(torch.sigmoid(logits).cpu())
            curr_ptr += B
            
        auc_p = roc_auc_score(y_all.numpy(), torch.cat(all_scores).numpy())
        s2_drops[i] = baseline_auc - auc_p
        print(f"  [{i}] {S2_FEATURE_NAMES[i]:<30s}  AUC={auc_p:.5f}  drop={s2_drops[i]*1e4:+.2f}e-4")

    # ── Plot ──────────────────────────────────────────────────────────────────
    out = RESULTS_DIR / "permutation_importance_combined.pdf"
    make_combined_plot(baseline_auc, s1_drops, s2_drops, out)
    shutil.copy(out, FIGURES_DIR / "permutation_importance_combined.pdf")
    print(f"[COPY ] {FIGURES_DIR / 'permutation_importance_combined.pdf'}")

def make_combined_plot(baseline_auc, s1_drops, s2_drops, out_path):
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [N_S1, N_S2], "wspace": 0.08})
    
    s1_vals = s1_drops * 1e4
    s2_vals = s2_drops * 1e4
    y_all = np.concatenate([s1_vals, s2_vals])
    ylim = (min(y_all.min(), 0) - (y_all.max()-y_all.min())*0.1, y_all.max() + (y_all.max()-y_all.min())*0.2)

    def _draw(ax, names, vals, color_fn, title, lbl):
        x = np.arange(len(names))
        colors = [color_fn(i) for i in range(len(names))]
        bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.6, width=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + (0.5 if v>=0 else -0.5), f"{v:.1f}", ha="center", va="bottom" if v>=0 else "top", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_ylim(ylim)
        ax.set_title(title)
        ax.text(0.02, 0.95, lbl, transform=ax.transAxes, fontweight="bold")
        ax.yaxis.grid(True, alpha=0.2)

    _draw(axes[0], S1_FEATURE_NAMES, s1_vals, lambda i: "#2980b9", "Single-particle stream $S_1$", "(a)")
    _draw(axes[1], S2_FEATURE_NAMES, s2_vals, lambda i: "#c0392b" if i in SATURATED_S2 else "#2980b9", "Pairwise stream $S_2$", "(b)")
    axes[1].set_yticklabels([])
    axes[0].set_ylabel(r"AUC drop $\times 10^4$")
    
    legend_elements = [
        mpatches.Patch(facecolor="#2980b9", edgecolor="black", label="Unsaturated"),
        mpatches.Patch(facecolor="#c0392b", edgecolor="black", label="Saturated w/o norm")
    ]
    fig.legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(0.98, 0.98))
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved plot to {out_path}")

if __name__ == "__main__":
    main()
