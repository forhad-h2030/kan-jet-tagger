#!/usr/bin/env python3
"""Overlay learned Phi2 activations with empirical LLR for pairwise features.

Features:
  1. DRij, 2. log(DRij), 3. log_zi, 4. log_zj, 5. log_zizj,
  6. log(zi*zj*DRij^2), 7. DRi, 8. DRj

Outputs:
  results/pairwise_llr_comparison.pdf
  paper/figures/pairwise_llr_comparison.pdf
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.stats import gaussian_kde

HERE        = Path(__file__).parent
ROOT        = HERE.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "paper" / "figures"

sys.path.insert(0, str(ROOT / "models"))
from kan_pair import KANPairTagger, ChebyKANLayer

PAIR_FEATURE_NAMES = [
    r"$\Delta R_{ij}$",
    r"$\log\,\Delta R_{ij}$",
    r"$\log\,z_i$",
    r"$\log\,z_j$",
    r"$\log\,(z_i z_j)$",
    r"$EC_2^{(\delta)}$",
    r"$\Delta R_i$",
    r"$\Delta R_j$",
]

def build_pairwise_features(X_i, X_j):
    """X_i, X_j are (N_pairs, 7). Returns (N_pairs, 8)."""
    EPS = 1e-6
    deta = X_i[:, 0] - X_j[:, 0]
    dphi = X_i[:, 1] - X_j[:, 1]
    DRij = np.sqrt(deta**2 + dphi**2 + EPS)
    logDR = np.log(DRij)
    
    log_zi = X_i[:, 4]
    log_zj = X_j[:, 4]
    log_zizj = log_zi + log_zj
    
    ec2 = log_zizj + 2 * logDR
    
    DRi = X_i[:, 6]
    DRj = X_j[:, 6]
    
    return np.stack([DRij, logDR, log_zi, log_zj, log_zizj, ec2, DRi, DRj], axis=1)

def learned_activation(layer, x_range):
    """Include basis expansion + residual path."""
    x_torch = torch.tensor(x_range, dtype=torch.float32).unsqueeze(0) # (1, n_pts)
    with torch.no_grad():
        x_norm = torch.tanh(x_torch)
        # Basis expansion part
        T = [torch.ones_like(x_norm), x_norm]
        for _ in range(2, layer.degree + 1):
            T.append(2 * x_norm * T[-1] - T[-2])
        basis = torch.stack(T, dim=-1) # (1, n_pts, K+1)
        # Apply coefficients: (out, in, K+1)
        # We want the mean over output neurons for each input feature
        coeffs_mean = layer.coeffs.mean(axis=0) # (in, K+1)
        y_basis = torch.einsum('ik,nk->in', coeffs_mean, basis[0]) # (in, n_pts)
        
        # Residual part: SiLU(x) -> Linear(in, out)
        # We take the mean of the linear weights over the output dimension
        res_weight_mean = layer.residual.weight.mean(axis=0) # (in,)
        y_res = res_weight_mean.unsqueeze(-1) * torch.nn.functional.silu(x_torch[0])
        
    return (y_basis + y_res).numpy()

def standardize(arr):
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0 or finite.std() == 0: return arr
    return (arr - finite.mean()) / finite.std()

def empirical_llr(sig_vals, bg_vals, x_range, bw=0.3):
    kde_sig = gaussian_kde(sig_vals, bw_method=bw)
    kde_bg = gaussian_kde(bg_vals, bw_method=bw)
    p_sig = kde_sig(x_range)
    p_bg = kde_bg(x_range)
    with np.errstate(divide='ignore', invalid='ignore'):
        llr = np.log((p_sig + 1e-9) / (p_bg + 1e-9))
    return llr

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(RESULTS_DIR / "kan_pair_deep_s1.best.pt"))
    parser.add_argument("--n-jets", type=int, default=1000) 
    args = parser.parse_args()

    # Load model
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    model = KANPairTagger(
        k=16, hidden=256, degree=5, mode="both", 
        pair_features="physics", phi2_layers=2, phi2_hidden=64
    )
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    phi2_layer1 = model.phi2[0]

    # Load data
    d = np.load(ROOT / "data" / "topquark_particles_test.npz")
    X = d["X"][:args.n_jets]
    mask = d["mask"][:args.n_jets]
    y = d["y"][:args.n_jets]
    
    # Build k-NN pairs for sig and bg
    print("[INFO] Computing pairwise features...")
    sig_pairs, bg_pairs = [], []
    k = 16
    for i in range(args.n_jets):
        n_particles = mask[i].sum().astype(int)
        if n_particles < 2: continue
        eta_phi = X[i, :n_particles, :2]
        dist = np.sum((eta_phi[:, None, :] - eta_phi[None, :, :])**2, axis=-1)
        np.fill_diagonal(dist, 1e9)
        for p_idx in range(n_particles):
            neighbors = np.argsort(dist[p_idx])[:k]
            Xi = X[i, p_idx]
            Xj = X[i, neighbors]
            p_feats = build_pairwise_features(np.tile(Xi, (len(neighbors), 1)), Xj)
            if y[i] == 1: sig_pairs.append(p_feats)
            else: bg_pairs.append(p_feats)
            
    sig_pairs = np.concatenate(sig_pairs, axis=0)
    bg_pairs = np.concatenate(bg_pairs, axis=0)
    all_pairs = np.concatenate([sig_pairs, bg_pairs], axis=0)
    
    # Use stats from this sample
    mu_vals = all_pairs.mean(axis=0)
    std_vals = all_pairs.std(axis=0)
    print(f"  Signal pairs: {len(sig_pairs):,} | Background pairs: {len(bg_pairs):,}")

    # Plot
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif'})
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, (ax, fname) in enumerate(zip(axes, PAIR_FEATURE_NAMES)):
        s_vals = sig_pairs[:, i]
        b_vals = bg_pairs[:, i]
        
        # Range for plotting
        combined = np.concatenate([s_vals, b_vals])
        lo, hi = np.percentile(combined, [0.5, 99.5])
        x_plot = np.linspace(lo, hi, 400)
        
        # 1. Right y-axis: Densities (Histograms)
        ax2 = ax.twinx()
        ax2.hist(s_vals, bins=60, range=(lo, hi), density=True, alpha=0.2, color="red", label="Signal")
        ax2.hist(b_vals, bins=60, range=(lo, hi), density=True, alpha=0.2, color="blue", label="Background")
        ax2.set_ylabel("Density", fontsize=9, color="gray")
        ax2.tick_params(axis='y', labelsize=8, labelcolor="gray")
        
        # 2. Left y-axis: KAN Activation & Empirical LLR
        mu, std = mu_vals[i], std_vals[i]
        x_norm = (x_plot - mu) / std
        phi = learned_activation(phi2_layer1, x_norm)[i]
        phi_std = standardize(phi)
        
        llr = empirical_llr(s_vals, b_vals, x_plot)
        llr_std = standardize(llr)
        
        mask_fin = np.isfinite(phi_std) & np.isfinite(llr_std)
        r = np.corrcoef(phi_std[mask_fin], llr_std[mask_fin])[0,1]
        
        ax.plot(x_plot, phi_std, color="#1f77b4", lw=2.2, label=r"KAN $\phi_2(x)$")
        ax.plot(x_plot, llr_std, color="black", lw=1.2, ls="--", alpha=0.7, label="Empirical LLR")
        
        ax.set_xlabel(fname, fontsize=13)
        ax.set_ylabel("Standardized Value", fontsize=11)
        ax.set_title(f"{fname} (r={r:.2f})", fontsize=14)
        ax.grid(True, alpha=0.2)
        
        if i == 0:
            # Legend in first subplot to avoid clutter
            lines, labels = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines + lines2, labels + labels2, fontsize=8, loc="upper right", framealpha=0.8)

    fig.suptitle("KAN-Pair: Pairwise Stream Interpretability vs Empirical Likelihood", fontsize=16, y=1.02)
    fig.tight_layout()
    
    out = RESULTS_DIR / "pairwise_llr_comparison.pdf"
    fig.savefig(out, dpi=400, bbox_inches="tight")
    print(f"[SAVED] {out}")
    
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy(out, FIGURES_DIR / "pairwise_llr_comparison.pdf")

if __name__ == "__main__":
    main()
