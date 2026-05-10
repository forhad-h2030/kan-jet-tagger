#!/usr/bin/env python3
"""Overlay learned KAN first-layer activations with empirical log-likelihood ratios.

For each of the 7 input features, computes:
  - Empirical LLR(x) = log[ p(x | top) / p(x | QCD) ] from test data
  - Learned activation phi_i(x) = mean over output neurons of ChebyKAN layer 1

Both are normalized to zero mean and unit std for shape comparison.
If they align, the first-layer KAN has learned the optimal univariate discriminant.

Outputs:
  results/llr_comparison.pdf
  paper/figures/llr_comparison.pdf
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

HERE        = Path(__file__).parent
ROOT        = HERE.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "paper" / "figures"

sys.path.insert(0, str(ROOT / "models"))
from kan_pfn import KANJetTagger, ChebyKANLayer

FEATURE_NAMES = [
    r"$\Delta\eta$",
    r"$\Delta\phi$",
    r"$\log\,p_T$",
    r"$\log\,E$",
    r"$\log\,(p_T/p_T^\mathrm{jet})$",
    r"$\log\,(E/E^\mathrm{jet})$",
    r"$\Delta R$",
]


def chebyshev_basis(x, degree):
    T = [np.ones_like(x), x.copy()]
    for _ in range(2, degree + 1):
        T.append(2 * x * T[-1] - T[-2])
    return np.stack(T, axis=-1)


def learned_activation(layer, x_range):
    """Total mean activation over output neurons: Chebyshev basis + residual SiLU."""
    x_norm = np.tanh(x_range)
    basis  = chebyshev_basis(x_norm, layer.degree)        # (n_pts, K+1)
    coeffs = layer.coeffs.detach().cpu().numpy()          # (out, in, K+1)
    coeffs_mean = coeffs.mean(axis=0)                     # (in, K+1)
    poly = np.einsum('ik,nk->in', coeffs_mean, basis)    # (in, n_pts)

    # Residual path: mean weight over output neurons × SiLU(x)
    res_w = layer.residual.weight.detach().cpu().numpy()  # (out, in)
    res_w_mean = res_w.mean(axis=0)                       # (in,)
    silu = x_range / (1.0 + np.exp(-x_range))            # (n_pts,)
    residual = res_w_mean[:, None] * silu[None, :]        # (in, n_pts)

    return poly + residual


def empirical_llr(sig_vals, bg_vals, x_range, bw=0.3):
    """Kernel-density estimate of log[p(x|sig)/p(x|bg)] at x_range points."""
    from scipy.stats import gaussian_kde
    kde_sig = gaussian_kde(sig_vals, bw_method=bw)
    kde_bg  = gaussian_kde(bg_vals,  bw_method=bw)
    p_sig = kde_sig(x_range)
    p_bg  = kde_bg(x_range)
    with np.errstate(divide='ignore', invalid='ignore'):
        llr = np.log((p_sig + 1e-9) / (p_bg + 1e-9))
    return llr


def standardize(arr):
    """Zero mean, unit std — for shape comparison only."""
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0 or finite.std() == 0:
        return arr
    return (arr - finite.mean()) / finite.std()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default=str(RESULTS_DIR / "kan_jet_opt.pt"))
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--degree", type=int, default=7)
    parser.add_argument("--n-jets", type=int, default=100_000)
    args = parser.parse_args()

    # ── Load model ────────────────────────────────────────────────────────────
    model = KANJetTagger(input_dim=7, hidden=args.hidden, degree=args.degree)
    model.load_state_dict(torch.load(args.model, map_location="cpu",
                                     weights_only=False))
    model.eval()
    layer = model.phi[0]   # first ChebyKAN layer: R^7 → R^(hidden//2)
    print(f"[MODEL] {args.model}  |  layer: {layer.in_features}→{layer.out_features}"
          f"  degree={layer.degree}")

    # ── Load test data ────────────────────────────────────────────────────────
    d     = np.load(ROOT / "data" / "topquark_particles_test.npz")
    X     = d["X"][:args.n_jets]      # (N, 100, 7)
    mask  = d["mask"][:args.n_jets]   # (N, 100)
    y     = d["y"][:args.n_jets]      # (N,)
    valid = mask.astype(bool)
    y_rep = np.repeat(y, mask.sum(axis=1))
    X_flat = X[valid]                  # (n_particles, 7)
    print(f"[DATA]  jets={args.n_jets}  particles={len(X_flat):,}"
          f"  sig={y.sum():,}  bg={(1-y).sum():,}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif'})
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, (ax, fname) in enumerate(zip(axes[:7], FEATURE_NAMES)):
        vals     = X_flat[:, i]
        sig_vals = vals[y_rep == 1]
        bg_vals  = vals[y_rep == 0]

        lo, hi   = np.percentile(vals, [1, 99])
        x_plot   = np.linspace(lo, hi, 400)

        # Right y-axis: signal/background density distributions
        ax2 = ax.twinx()
        ax2.hist(sig_vals, bins=60, range=(lo, hi), density=True,
                 alpha=0.2, color="red",  label="Signal")
        ax2.hist(bg_vals,  bins=60, range=(lo, hi), density=True,
                 alpha=0.2, color="blue", label="Background")
        ax2.set_ylabel("Density", fontsize=9, color="gray")
        ax2.tick_params(axis='y', labelsize=8, labelcolor="gray")

        # Learned activation (standardized for shape comparison)
        phi = learned_activation(layer, x_plot)[i]
        phi_std = standardize(phi)

        # Empirical LLR (standardized)
        llr     = empirical_llr(sig_vals, bg_vals, x_plot)
        llr_std = standardize(llr)

        # Pearson correlation
        mask_finite = np.isfinite(phi_std) & np.isfinite(llr_std)
        corr = (np.corrcoef(phi_std[mask_finite], llr_std[mask_finite])[0, 1]
                if mask_finite.sum() > 10 else float('nan'))

        ax.plot(x_plot, phi_std, color="#1f77b4", lw=2.2,
                label=r"KAN $\phi_1(x)$")
        ax.plot(x_plot, llr_std, color="black", lw=1.2, ls="--", alpha=0.7,
                label="Empirical LLR")

        ax.set_xlabel(fname, fontsize=13)
        ax.set_ylabel("Standardized Value", fontsize=11)
        ax.set_title(f"{fname} (r={corr:.2f})", fontsize=14)
        ax.grid(True, alpha=0.2)

        if i == 0:
            lines,  labels  = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines + lines2, labels + labels2,
                      fontsize=8, loc="upper right", framealpha=0.8)

    axes[7].axis("off")
    fig.suptitle(
        "KAN-PFN: Single-Particle Stream Interpretability vs Empirical Likelihood",
        fontsize=16, y=1.02,
    )
    fig.tight_layout()

    out = RESULTS_DIR / "llr_comparison.pdf"
    fig.savefig(out, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(out, FIGURES_DIR / "llr_comparison.pdf")
    print(f"[COPY ] {FIGURES_DIR / 'llr_comparison.pdf'}")


if __name__ == "__main__":
    main()
