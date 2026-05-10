#!/usr/bin/env python3
"""KAN interpretability visualization for the paper.

Produces publication-quality figures:
  Fig 1 — Learned activation functions φ_i(x) for each of the 7 input features
           (first KAN layer, averaged over output neurons)
  Fig 2 — Feature importance: L2 norm of coefficients per input feature
  Fig 3 — KAN score distribution: signal vs background separation

Usage (run locally, Mac):
  # First copy weights from Rivanna:
  #   scp rivanna:/path/to/results/kan_jet_opt.pt results/
  #   scp rivanna:/path/to/results/kan_jet.pt results/   (if opt not done yet)

  python3 evaluation/kan_interpretability.py --model results/kan_jet_opt.pt
  python3 evaluation/kan_interpretability.py --model results/kan_jet.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torch.nn as nn

HERE        = Path(__file__).parent
ROOT        = HERE.parent
DATA_DIR    = ROOT / "data"
RESULTS_DIR = ROOT / "results"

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
FEATURE_KEYS = ["deta", "dphi", "log_pT", "log_E", "log_pT_rel", "log_E_rel", "dR"]

# ── helpers ──────────────────────────────────────────────────────────────────

def chebyshev_basis(x: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate Chebyshev basis T_0...T_degree at x (already in [-1,1])."""
    T = [np.ones_like(x), x.copy()]
    for _ in range(2, degree + 1):
        T.append(2 * x * T[-1] - T[-2])
    return np.stack(T, axis=-1)   # (..., degree+1)


def learned_activation(layer: ChebyKANLayer, x_range: np.ndarray) -> np.ndarray:
    """Return φ_i(x) for each input feature i, averaged over output neurons.

    Returns array of shape (in_features, len(x_range)).
    """
    x_norm = np.tanh(x_range)                        # normalize to [-1,1]
    basis  = chebyshev_basis(x_norm, layer.degree)   # (n_pts, degree+1)

    coeffs = layer.coeffs.detach().cpu().numpy()     # (out, in, degree+1)
    # Mean over output neurons → (in, degree+1)
    coeffs_mean = coeffs.mean(axis=0)
    # φ_i(x) = Σ_k c_{i,k} T_k(x)
    activations = np.einsum('ik,nk->in', coeffs_mean, basis)   # (in, n_pts)
    return activations


def feature_importance(layer: ChebyKANLayer) -> np.ndarray:
    """L2 norm of coefficients per input feature (summed over outputs)."""
    coeffs = layer.coeffs.detach().cpu().numpy()   # (out, in, degree+1)
    return np.sqrt((coeffs ** 2).sum(axis=(0, 2))) # (in,)


# ── load data ─────────────────────────────────────────────────────────────────

def load_test_sample(n: int = 50_000):
    """Load n test jets, return (X_flat, mask_flat, y) where X_flat is (N_valid, 7)."""
    d    = np.load(DATA_DIR / "topquark_particles_test.npz")
    X    = d["X"][:n]      # (n, 100, 7)
    mask = d["mask"][:n]   # (n, 100)
    y    = d["y"][:n]      # (n,)
    return X, mask, y


# ── figures ───────────────────────────────────────────────────────────────────

def fig_activations(model: KANJetTagger, X: np.ndarray, mask: np.ndarray, y: np.ndarray,
                    out_path: Path):
    """Plot learned φ_i(x) for each input feature (first KAN layer)."""
    layer = model.phi[0]   # first ChebyKANLayer

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.flatten()

    sig_mask = (y == 1)
    bg_mask  = (y == 0)

    for i, (ax, fname) in enumerate(zip(axes[:7], FEATURE_NAMES)):
        # Raw feature values for valid particles
        valid = mask.astype(bool)                   # (n, 100)
        vals  = X[:, :, i][valid]                   # all valid particle values
        y_rep = np.repeat(y, mask.sum(axis=1))      # label per particle

        sig_vals = vals[y_rep == 1]
        bg_vals  = vals[y_rep == 0]

        # Range for plotting: 1st–99th percentile of data
        lo, hi = np.percentile(vals, [1, 99])
        x_plot = np.linspace(lo, hi, 300)

        # Learned activation
        activation = learned_activation(layer, x_plot)[i]   # (300,)

        # Left y-axis: φ(x)
        color_phi = "#1f77b4"
        ax.plot(x_plot, activation, color=color_phi, lw=2, label=r"$\phi_i(x)$")
        ax.set_xlabel(fname, fontsize=11)
        ax.set_ylabel(r"$\phi_i(x)$", color=color_phi, fontsize=10)
        ax.tick_params(axis='y', labelcolor=color_phi)

        # Right y-axis: data distribution
        ax2 = ax.twinx()
        ax2.hist(sig_vals, bins=60, range=(lo, hi), density=True,
                 alpha=0.25, color="red",  label="Signal")
        ax2.hist(bg_vals,  bins=60, range=(lo, hi), density=True,
                 alpha=0.25, color="blue", label="Background")
        ax2.set_ylabel("Density", fontsize=9)
        ax2.tick_params(axis='y', labelsize=8)

        ax.set_title(FEATURE_KEYS[i], fontsize=10)
        ax.grid(True, alpha=0.3)

    # Legend in the last (empty) subplot
    axes[7].axis("off")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#1f77b4", lw=2, label=r"Learned $\phi_i(x)$"),
        Patch(facecolor="red",  alpha=0.4, label="Signal"),
        Patch(facecolor="blue", alpha=0.4, label="Background"),
    ]
    axes[7].legend(handles=legend_elements, loc="center", fontsize=12)

    fig.suptitle("KAN: Learned Activation Functions (Layer 1)", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def fig_importance(model: KANJetTagger, out_path: Path):
    """Bar chart of feature importance (L2 norm of coefficients, layer 1)."""
    layer      = model.phi[0]
    importance = feature_importance(layer)
    importance = importance / importance.max()   # normalize to [0,1]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(range(7), importance, color=plt.cm.viridis(importance))
    ax.set_xticks(range(7))
    ax.set_xticklabels(FEATURE_NAMES, fontsize=11)
    ax.set_ylabel("Relative importance (L2 norm, normalized)", fontsize=11)
    ax.set_title("KAN Feature Importance (Layer 1)", fontsize=12)
    ax.set_ylim(0, 1.15)
    for bar, val in zip(bars, importance):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def fig_score_distribution(model: KANJetTagger, X: np.ndarray,
                            mask: np.ndarray, y: np.ndarray, out_path: Path):
    """KAN output score distribution for signal vs background."""
    model.eval()
    X_t    = torch.tensor(X,    dtype=torch.float32)
    mask_t = torch.tensor(mask, dtype=torch.bool)

    scores = []
    batch  = 1024
    with torch.no_grad():
        for start in range(0, len(X_t), batch):
            s = torch.sigmoid(model(X_t[start:start+batch], mask_t[start:start+batch]))
            scores.append(s.numpy())
    scores = np.concatenate(scores)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 60)
    ax.hist(scores[y == 1], bins=bins, density=True, alpha=0.6,
            color="red",  label=f"Signal  (AUC region)")
    ax.hist(scores[y == 0], bins=bins, density=True, alpha=0.6,
            color="blue", label="Background")
    ax.set_xlabel("KAN score", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("KAN Score Distribution: Signal vs Background", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   type=str,
                        default=str(RESULTS_DIR / "kan_jet_opt.pt"),
                        help="Path to trained KAN weights (.pt)")
    parser.add_argument("--hidden",  type=int, default=256)
    parser.add_argument("--degree",  type=int, default=7)
    parser.add_argument("--n-jets",  type=int, default=50_000,
                        help="Number of test jets to use for plots")
    parser.add_argument("--out-dir", type=str, default=str(RESULTS_DIR))
    args = parser.parse_args()

    model_path = Path(args.model)
    out_dir    = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    # Try opt model, fall back to base
    if not model_path.exists():
        fallback = RESULTS_DIR / "kan_jet.pt"
        if fallback.exists():
            print(f"[WARN] {model_path} not found, using {fallback}")
            model_path = fallback
            args.hidden, args.degree = 128, 5
        else:
            print(f"[ERROR] No KAN weights found. Copy from Rivanna:")
            print(f"  scp rivanna:~/topjet-qec/results/kan_jet_opt.pt results/")
            print(f"  scp rivanna:~/topjet-qec/results/kan_jet.pt results/")
            sys.exit(1)

    print(f"[LOAD] Model: {model_path}")
    model = KANJetTagger(input_dim=7, hidden=args.hidden, degree=args.degree)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Parameters: {n_params:,} | hidden={args.hidden} | degree={args.degree}")

    print(f"[LOAD] Test data ({args.n_jets:,} jets) ...")
    X, mask, y = load_test_sample(args.n_jets)
    print(f"  Signal: {y.sum():,}  Background: {(1-y).sum():,}")

    print("\n[PLOT] Figure 1: Learned activation functions ...")
    fig_activations(model, X, mask, y, out_dir / "kan_activations.pdf")

    print("[PLOT] Figure 2: Feature importance ...")
    fig_importance(model, out_dir / "kan_feature_importance.pdf")

    print("[PLOT] Figure 3: Score distribution ...")
    fig_score_distribution(model, X, mask, y, out_dir / "kan_score_dist.pdf")

    print("\nDone. Figures saved to:", out_dir)


if __name__ == "__main__":
    main()
