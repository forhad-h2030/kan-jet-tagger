#!/usr/bin/env python3
"""Phi2 pairwise activation visualization for KAN-Pair.

Plots the learned first-layer Phi2 activations against each pair feature's
data distribution (signal vs background), showing that the pairwise KAN
encoder learns physics-interpretable transformations.

Usage:
  python3 evaluation/plot_phi2_activations.py \
      --model results/kan_pair_norm_s1.best.pt \
      --hidden 256 --degree 5 --phi2-hidden 64 --phi2-layers 2

The script loads the trained model (pair_mean/std are saved as buffers in
new checkpoints; for old checkpoints it falls back to the training-log
statistics).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

HERE        = Path(__file__).parent
ROOT        = HERE.parent
DATA_DIR    = ROOT / "data"
RESULTS_DIR = ROOT / "results"

sys.path.insert(0, str(ROOT / "models"))
from kan_pair import KANPairTagger, ChebyKANLayer, build_edge_features_physics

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

# Training-set statistics from the training log (fallback when checkpoint
# was saved before pair_mean/std were registered as buffers).
FALLBACK_MEAN = np.array([0.207, -1.912, -5.055, -4.732,
                           -9.787, -13.610,  0.326,  0.258], dtype=np.float32)
FALLBACK_STD  = np.array([0.155,  0.950,  1.470,  1.443,
                            2.178,   2.197,  0.209,  0.183], dtype=np.float32)


# ── Chebyshev helpers ─────────────────────────────────────────────────────────

def chebyshev_basis(x: np.ndarray, degree: int) -> np.ndarray:
    T = [np.ones_like(x), x.copy()]
    for _ in range(2, degree + 1):
        T.append(2 * x * T[-1] - T[-2])
    return np.stack(T, axis=-1)          # (n_pts, degree+1)


def layer_activations(layer: ChebyKANLayer, x_range: np.ndarray) -> np.ndarray:
    """Mean Chebyshev activation over output neurons for each input feature.

    x_range: 1-D array of (normalized) input values.
    Returns (n_in, n_pts).
    """
    x_norm = np.tanh(x_range)
    basis  = chebyshev_basis(x_norm, layer.degree)      # (n_pts, K+1)
    coeffs = layer.coeffs.detach().cpu().numpy()         # (out, in, K+1)
    coeffs_mean = coeffs.mean(axis=0)                    # (in, K+1)
    return np.einsum('ik,nk->in', coeffs_mean, basis)   # (in, n_pts)


# ── Pair feature collection ───────────────────────────────────────────────────

def collect_pair_features(X: np.ndarray, mask: np.ndarray, y: np.ndarray,
                           pair_mean: np.ndarray, pair_std: np.ndarray,
                           k: int = 16, batch_size: int = 512):
    """Compute normalized pair features from all jets in batches.

    Returns (feats_norm, labels) with shape (n_valid_pairs, 8) and (n_valid_pairs,).
    """
    feats_all, labels_all = [], []
    n_jets = len(X)

    for start in range(0, n_jets, batch_size):
        end   = min(start + batch_size, n_jets)
        X_b   = torch.tensor(X[start:end],    dtype=torch.float32)
        mask_b = torch.tensor(mask[start:end], dtype=torch.bool)
        y_b   = y[start:end]

        B, N, C = X_b.shape

        # k-NN distance matrix
        eta_phi = X_b[:, :, :2]
        diff    = eta_phi.unsqueeze(2) - eta_phi.unsqueeze(1)
        dists   = (diff ** 2).sum(-1)

        INF = 1e9
        pad = ~mask_b
        dists = dists + pad.unsqueeze(1).float() * INF
        dists = dists + pad.unsqueeze(2).float() * INF
        eye   = torch.eye(N, dtype=torch.bool).unsqueeze(0)
        dists = dists.masked_fill(eye, INF)
        _, idx = dists.topk(k, dim=-1, largest=False)   # (B, N, k)

        # Gather neighbors
        idx_exp = idx.unsqueeze(-1).expand(B, N, k, C)
        X_exp   = X_b.unsqueeze(1).expand(B, N, N, C)
        X_j     = torch.gather(X_exp, 2, idx_exp)
        X_i     = X_b.unsqueeze(2).expand(B, N, k, C)

        # Raw pair features
        e_feat = build_edge_features_physics(X_i, X_j).numpy()  # (B,N,k,8)

        # Validity: source AND neighbor must be real particles
        nbr_valid = torch.gather(
            mask_b.unsqueeze(1).expand(B, N, N), 2, idx
        ).numpy()
        src_valid = mask_b.unsqueeze(2).expand(B, N, k).numpy()
        valid = nbr_valid & src_valid                            # (B,N,k)

        # Labels per pair
        y_pair = np.broadcast_to(y_b[:, None, None], (B, N, k)).copy()

        # Flatten and keep valid
        e_flat = e_feat.reshape(-1, 8)[valid.reshape(-1)]
        y_flat = y_pair.reshape(-1)[valid.reshape(-1)]

        feats_all.append(e_flat)
        labels_all.append(y_flat)

    feats  = np.concatenate(feats_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)

    feats_norm = (feats - pair_mean) / pair_std
    return feats_norm, labels


# ── Figure ────────────────────────────────────────────────────────────────────

def fig_phi2_activations(model: KANPairTagger, X: np.ndarray,
                          mask: np.ndarray, y: np.ndarray,
                          out_path: Path, batch_size: int = 512):

    pair_mean = model.pair_mean.cpu().numpy()
    pair_std  = model.pair_std.cpu().numpy()
    layer     = model.phi2[0]    # ChebyKAN(8 → phi2_hidden)

    print("  Collecting pair features from test jets (batched)...")
    e_norm, y_pairs = collect_pair_features(
        X, mask, y, pair_mean, pair_std,
        k=model.k, batch_size=batch_size,
    )
    print(f"  Valid pairs: {len(e_norm):,}  "
          f"(signal: {y_pairs.sum():,}, bg: {(1-y_pairs).sum():,})")

    sig = (y_pairs == 1)
    bg  = (y_pairs == 0)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, (ax, fname) in enumerate(zip(axes, PAIR_FEATURE_NAMES)):
        vals = e_norm[:, i]
        lo, hi = np.percentile(vals, [2, 98])
        x_plot = np.linspace(lo, hi, 300)

        act = layer_activations(layer, x_plot)[i]    # (300,)
        act_std = act.std()
        if act_std > 0:
            act = (act - act.mean()) / act_std       # standardize for shape

        # Left axis: learned activation
        color_phi = "#d62728"
        ax.plot(x_plot, act, color=color_phi, lw=2.0, zorder=3)
        ax.set_ylabel(r"$\varphi_{2,i}$ (std.)", color=color_phi, fontsize=9)
        ax.tick_params(axis="y", labelcolor=color_phi, labelsize=8)

        # Right axis: feature distributions
        ax2 = ax.twinx()
        ax2.hist(vals[sig], bins=60, range=(lo, hi), density=True,
                 alpha=0.25, color="red",  label="Signal")
        ax2.hist(vals[bg],  bins=60, range=(lo, hi), density=True,
                 alpha=0.25, color="blue", label="Background")
        ax2.set_ylabel("Density", fontsize=8)
        ax2.tick_params(axis="y", labelsize=7)

        ax.set_title(f"{fname}\n"
                     r"$\mu_\mathrm{raw}=$" + f"{FALLBACK_MEAN[i]:.2f}",
                     fontsize=10)
        ax.set_xlabel("Normalized feature", fontsize=9)
        ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_elements = [
        Line2D([0], [0], color="#d62728", lw=2,
               label=r"Learned $\varphi_{2,i}(x)$ (mean over outputs)"),
        Patch(facecolor="red",  alpha=0.4, label="Signal (top)"),
        Patch(facecolor="blue", alpha=0.4, label="Background (QCD)"),
    ]
    fig.legend(handles=legend_elements, loc="lower right",
               bbox_to_anchor=(0.99, 0.01), fontsize=11)

    fig.suptitle(
        r"KAN-Pair: Learned $\Phi_2$ First-Layer Activations vs Pair Feature Distributions",
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",       type=str,
                        default=str(RESULTS_DIR / "kan_pair_norm_s1.best.pt"))
    parser.add_argument("--hidden",      type=int, default=256)
    parser.add_argument("--degree",      type=int, default=5)
    parser.add_argument("--phi2-layers", type=int, default=2)
    parser.add_argument("--phi2-hidden", type=int, default=64)
    parser.add_argument("--k",           type=int, default=16)
    parser.add_argument("--n-jets",      type=int, default=10_000,
                        help="Number of test jets to use (default: 10k)")
    parser.add_argument("--batch-size",  type=int, default=512)
    parser.add_argument("--out-dir",     type=str, default=str(RESULTS_DIR))
    args = parser.parse_args()

    model_path = Path(args.model)
    out_dir    = Path(args.out_dir)

    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        print("  Copy from Rivanna:")
        print("  scp rivanna:~/topjet-qec/results/kan_pair_norm_s1.best.pt results/")
        sys.exit(1)

    print(f"[LOAD] Model: {model_path}")
    model = KANPairTagger(
        k=args.k, hidden=args.hidden, degree=args.degree,
        mode="both", pair_features="physics",
        phi2_layers=args.phi2_layers, phi2_hidden=args.phi2_hidden,
    )
    ckpt  = torch.load(model_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Fall back to hardcoded training-log statistics for old checkpoints
    if model.pair_mean is None:
        print("[WARN] pair_mean/std not in checkpoint — using training-log fallback.")
        model.set_pair_stats(
            torch.tensor(FALLBACK_MEAN),
            torch.tensor(FALLBACK_STD),
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Parameters: {n_params:,}  k={args.k}  "
          f"degree={args.degree}  phi2_layers={args.phi2_layers}")

    print(f"[LOAD] Test data ({args.n_jets:,} jets)...")
    d    = np.load(DATA_DIR / "topquark_particles_test.npz")
    X    = d["X"][:args.n_jets]
    mask = d["mask"][:args.n_jets]
    y    = d["y"][:args.n_jets]
    print(f"  Signal: {y.sum():,}  Background: {(1-y).sum():,}")

    print("\n[PLOT] Phi2 activation functions...")
    fig_phi2_activations(
        model, X, mask, y,
        out_dir / "kan_pair_phi2_activations.pdf",
        batch_size=args.batch_size,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
