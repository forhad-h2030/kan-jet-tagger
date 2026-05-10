#!/usr/bin/env python3
"""KAN (Kolmogorov-Arnold Network) for top quark jet tagging.

Self-contained Chebyshev-basis KAN — no pykan dependency.
Architecture (PFN-style, permutation invariant):
  phi : ChebyKAN(7→64) → ChebyKAN(64→128)   per particle
  pool: masked mean over valid particles
  F   : ChebyKAN(128→64) → ChebyKAN(64→1)    global

Reference: Liu et al. 2024 arXiv:2404.19756
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from train_particlenet import ParticleCloudDataset, roc_auc

HERE        = Path(__file__).parent
DATA_DIR    = HERE.parent / "data"
RESULTS_DIR = HERE.parent / "results"


# =============================================================================
# Chebyshev KAN layer
# =============================================================================

class ChebyKANLayer(nn.Module):
    """Single KAN layer using Chebyshev polynomial basis.

    Each (input, output) pair has (degree+1) learnable coefficients.
    A linear residual path is added for training stability.
    """

    def __init__(self, in_features: int, out_features: int, degree: int = 5):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.degree       = degree

        # Learnable Chebyshev coefficients: (out, in, degree+1)
        self.coeffs = nn.Parameter(
            torch.empty(out_features, in_features, degree + 1)
        )
        nn.init.normal_(self.coeffs, std=0.1)

        # Linear residual (SiLU pre-activation)
        self.residual = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize input to [-1, 1] for Chebyshev stability
        x_norm = torch.tanh(x)

        # Build Chebyshev basis T_0 ... T_degree
        T = [torch.ones_like(x_norm), x_norm]
        for _ in range(2, self.degree + 1):
            T.append(2 * x_norm * T[-1] - T[-2])
        basis = torch.stack(T, dim=-1)   # (..., in, degree+1)

        # Weighted sum over basis and input dims
        y = torch.einsum('...id,oid->...o', basis, self.coeffs)

        return y + self.residual(torch.nn.functional.silu(x))


# =============================================================================
# KAN jet tagger
# =============================================================================

class KANJetTagger(nn.Module):
    """Permutation-invariant KAN tagger (PFN-style)."""

    def __init__(self, input_dim: int = 7, hidden: int = 128, degree: int = 5):
        super().__init__()
        # Per-particle encoder phi
        self.phi = nn.Sequential(
            ChebyKANLayer(input_dim, hidden // 2, degree),
            nn.LayerNorm(hidden // 2),
            ChebyKANLayer(hidden // 2, hidden, degree),
            nn.LayerNorm(hidden),
        )
        # Global classifier F
        self.F = nn.Sequential(
            ChebyKANLayer(hidden, hidden // 2, degree),
            nn.LayerNorm(hidden // 2),
            ChebyKANLayer(hidden // 2, 1, degree=3),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, N, 7), mask: (B, N) bool
        h = self.phi(x)                                # (B, N, hidden)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)  # (B, hidden)
        return self.F(pooled).squeeze(1)               # (B,)


# =============================================================================
# Training utilities
# =============================================================================

def train_epoch(model, loader, optimizer, criterion, device, scheduler=None):
    model.train()
    total_loss, correct, count = 0.0, 0, 0
    for X, mask, y in loader:
        X, mask, y = X.to(device), mask.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X, mask)
        loss   = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item() * len(y)
        correct    += ((torch.sigmoid(logits) >= 0.5).float() == y).sum().item()
        count      += len(y)
    return total_loss / max(count, 1), correct / max(count, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_all, s_all = [], []
    for X, mask, y in loader:
        s = torch.sigmoid(model(X.to(device), mask.to(device)))
        y_all.append(y.numpy()); s_all.append(s.cpu().numpy())
    y_true  = np.concatenate(y_all)
    y_score = np.concatenate(s_all)
    auc     = roc_auc(y_true, y_score)
    acc     = (y_true == (y_score >= 0.5)).mean()
    return auc, acc, y_true, y_score


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=20)
    parser.add_argument("--batch-size", type=int,   default=384)
    parser.add_argument("--lr",         type=float, default=3e-3)
    parser.add_argument("--hidden",     type=int,   default=128)
    parser.add_argument("--degree",     type=int,   default=5)
    parser.add_argument("--run-name",   type=str,   default="kan_jet")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS_DIR.mkdir(exist_ok=True)

    print("[LOAD] Reading NPZ files ...")
    splits = {}
    for s in ("train", "val", "test"):
        path = DATA_DIR / f"topquark_particles_{s}.npz"
        if not path.exists():
            print(f"[ERROR] {path} not found."); sys.exit(1)
        d = np.load(path)
        splits[s] = (d["X"], d["mask"], d["y"])

    loaders = {s: DataLoader(ParticleCloudDataset(*splits[s]),
                             batch_size=args.batch_size,
                             shuffle=(s == "train"), num_workers=0)
               for s in splits}

    model     = KANJetTagger(input_dim=7, hidden=args.hidden, degree=args.degree).to(device)
    n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] KANJetTagger | params: {n_params:,} | degree={args.degree} | hidden={args.hidden}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr,
        steps_per_epoch=len(loaders["train"]), epochs=args.epochs,
        pct_start=0.4, div_factor=10, final_div_factor=600,
        anneal_strategy='linear', three_phase=True,
    )
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc, best_epoch = 0.0, 0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, loaders["train"], optimizer,
                                            criterion, device, scheduler)
        val_auc, val_acc, _, _ = evaluate(model, loaders["val"], device)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch   = epoch
            torch.save(model.state_dict(), RESULTS_DIR / f"{args.run_name}.pt")

        print(f"  epoch {epoch:02d} | loss {train_loss:.4f} | "
              f"train_acc {train_acc:.4f} | val_auc {val_auc:.4f}"
              + (" *" if val_auc == best_val_auc else ""))

    print(f"\n[EVAL] Best checkpoint: epoch {best_epoch}, val_auc={best_val_auc:.4f}")
    model.load_state_dict(torch.load(RESULTS_DIR / f"{args.run_name}.pt", map_location=device))
    test_auc, test_acc, y_te, s_te = evaluate(model, loaders["test"], device)

    print("\n" + "=" * 54)
    print(f"  Model    : KAN (Chebyshev degree={args.degree})")
    print(f"  Test AUC : {test_auc:.4f}")
    print(f"  Test Acc : {test_acc:.4f}")
    print("=" * 54)

    np.savez(RESULTS_DIR / f"{args.run_name}.y_preds.npz", y_true=y_te, y_score=s_te)
    summary = {
        "run_name": args.run_name, "test_auc": test_auc, "test_acc": test_acc,
        "best_val_auc": best_val_auc, "best_epoch": best_epoch,
        "n_params": n_params, "hidden": args.hidden, "degree": args.degree,
    }
    (RESULTS_DIR / f"{args.run_name}.summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[SAVED] {RESULTS_DIR / args.run_name}.summary.json")


if __name__ == "__main__":
    main()
