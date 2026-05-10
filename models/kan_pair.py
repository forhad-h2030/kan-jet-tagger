#!/usr/bin/env python3
"""KAN-Pair: Pairwise DeepSets with Chebyshev KAN edge functions.

Architecture (no GNN, no iterative message passing):

  f(jet) = F( combine(S1, S2) )

  S1 = mean_{valid i}   Phi1(x_i)
  S2 = mean_{valid i}   mean_{valid j in kNN(i)}  Phi2(pair_features(x_i, x_j))

  combine: "concat" (default, interpretable) or "sum"
  --mode:  single (S1 only) | pair (S2 only) | both (default)

Pair feature modes:
  edgeconv  : [x_i | x_j - x_i]  (14-dim, same as EdgeConv)
  physics   : [DRij, log(DRij), log_zi, log_zj, log_zi+log_zj,
               log(zi*zj*DRij^2), DRi, DRj]  (8-dim, interpretable)

Usage:
  python3 models/train_kan_pair.py \
      --k 16 --hidden 256 --degree 5 --epochs 20 \
      --batch-size 256 --lr 3e-3 --seed 1 \
      --mode both --combine concat --pair-features physics \
      --run-name kan_pair_phys_s1
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

HERE     = Path(__file__).parent
ROOT     = HERE.parent
DATA_DIR = ROOT / "data"
RES_DIR  = ROOT / "results"
RES_DIR.mkdir(exist_ok=True)

EPS = 1e-6   # numerical safety for log


# ── ChebyKAN layer ────────────────────────────────────────────────────────────

class ChebyKANLayer(nn.Module):
    def __init__(self, in_features, out_features, degree=5):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.degree       = degree
        self.coeffs   = nn.Parameter(
            torch.randn(out_features, in_features, degree + 1) * 0.1)
        self.residual = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x):
        xn = torch.tanh(x)
        T  = [torch.ones_like(xn), xn]
        for _ in range(2, self.degree + 1):
            T.append(2 * xn * T[-1] - T[-2])
        basis = torch.stack(T, dim=-1)                 # (..., in, K+1)
        y = torch.einsum('...id,oid->...o', basis, self.coeffs)
        return y + self.residual(F.silu(x))


# ── Pair feature construction ─────────────────────────────────────────────────
# Feature index map for the 7 per-particle features:
#  0: deta  1: dphi  2: log_pT  3: log_E  4: log_pT_rel  5: log_E_rel  6: dR

def build_edge_features_edgeconv(X_i, X_j):
    """[x_i | x_j - x_i]  →  14-dim."""
    return torch.cat([X_i, X_j - X_i], dim=-1)


def build_edge_features_physics(X_i, X_j):
    """8 physically interpretable pair variables.

    1. DRij          pairwise angular separation
    2. log(DRij)     log scale
    3. log_zi        log pT fraction of particle i  (= x_i[4])
    4. log_zj        log pT fraction of particle j
    5. log_zi+log_zj log of product of pT fractions
    6. log(zi*zj*DRij^2)  two-point energy-correlation proxy
    7. DRi           particle i distance from jet axis  (= x_i[6])
    8. DRj           particle j distance from jet axis
    """
    deta  = X_i[..., 0] - X_j[..., 0]
    dphi  = X_i[..., 1] - X_j[..., 1]
    DRij  = torch.sqrt(deta ** 2 + dphi ** 2 + EPS)
    logDR = torch.log(DRij)

    log_zi = X_i[..., 4]          # log(pT_i / pT_jet)
    log_zj = X_j[..., 4]
    log_zizj = log_zi + log_zj    # log(z_i * z_j)

    # Energy-correlation proxy: log(z_i * z_j * DR_ij^2)
    ec2 = log_zizj + 2 * logDR

    DRi = X_i[..., 6]             # particle i distance from jet axis
    DRj = X_j[..., 6]

    return torch.stack([DRij, logDR, log_zi, log_zj,
                        log_zizj, ec2, DRi, DRj], dim=-1)


def build_edge_features_physicsv2(X_i, X_j):
    """9 features: physics 8 + log(z_i / z_j) explicit ratio."""
    base      = build_edge_features_physics(X_i, X_j)   # (..., 8)
    log_ratio = X_i[..., 4] - X_j[..., 4]               # log(z_i / z_j)
    return torch.cat([base, log_ratio.unsqueeze(-1)], dim=-1)


PAIR_BUILDERS = {
    "edgeconv":   (build_edge_features_edgeconv,   14),
    "physics":    (build_edge_features_physics,      8),
    "physicsv2":  (build_edge_features_physicsv2,    9),
}


# ── KAN-Pair model ────────────────────────────────────────────────────────────

class KANPairTagger(nn.Module):
    def __init__(self, k=16, hidden=256, degree=5,
                 mode="both", combine="concat",
                 pair_features="physics", phi2_layers=1,
                 phi2_hidden=None, passes=1, pass2_dim=64):
        """phi2_hidden: intermediate width for phi2 hidden layers.
        Defaults to hidden.  Use a smaller value (e.g. 64) to keep deep
        phi2 fast: KAN(pair_dim→phi2_hidden) → KAN(phi2_hidden→hidden).

        passes: 1 (default) or 2.  When passes=2 a second EdgeConv-style
        message-passing block runs on per-particle reps from pass 1.
        pass2_dim: projection dim for the 2H → pass2_dim linear before phi2b.
        """
        super().__init__()
        self.k            = k
        self.mode         = mode
        self.combine      = combine
        self.passes       = passes
        self.pass2_dim    = pass2_dim
        self.pair_feat_fn, pair_dim = PAIR_BUILDERS[pair_features]
        # Registered as buffers so they are saved/loaded with the checkpoint.
        self.register_buffer("pair_mean", None)
        self.register_buffer("pair_std",  None)
        ph = phi2_hidden if phi2_hidden is not None else hidden

        if mode in ("single", "both"):
            self.phi1 = ChebyKANLayer(7, hidden, degree)
        if mode in ("pair", "both"):
            if phi2_layers == 1:
                self.phi2 = nn.Sequential(ChebyKANLayer(pair_dim, hidden, degree))
            else:
                # First layer: pair_dim → ph
                # Middle layers: ph → ph  (0 or more)
                # Last layer:   ph → hidden
                layers = [ChebyKANLayer(pair_dim, ph, degree)]
                for _ in range(phi2_layers - 2):
                    layers.append(ChebyKANLayer(ph, ph, degree))
                layers.append(ChebyKANLayer(ph, hidden, degree))
                self.phi2 = nn.Sequential(*layers)

            if passes == 2:
                # Pass-2: EdgeConv on per-particle reps from pass 1.
                # [node_i | node_j - node_i] (2H) → project → KAN → H
                self.pass2_proj = nn.Linear(2 * hidden, pass2_dim, bias=False)
                self.phi2b = ChebyKANLayer(pass2_dim, hidden, degree)

        if mode == "both" and combine == "concat":
            clf_in = 2 * hidden
        else:
            clf_in = hidden

        self.clf = nn.Sequential(
            ChebyKANLayer(clf_in, hidden // 2, degree),
            nn.Linear(hidden // 2, 1, bias=True),
        )

    def set_pair_stats(self, mean, std):
        """Store per-feature mean/std for pair feature normalisation."""
        device = next(self.parameters()).device
        self.pair_mean = mean.to(device).clone()
        self.pair_std  = std.to(device).clone()

    # ── k-NN graph ────────────────────────────────────────────────────────────

    def _build_knn(self, X, mask):
        """Returns idx (B, N, k) and neighbor_valid (B, N, k)."""
        B, N, _ = X.shape
        eta_phi = X[:, :, :2]
        # Features are already relative to jet axis so phi is centered at 0;
        # no particle is near the ±π boundary on this benchmark.
        # For raw detector coordinates, dphi would need periodic wrapping.
        diff    = eta_phi.unsqueeze(2) - eta_phi.unsqueeze(1)   # (B,N,N,2)
        dists   = (diff ** 2).sum(-1)                            # (B,N,N)

        INF = 1e9
        pad = ~mask                                              # (B,N)
        dists = dists + pad.unsqueeze(1).float() * INF          # invalid neighbors
        dists = dists + pad.unsqueeze(2).float() * INF          # invalid source
        eye   = torch.eye(N, device=X.device, dtype=torch.bool).unsqueeze(0)
        dists = dists.masked_fill(eye, INF)

        _, idx = dists.topk(self.k, dim=-1, largest=False)      # (B,N,k)

        # Neighbor validity: True only if the neighbor is a real particle
        neighbor_valid = torch.gather(
            mask.unsqueeze(1).expand(B, N, N),
            2, idx,
        )                                                        # (B,N,k)
        return idx, neighbor_valid

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, X, mask):
        B, N, C = X.shape
        fmask   = mask.float()
        n_valid = fmask.sum(dim=1, keepdim=True).clamp(min=1)   # (B,1)

        parts = []

        # ── Single-particle term ─────────────────────────────────────────────
        if self.mode in ("single", "both"):
            s1 = self.phi1(X) * fmask.unsqueeze(-1)             # (B,N,H)
            S1 = s1.sum(dim=1) / n_valid                        # (B,H)
            parts.append(S1)

        # ── Pairwise term ────────────────────────────────────────────────────
        if self.mode in ("pair", "both"):
            idx, nbr_valid = self._build_knn(X, mask)           # (B,N,k)

            # Gather neighbor features
            idx_exp = idx.unsqueeze(-1).expand(B, N, self.k, C)
            X_exp   = X.unsqueeze(1).expand(B, N, N, C)
            X_j     = torch.gather(X_exp, 2, idx_exp)           # (B,N,k,C)
            X_i     = X.unsqueeze(2).expand(B, N, self.k, C)

            # Build pair features (optionally normalised)
            e_feat = self.pair_feat_fn(X_i, X_j)               # (B,N,k,D)
            if self.pair_mean is not None:
                e_feat = (e_feat - self.pair_mean) / self.pair_std
            D      = e_feat.shape[-1]
            h      = self.phi2(e_feat.reshape(B * N * self.k, D))
            H      = h.shape[-1]
            h      = h.reshape(B, N, self.k, H)

            # Mask invalid neighbors before averaging
            h = h * nbr_valid.float().unsqueeze(-1)             # zero bad nbrs
            n_valid_nbr = nbr_valid.float().sum(dim=2,
                                keepdim=True).clamp(min=1)      # (B,N,1)
            node_rep = h.sum(dim=2) / n_valid_nbr              # (B,N,H)

            if self.passes == 2:
                # Build EdgeConv-style features from per-particle reps.
                # [node_i | node_j - node_i]  →  project  →  phi2b
                node_j = torch.gather(
                    node_rep.unsqueeze(1).expand(B, N, N, H),
                    2,
                    idx.unsqueeze(-1).expand(B, N, self.k, H),
                )                                               # (B,N,k,H)
                node_i = node_rep.unsqueeze(2).expand(B, N, self.k, H)
                e2     = torch.cat([node_i, node_j - node_i], dim=-1)  # (B,N,k,2H)
                e2p    = self.pass2_proj(e2)                   # (B,N,k,pass2_dim)
                h2     = self.phi2b(e2p.reshape(B * N * self.k, self.pass2_dim))
                h2     = h2.reshape(B, N, self.k, H)
                h2     = h2 * nbr_valid.float().unsqueeze(-1)
                node_rep = h2.sum(dim=2) / n_valid_nbr         # (B,N,H)

            # Mask invalid source particles, average over valid
            node_rep = node_rep * fmask.unsqueeze(-1)
            S2 = node_rep.sum(dim=1) / n_valid                 # (B,H)
            parts.append(S2)

        # ── Combine & classify ───────────────────────────────────────────────
        if self.combine == "concat" and len(parts) == 2:
            combined = torch.cat(parts, dim=-1)
        else:
            combined = sum(parts)

        return self.clf(combined).squeeze(-1)


# ── Data ──────────────────────────────────────────────────────────────────────

def load_split(split):
    d    = np.load(DATA_DIR / f"topquark_particles_{split}.npz")
    X    = torch.tensor(d["X"],    dtype=torch.float32)
    mask = torch.tensor(d["mask"], dtype=torch.bool)
    y    = torch.tensor(d["y"],    dtype=torch.float32)
    return TensorDataset(X, mask, y)


# ── Pair feature statistics ───────────────────────────────────────────────────

@torch.no_grad()
def compute_pair_feature_stats(loader, model, device, n_batches=50):
    """Sample training batches to compute per-feature mean/std of pair features."""
    model.eval()
    all_feats = []
    for i, (X, mask, _) in enumerate(loader):
        if i >= n_batches:
            break
        X, mask = X.to(device), mask.to(device)
        B, N, C = X.shape
        idx, nbr_valid = model._build_knn(X, mask)
        idx_exp = idx.unsqueeze(-1).expand(B, N, model.k, C)
        X_j     = torch.gather(X.unsqueeze(1).expand(B, N, N, C), 2, idx_exp)
        X_i     = X.unsqueeze(2).expand(B, N, model.k, C)
        e_feat  = model.pair_feat_fn(X_i, X_j)              # (B,N,k,D)
        valid   = nbr_valid & mask.unsqueeze(2)              # (B,N,k)
        all_feats.append(e_feat[valid].cpu())
    feats = torch.cat(all_feats, dim=0)                      # (n_valid_pairs, D)
    return feats.mean(0), feats.std(0).clamp(min=1e-5)


# ── Training / evaluation ─────────────────────────────────────────────────────

def train_epoch(model, loader, opt, scheduler, device):
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss, n = 0.0, 0
    for X, mask, y in loader:
        X, mask, y = X.to(device), mask.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(X, mask), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        total_loss += loss.item() * len(y)
        n          += len(y)
    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_scores, all_y = [], []
    for X, mask, y in loader:
        logits = model(X.to(device), mask.to(device))
        all_scores.append(torch.sigmoid(logits).cpu())
        all_y.append(y)
    scores = torch.cat(all_scores).numpy()
    y      = torch.cat(all_y).numpy()
    return (roc_auc_score(y, scores),
            ((scores >= 0.5) == y).mean(),
            scores, y)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k",            type=int,   default=16)
    parser.add_argument("--hidden",       type=int,   default=256)
    parser.add_argument("--degree",       type=int,   default=5)
    parser.add_argument("--epochs",       type=int,   default=20)
    parser.add_argument("--batch-size",   type=int,   default=256)
    parser.add_argument("--lr",           type=float, default=3e-3)
    parser.add_argument("--seed",         type=int,   default=1)
    parser.add_argument("--mode",         choices=["single", "pair", "both"],
                        default="both")
    parser.add_argument("--combine",      choices=["sum", "concat"],
                        default="concat")
    parser.add_argument("--pair-features",choices=["edgeconv", "physics", "physicsv2"],
                        default="physics")
    parser.add_argument("--run-name",              type=str,   default="kan_pair")
    parser.add_argument("--phi2-layers",  type=int,   default=1,
                        help="Number of ChebyKAN layers in phi2 (default 1)")
    parser.add_argument("--phi2-hidden", type=int,   default=None,
                        help="Intermediate width for phi2 hidden layers (default = --hidden)")
    parser.add_argument("--normalize-pair-features", action="store_true",
                        help="Standardise pair features using train-set mean/std")
    parser.add_argument("--passes",      type=int,   default=1, choices=[1, 2],
                        help="Number of message-passing rounds (default 1)")
    parser.add_argument("--pass2-dim",   type=int,   default=64,
                        help="Projection dim for pass-2 EdgeConv features (default 64)")
    parser.add_argument("--resume",      type=str,   default=None,
                        help="Path to .best.pt checkpoint to resume from")
    parser.add_argument("--extra-epochs", type=int,  default=50,
                        help="Additional epochs when --resume is set (uses cosine LR)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Loading data...")
    train_loader = DataLoader(load_split("train"), batch_size=args.batch_size,
                              shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(load_split("val"),   batch_size=512,
                              shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(load_split("test"),  batch_size=512,
                              shuffle=False, num_workers=4, pin_memory=True)

    model = KANPairTagger(
        k=args.k, hidden=args.hidden, degree=args.degree,
        mode=args.mode, combine=args.combine,
        pair_features=args.pair_features,
        phi2_layers=args.phi2_layers,
        phi2_hidden=args.phi2_hidden,
        passes=args.passes,
        pass2_dim=args.pass2_dim,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}  |  k={args.k}  hidden={args.hidden}"
          f"  degree={args.degree}  mode={args.mode}"
          f"  combine={args.combine}  pair_features={args.pair_features}"
          f"  phi2_layers={args.phi2_layers}"
          f"  phi2_hidden={args.phi2_hidden or args.hidden}"
          f"  passes={args.passes}  pass2_dim={args.pass2_dim}")

    if args.normalize_pair_features and args.mode in ("pair", "both"):
        print("Computing pair feature statistics (50 training batches)...")
        mean, std = compute_pair_feature_stats(train_loader, model, device)
        model.set_pair_stats(mean, std)
        print(f"  mean: {[f'{v:.3f}' for v in mean.tolist()]}")
        print(f"  std:  {[f'{v:.3f}' for v in std.tolist()]}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.999), weight_decay=1e-4)

    # ── Resume from checkpoint ────────────────────────────────────────────────
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        if ckpt.get("pair_mean") is not None:
            model.set_pair_stats(ckpt["pair_mean"], ckpt["pair_std"])
        best_val_auc  = ckpt["val_auc"]
        start_epoch   = ckpt["epoch"] + 1
        total_epochs  = ckpt["epoch"] + args.extra_epochs
        best_epoch    = ckpt["epoch"]
        best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        # Fine-tuning: cosine decay from lr/10 to lr/1000 over extra epochs
        fine_lr = args.lr / 10
        for g in opt.param_groups:
            g["lr"] = fine_lr
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.extra_epochs * len(train_loader),
            eta_min=args.lr / 1000,
        )
        print(f"[RESUME] Loaded {args.resume}  (epoch {ckpt['epoch']},"
              f" val_auc={best_val_auc:.4f})")
        print(f"         Fine-tuning {args.extra_epochs} more epochs"
              f" (lr {fine_lr:.2e} → {args.lr/1000:.2e})")
    else:
        start_epoch  = 1
        total_epochs = args.epochs
        best_val_auc, best_epoch, best_state = 0.0, 0, None
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=args.lr,
            steps_per_epoch=len(train_loader),
            epochs=args.epochs,
            pct_start=0.4,
            div_factor=10,
            final_div_factor=600,
            three_phase=True,
            anneal_strategy="linear",
        )

    ckpt_path = RES_DIR / f"{args.run_name}.best.pt"

    for epoch in range(start_epoch, total_epochs + 1):
        t0   = time.time()
        loss = train_epoch(model, train_loader, opt, scheduler, device)
        val_auc, val_acc, _, _ = evaluate(model, val_loader, device)
        dt   = time.time() - t0

        marker = " *" if val_auc > best_val_auc else ""
        print(f"  epoch {epoch:02d} | loss {loss:.4f} | val_acc {val_acc:.4f}"
              f" | val_auc {val_auc:.4f}{marker}  [{dt:.0f}s]")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch   = epoch
            best_state   = {k: v.cpu().clone()
                            for k, v in model.state_dict().items()}
            torch.save({"epoch": epoch, "model_state_dict": best_state,
                        "val_auc": best_val_auc, "args": vars(args),
                        "pair_mean": model.pair_mean,
                        "pair_std":  model.pair_std},
                       ckpt_path)

    print(f"\n[EVAL] Best checkpoint: epoch {best_epoch},"
          f" val_auc={best_val_auc:.4f}  [{ckpt_path}]")
    model.load_state_dict(best_state)
    model.to(device)

    test_auc, test_acc, scores, y_true = evaluate(model, test_loader, device)
    print(f"  Test AUC : {test_auc:.4f}")
    print(f"  Test Acc : {test_acc:.4f}")

    np.savez(RES_DIR / f"{args.run_name}.y_preds.npz",
             y_true=y_true, y_score=scores)

    summary = dict(
        run_name=args.run_name,
        test_auc=test_auc, test_acc=test_acc,
        best_val_auc=best_val_auc, best_epoch=best_epoch,
        n_params=n_params,
        k=args.k, hidden=args.hidden, degree=args.degree,
        mode=args.mode, combine=args.combine,
        pair_features=args.pair_features,
        normalize_pair_features=args.normalize_pair_features,
        phi2_layers=args.phi2_layers,
        phi2_hidden=args.phi2_hidden or args.hidden,
        passes=args.passes,
        pass2_dim=args.pass2_dim,
    )
    with open(RES_DIR / f"{args.run_name}.summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[SAVED] {args.run_name}")


if __name__ == "__main__":
    main()
