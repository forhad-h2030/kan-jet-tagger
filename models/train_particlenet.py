#!/usr/bin/env python3
"""Standalone ParticleNet for top quark tagging.

Architecture:
  ParticleNet Sequence Encoder (EdgeConv Dynamic Graph CNNs).

Reference:
  Qu & Gouskos, "ParticleNet: Jet Tagging via Particle Clouds" (arXiv:1902.08570)
  Adapted from hqucms/weaver-core implementation.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

HERE        = Path(__file__).parent
DATA_DIR    = HERE.parent / "data"
RESULTS_DIR = HERE.parent / "results"

# =============================================================================
# ParticleNet Implementation
# =============================================================================

def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    return pairwise_distance.topk(k=k + 1, dim=-1)[1][:, :, 1:]

def get_graph_feature(x, k, idx):
    batch_size, num_dims, num_points = x.size()
    idx_base = torch.arange(0, batch_size, device=x.device).view(-1, 1, 1) * num_points
    idx = (idx + idx_base).view(-1)
    fts = x.transpose(2, 1).reshape(-1, num_dims)
    fts = fts[idx, :].view(batch_size, num_points, k, num_dims).permute(0, 3, 1, 2).contiguous()
    x = x.view(batch_size, num_dims, num_points, 1).repeat(1, 1, 1, k)
    return torch.cat((x, fts - x), dim=1)

class EdgeConvBlock(nn.Module):
    def __init__(self, k, in_feat, out_feats):
        super().__init__()
        self.k = k
        self.convs = nn.ModuleList([nn.Conv2d(2 * in_feat if i == 0 else out_feats[i - 1], out_feats[i], 1, bias=False) for i in range(len(out_feats))])
        self.bns = nn.ModuleList([nn.BatchNorm2d(out_feats[i]) for i in range(len(out_feats))])
        self.acts = nn.ModuleList([nn.ReLU() for _ in range(len(out_feats))])
        self.sc = None if in_feat == out_feats[-1] else nn.Conv1d(in_feat, out_feats[-1], 1, bias=False)
        if self.sc: self.sc_bn = nn.BatchNorm1d(out_feats[-1])
        self.sc_act = nn.ReLU()

    def forward(self, points, features):
        x = get_graph_feature(features, self.k, knn(points, self.k))
        for conv, bn, act in zip(self.convs, self.bns, self.acts):
            x = act(bn(conv(x)))
        fts = x.mean(dim=-1)
        sc = self.sc_bn(self.sc(features)) if self.sc else features
        return self.sc_act(sc + fts)

class ParticleNetEncoder(nn.Module):
    def __init__(self, input_dims, conv_params=[(16, (64, 64, 64)), (16, (128, 128, 128)), (16, (256, 256, 256))]):
        super().__init__()
        self.bn_fts = nn.BatchNorm1d(input_dims)
        self.edge_convs = nn.ModuleList()
        for idx, (k, channels) in enumerate(conv_params):
            self.edge_convs.append(EdgeConvBlock(k, input_dims if idx == 0 else conv_params[idx - 1][1][-1], channels))
        self.embedding_dim = conv_params[-1][1][-1]

    def forward(self, points, features, mask):
        coord_shift = (mask == 0) * 1e9
        fts = self.bn_fts(features) * mask
        for idx, conv in enumerate(self.edge_convs):
            fts = conv((points if idx == 0 else fts) + coord_shift, fts) * mask
        return fts * mask

class ParticleNetClassifier(nn.Module):
    def __init__(self, input_dim: int, rho_hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.encoder = ParticleNetEncoder(input_dims=input_dim)
        self.rho = nn.Sequential(nn.Linear(self.encoder.embedding_dim, rho_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(rho_hidden, 1))

    def _get_pooled(self, x, mask):
        points = x[:, :, :2].transpose(1, 2).contiguous()
        features = x.transpose(1, 2).contiguous()
        m = mask.unsqueeze(1).float()
        fts = self.encoder(points, features, m)
        return fts.mean(dim=-1)

    def forward(self, x, mask): 
        return self.rho(self._get_pooled(x, mask)).squeeze(1)


# =============================================================================
# Training logic
# =============================================================================

class ParticleCloudDataset(Dataset):
    def __init__(self, X, mask, y):
        self.X, self.mask, self.y = torch.tensor(X, dtype=torch.float32), torch.tensor(mask, dtype=torch.bool), torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.mask[idx], self.y[idx]

def roc_auc(y_true, scores):
    if len(np.unique(y_true)) < 2: return 0.5
    order = np.argsort(scores); y, s = y_true[order], scores[order]
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0: return 0.5
    ranks = np.empty(len(y), dtype=np.float64)
    start = 0
    while start < len(y):
        end = start + 1
        while end < len(y) and s[end] == s[start]: end += 1
        ranks[start:end] = 0.5 * (start + end - 1) + 1.0
        start = end
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def train_epoch(model, loader, optimizer, criterion, device, scheduler=None):
    model.train()
    total_loss, correct, count = 0.0, 0, 0
    for X, mask, y in loader:
        X, mask, y = X.to(device), mask.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X, mask)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        total_loss += loss.item() * len(y)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == y).sum().item()
        count += len(y)
    return total_loss / max(count, 1), correct / max(count, 1)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_all, s_all = [], []
    for X, mask, y in loader:
        s_all.append(torch.sigmoid(model(X.to(device), mask.to(device))).cpu().numpy())
        y_all.append(y.numpy())
    y_true, y_score = np.concatenate(y_all), np.concatenate(s_all)
    auc = roc_auc(y_true, y_score)
    acc = (y_true == (y_score >= 0.5)).mean()
    return auc, acc, y_true, y_score

# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw"])
    parser.add_argument("--scheduler", type=str, default="multistep", choices=["multistep", "onecycle"])
    parser.add_argument("--run-name", type=str, default="particlenet_standalone")
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    RESULTS_DIR.mkdir(exist_ok=True)
    
    # Load Data
    print("[LOAD] Reading NPZ files ...")
    splits = {}
    for s in ("train", "val", "test"):
        path = DATA_DIR / f"topquark_particles_{s}.npz"
        if not path.exists():
            print(f"[ERROR] {path} not found. Run:  python prepare_data.py")
            sys.exit(1)
        d = np.load(path)
        splits[s] = (d["X"], d["mask"], d["y"])
    
    loaders = {s: DataLoader(ParticleCloudDataset(*splits[s]), batch_size=args.batch_size, shuffle=(s=="train"), num_workers=0) for s in splits}
    
    # Model
    model = ParticleNetClassifier(input_dim=7, rho_hidden=256, dropout=0.1).to(device)
    
    # Optimizer Selection
    if args.optimizer == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        
    # Scheduler Selection
    if args.scheduler == "onecycle":
        # Official OneCycle: 3e-4 -> 3e-3 -> 3e-4 -> 5e-7 over 20 epochs (8+8+4)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, 
            steps_per_epoch=len(loaders["train"]), 
            epochs=args.epochs,
            pct_start=0.4, # Peak at 8/20 epochs
            div_factor=10, # Start at 1/10th of peak (3e-4)
            final_div_factor=600, # End at ~5e-7 (3e-4 / 600)
            anneal_strategy='linear',
            three_phase=True
        )
    else:
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 20], gamma=0.1)
        
    criterion = nn.BCEWithLogitsLoss()
    
    print(f"[TRAIN] Config: {args.optimizer}, {args.scheduler}, lr={args.lr}, batch={args.batch_size}")
    best_val_auc = 0.0
    for epoch in range(1, args.epochs + 1):
        # Only pass scheduler to train_epoch if it is OneCycleLR (per-batch updates)
        current_scheduler = scheduler if args.scheduler == "onecycle" else None
        train_loss, train_acc = train_epoch(model, loaders["train"], optimizer, criterion, device, scheduler=current_scheduler)
        val_auc, val_acc, y_true, y_score = evaluate(model, loaders["val"], device)
        
        if args.scheduler == "multistep":
            scheduler.step()
        # OneCycle scheduler.step() happens per batch in train_epoch for better results
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), RESULTS_DIR / f"{args.run_name}.pt")
            np.savez(RESULTS_DIR / f"{args.run_name}.y_preds.npz", y_true=y_true, y_score=y_score)
            
        print(f"  epoch {epoch:02d} | train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | val_acc: {val_acc:.4f} | val_auc: {val_auc:.4f} | lr: {optimizer.param_groups[0]['lr']:.2e}")
    
    # Final results on the test set using the best model found
    model.load_state_dict(torch.load(RESULTS_DIR / f"{args.run_name}.pt"))
    test_auc, test_acc, y_te, s_te = evaluate(model, loaders["test"], device)
    
    print("\n" + "=" * 58)
    print(f"[PARTICLENET] Final Test AUC: {test_auc:.4f} | Final Test Acc: {test_acc:.4f}")
    print("=" * 58)
    
    summary = {
        "particlenet_auc": test_auc, 
        "particlenet_acc": test_acc,
        "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    (RESULTS_DIR / f"{args.run_name}.summary.json").write_text(json.dumps(summary, indent=2))
    
    # Save raw predictions for rejection analysis
    np.savez(RESULTS_DIR / f"{args.run_name}.y_preds.npz", y_true=y_te, y_score=s_te)
    
    print(f"\n[SAVED] {RESULTS_DIR / args.run_name}.summary.json")
    print(f"[SAVED] {RESULTS_DIR / args.run_name}.y_preds.npz")

if __name__ == "__main__":
    main()
