#!/usr/bin/env python3
"""Eval-only script: load a .best.pt checkpoint and write summary.json + y_preds.npz."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Re-use all definitions from kan_pair.py
from kan_pair import KANPairTagger, evaluate, load_split, RES_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to .best.pt file")
    parser.add_argument("--run-name", default=None,
                        help="Output prefix (default: stem of checkpoint)")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    run_name  = args.run_name or ckpt_path.stem.replace(".best", "")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Loading checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a    = ckpt["args"]   # original argparse namespace dict

    model = KANPairTagger(
        k=a["k"], hidden=a["hidden"], degree=a["degree"],
        mode=a["mode"], combine=a["combine"],
        pair_features=a["pair_features"],
        phi2_layers=a.get("phi2_layers", 1),
        phi2_hidden=a.get("phi2_hidden") or a["hidden"],
        passes=a.get("passes", 1),
        pass2_dim=a.get("pass2_dim", 0),
    ).to(device)

    if ckpt.get("pair_mean") is not None:
        model.set_pair_stats(ckpt["pair_mean"].to(device), ckpt["pair_std"].to(device))
    model.load_state_dict(ckpt["model_state_dict"])

    print(f"  Best epoch  : {ckpt['epoch']}")
    print(f"  Best val AUC: {ckpt['val_auc']:.4f}")
    print("Loading test data...")

    test_loader = DataLoader(load_split("test"), batch_size=512,
                             shuffle=False, num_workers=4, pin_memory=True)

    test_auc, test_acc, scores, y_true = evaluate(model, test_loader, device)
    print(f"  Test AUC : {test_auc:.4f}")
    print(f"  Test Acc : {test_acc:.4f}")

    np.savez(RES_DIR / f"{run_name}.y_preds.npz", y_true=y_true, y_score=scores)

    n_params = sum(p.numel() for p in model.parameters())
    summary = dict(
        run_name=run_name,
        test_auc=test_auc, test_acc=test_acc,
        best_val_auc=ckpt["val_auc"], best_epoch=ckpt["epoch"],
        n_params=n_params,
        **{k: a[k] for k in ("k", "hidden", "degree", "mode", "combine",
                              "pair_features", "normalize_pair_features")},
        phi2_layers=a.get("phi2_layers", 1),
        phi2_hidden=a.get("phi2_hidden") or a["hidden"],
        passes=a.get("passes", 1),
        pass2_dim=a.get("pass2_dim", 0),
    )
    out = RES_DIR / f"{run_name}.summary.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[SAVED] {run_name}  →  {out}")


if __name__ == "__main__":
    main()
