#!/usr/bin/env python3
"""Download the Zenodo Top Quark dataset and build per-particle NPZ files.

Source: Zenodo record 2603256  (Kasieczka et al., Top Quark Tagging Reference Dataset)
  train.h5  1.2 M jets  |  val.h5  400k jets  |  test.h5  400k jets

Output: data/topquark_particles_{train,val,test}.npz
  X             float32 [N, N_PARTICLES, 7]
  mask          bool    [N, N_PARTICLES]        True = active particle
  y             int64   [N]                     1=top, 0=qcd
  feature_names object  [7]

Per-particle features match Table 1 of ParticleNet (arXiv:1902.08570):
  deta, dphi, log_pT, log_E, log_pT_rel, log_E_rel, dR

H5 column order is (E, px, py, pz). Particle 0 is the stored reference jet.
Particles are sorted by pT descending; top --n-particles kept (default 100).

Usage:
  python prepare_data.py                        # full dataset, all splits
  python prepare_data.py --max-events 100000    # 100k per split (quick test)
  python prepare_data.py --splits train         # single split
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np

HERE      = Path(__file__).parent
DATA_DIR  = HERE / "data"
CACHE_DIR = DATA_DIR / "h5_cache"

ZENODO_URLS = {
    "train": "https://zenodo.org/record/2603256/files/train.h5",
    "val":   "https://zenodo.org/record/2603256/files/val.h5",
    "test":  "https://zenodo.org/record/2603256/files/test.h5",
}

FEATURE_NAMES = ["deta", "dphi", "log_pT", "log_E", "log_pT_rel", "log_E_rel", "dR"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-events",  type=int, default=0,
                   help="Cap events per split (0 = all).")
    p.add_argument("--n-particles", type=int, default=100,
                   help="Top-N particles by pT to keep (default 100, same as ParticleNet).")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                   choices=["train", "val", "test"])
    return p.parse_args()


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  [CACHE] {dest.name} already exists, skipping.")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [DOWNLOAD] {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"  [DOWNLOAD] Done ({dest.stat().st_size / 1e6:.0f} MB)")


def load_h5(path: Path, max_events: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns constituents [N,200,4], jet_ref [N,4], labels [N]."""
    import hdf5plugin  # noqa: F401 — registers Blosc codec
    import h5py

    with h5py.File(path, "r") as f:
        rec    = f["table/table"][:max_events] if max_events > 0 else f["table/table"][:]
        # The first 800 columns are exactly E_0..PZ_199 (200 particles * 4).
        # We explicitly slice [:800] to exclude the truthE/PX/PY/PZ columns which leaked the label!
        data   = np.array(rec["values_block_0"][:, :800], dtype=np.float32)
        labels = np.array(rec["values_block_1"][:, 1], dtype=np.int64)

    # Reshape into [N, 200, 4] where the last dim is (E, px, py, pz)
    constituents = data.reshape(len(data), 200, 4)
    
    # Compute the true jet reference 4-momentum by summing all constituents
    jet_ref = constituents.sum(axis=1)
    
    return constituents, jet_ref, labels


def build_features(
    constituents: np.ndarray,
    jet_ref: np.ndarray,
    n_particles: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build per-particle feature matrix matching ParticleNet Table 1."""
    E_c  = constituents[:, :, 0]
    px_c = constituents[:, :, 1]
    py_c = constituents[:, :, 2]
    pz_c = constituents[:, :, 3]

    pT_c  = np.sqrt(px_c**2 + py_c**2)
    phi_c = np.arctan2(py_c, px_c)
    eta_c = np.where(pT_c > 0,
                     np.arcsinh(pz_c / np.clip(pT_c, 1e-6, None)), 0.0)

    E_j   = jet_ref[:, 0];  px_j = jet_ref[:, 1]
    py_j  = jet_ref[:, 2];  pz_j = jet_ref[:, 3]
    pT_j  = np.sqrt(px_j**2 + py_j**2)
    eta_j = np.arcsinh(pz_j / np.clip(pT_j, 1e-6, None))
    phi_j = np.arctan2(py_j, px_j)

    order = np.argsort(-pT_c, axis=1)[:, :n_particles]
    row   = np.arange(len(constituents))[:, None]
    pT    = pT_c[row, order];  eta = eta_c[row, order]
    phi   = phi_c[row, order];  E  = E_c[row, order]

    mask = pT > 0

    deta = eta - eta_j[:, None]
    dphi = (phi - phi_j[:, None] + np.pi) % (2 * np.pi) - np.pi
    dR   = np.sqrt(deta**2 + dphi**2)

    log_pT     = np.log(np.clip(pT, 1e-6, None))
    log_E      = np.log(np.clip(E,  1e-6, None))
    log_pT_rel = np.log(np.clip(pT / np.clip(pT_j[:, None], 1e-6, None), 1e-6, None))
    log_E_rel  = np.log(np.clip(E  / np.clip(E_j[:, None],  1e-6, None), 1e-6, None))

    for arr in (deta, dphi, dR, log_pT, log_E, log_pT_rel, log_E_rel):
        arr[~mask] = 0.0

    X = np.stack([deta, dphi, log_pT, log_E, log_pT_rel, log_E_rel, dR],
                 axis=2).astype(np.float32)
    return X, mask


def main() -> None:
    args = parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        print(f"\n[{split.upper()}]")
        h5 = CACHE_DIR / f"{split}.h5"
        download(ZENODO_URLS[split], h5)

        print(f"  Loading (max_events={args.max_events or 'all'}) ...")
        constituents, jet_ref, labels = load_h5(h5, args.max_events)
        print(f"  {len(labels):,} events  Top={labels.sum():,}  QCD={(labels==0).sum():,}")

        print(f"  Building features ({args.n_particles} particles × 7) ...")
        X, mask = build_features(constituents, jet_ref, args.n_particles)

        out = DATA_DIR / f"topquark_particles_{split}.npz"
        np.savez_compressed(out, X=X, mask=mask, y=labels,
                            feature_names=np.array(FEATURE_NAMES, dtype=object))
        print(f"  Saved -> {out}  shape={X.shape}")


if __name__ == "__main__":
    main()
