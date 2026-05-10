# KAN-Pair: Pairwise Kolmogorov-Arnold Networks for Top Quark Jet Tagging

A permutation-invariant top quark jet tagger built with Chebyshev KANs.
The model combines a per-particle KAN encoder (Φ₁) with a pairwise KAN encoder (Φ₂)
operating on physics-motivated two-particle observables on a fixed k-NN graph.

**Forhad Hossain — University of Virginia**

## Results

| Model | AUC |
|---|---|
| KAN-PFN (deep-sets baseline) | 0.9810 |
| KAN-Pair S₁ only | 0.9497 |
| KAN-Pair S₂ only | 0.9703 |
| **KAN-Pair S₁+S₂ (5-seed ensemble)** | **0.9821 ± 0.0001** |
| KAN-Pair v2 (+log zᵢ/zⱼ, 2-pass) | 0.9831 ± 0.0001 |
| ParticleNet | 0.9858 |

## How it works

A jet is a cloud of particles. KAN-Pair processes it in two parallel streams.

**1. Build pairwise physics variables** (`models/kan_pair.py`, `build_edge_features_physics`)

For each particle pair (i, j) connected by a fixed k-NN graph (k=16 in η-φ space),
eight physics observables are computed:

```python
DRij     = sqrt(Δη² + Δφ²)          # angular separation
log(DRij)                             # log scale
log(zᵢ), log(zⱼ)                    # log pT fractions
log(zᵢzⱼ)                           # log product of pT fractions
EC₂ = log(zᵢzⱼ ΔRᵢⱼ²)              # two-point energy correlation
DRᵢ, DRⱼ                            # each particle's distance from jet axis
```

These are standardized to zero mean and unit variance (training-set statistics)
before entering the network — essential because log pT-fraction features like
EC₂ have means around −13, which saturates the tanh map used by Chebyshev KANs.

**2. Encode with Chebyshev KAN** (`ChebyKANLayer.forward`)

Each pair feature vector passes through a ChebyKAN layer. Unlike an MLP neuron
which applies a fixed nonlinearity, each input–output edge learns its own
polynomial activation by optimizing Chebyshev coefficients:

```python
xn    = tanh(x)                         # map input to [-1, 1]
T     = [1, xn, 2xn·T[-1] - T[-2], …]  # Chebyshev basis up to degree K
y     = einsum('...id, oid -> ...o', stack(T), self.coeffs)  # learned combination
out   = y + W · SiLU(x)                 # + residual linear path
```

`self.coeffs` (shape: `out × in × (K+1)`) are the trainable polynomial
coefficients, optimized end-to-end by AdamW. The residual SiLU path keeps
gradients flowing even before the polynomial branch has converged.

**3. Pool and classify**

```
Φ₁(xᵢ) averaged over all particles   →  S₁ ∈ ℝ²⁵⁶   (single-particle stream)
Φ₂(êᵢⱼ) averaged over all edges      →  S₂ ∈ ℝ²⁵⁶   (pairwise stream)

[S₁ ; S₂] → ChebyKAN → Linear → score ∈ (0,1)
```

The final score is trained with binary cross-entropy (top quark = 1, QCD = 0).
The learned Chebyshev activations on each edge can be plotted and compared
against known jet-substructure observables, providing a direct window into
what the network has learned.

## Repository structure

```
models/
  kan_pair.py            # KAN-Pair model and training
  kan_pfn.py             # KAN-PFN baseline
  train_particlenet.py   # ParticleNet baseline

preprocessing/
  prepare_data.py        # Convert raw HDF5 → npz

evaluation/
  plot_roc_comparison.py              # ROC curves
  plot_likelihood_ratio.py            # Φ₁ activations vs LLR
  plot_pairwise_likelihood_ratio.py   # Φ₂ activations vs LLR
  plot_pair_normalization.py          # Normalization ablation
  plot_kan_pair_ablation.py           # S1 / S2 / S1+S2 ablation
  permutation_importance_combined.py  # Feature importance
  ensemble_stats.py                   # AUC mean/std across seeds
  evaluate_rejection.py               # Background rejection table

scripts/                 # Slurm scripts for Rivanna HPC
```

## Setup

```
python >= 3.9
torch >= 2.0
numpy, scipy, matplotlib, scikit-learn, h5py
```

On Rivanna: `bash scripts/setup_packages.sh`

## Dataset

Download the [Top Quark Tagging Reference Dataset](https://zenodo.org/record/2603256)
(Kasieczka et al., 2019) and place the HDF5 files in `data/`, then run:

```bash
python preprocessing/prepare_data.py
```

This produces `data/topquark_particles_{train,val,test}.npz`.

## Training

```bash
# KAN-Pair main model (repeat for --seed 1 through 5)
python models/kan_pair.py \
    --mode both --normalize-pair-features \
    --hidden 256 --degree 5 \
    --phi2-layers 2 --phi2-hidden 64 \
    --epochs 200 --seed 1

# KAN-PFN baseline
python models/kan_pfn.py --hidden 256 --degree 7 --epochs 100

# ParticleNet baseline
python models/train_particlenet.py
```

On Rivanna, use `scripts/sbatch_kan_pair_deep_ensemble.sh` to launch all 5 seeds at once.

## Evaluation

```bash
# ROC curves
python evaluation/plot_roc_comparison.py

# Activation diagnostics
python evaluation/plot_likelihood_ratio.py --model results/kan_jet_opt.pt
python evaluation/plot_pairwise_likelihood_ratio.py --model results/kan_pair_deep_s1.best.pt

# Feature importance
python evaluation/permutation_importance_combined.py --n-jets 100000

# Ablation
python evaluation/plot_kan_pair_ablation.py
```
