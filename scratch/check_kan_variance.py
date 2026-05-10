import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

# Setup paths
ROOT = Path("/Users/spin/qec-bjet-tagging/topjet-qec")
sys.path.insert(0, str(ROOT / "models"))
from kan_pair import KANPairTagger

def get_neuron_activations(layer, feature_idx, x_range):
    """Returns (n_neurons, n_pts) activations."""
    x_torch = torch.tensor(x_range, dtype=torch.float32).unsqueeze(0) # (1, n_pts)
    with torch.no_grad():
        # Normalized input via tanh (as in the model)
        x_norm = torch.tanh(x_torch)
        
        # Chebyshev basis
        T = [torch.ones_like(x_norm), x_norm]
        for _ in range(2, layer.degree + 1):
            T.append(2 * x_norm * T[-1] - T[-2])
        basis = torch.stack(T, dim=-1) # (1, n_pts, K+1)
        
        # Coefficients: (out_dim, in_dim, K+1)
        # Extract for specific feature_idx: (out_dim, K+1)
        coeffs = layer.coeffs[:, feature_idx, :]
        
        # Polynomial part: (out_dim, n_pts)
        y_poly = torch.einsum('ok,nk->on', coeffs, basis[0])
        
        # Residual part: (out_dim, in_dim) weight
        res_weight = layer.residual.weight[:, feature_idx] # (out_dim,)
        y_res = res_weight.unsqueeze(-1) * torch.nn.functional.silu(x_torch[0])
        
        return (y_poly + y_res).numpy()

def main():
    ckpt_path = ROOT / "results" / "kan_pair_deep_s1.best.pt"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    
    model = KANPairTagger(
        k=16, hidden=256, degree=5, mode="both", 
        pair_features="physics", phi2_layers=2, phi2_hidden=64
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    layer = model.phi2[0] # The 8 -> 64 bottleneck layer
    x_range = np.linspace(-3, 3, 100)
    
    # Check features 0 (DRij) and 7 (DRj)
    features_to_check = [0, 7]
    names = ["Delta R_ij", "Delta R_j"]
    
    plt.figure(figsize=(12, 5))
    
    for i, f_idx in enumerate(features_to_check):
        activations = get_neuron_activations(layer, f_idx, x_range) # (64, 100)
        
        # Standardize each neuron individually for shape comparison
        # (Since overall scale of each neuron might differ)
        norm_activations = []
        for n in range(activations.shape[0]):
            a = activations[n]
            norm_activations.append((a - a.mean()) / (a.std() + 1e-9))
        norm_activations = np.array(norm_activations)
        
        mean_act = np.mean(norm_activations, axis=0)
        std_act = np.std(norm_activations, axis=0)
        
        plt.subplot(1, 2, i+1)
        # Plot 10 random neurons
        indices = np.random.choice(64, 10, replace=False)
        for idx in indices:
            plt.plot(x_range, norm_activations[idx], alpha=0.3, lw=1)
            
        plt.plot(x_range, mean_act, color="black", lw=3, label="Mean Response")
        plt.fill_between(x_range, mean_act - std_act, mean_act + std_act, color="gray", alpha=0.2, label="1-sigma spread")
        
        plt.title(f"Neuron Consistency: {names[i]}")
        plt.xlabel("Input (Standardized)")
        plt.ylabel("Standardized Activation")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
    plt.tight_layout()
    plt.savefig("kan_variance_check.png")
    print("[SUCCESS] Variance check plot saved to kan_variance_check.png")

if __name__ == "__main__":
    main()
