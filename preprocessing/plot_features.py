import numpy as np
import matplotlib.pyplot as plt

print("Loading data...")
d = np.load("data/topquark_particles_train.npz")
X = d["X"]
y = d["y"]
mask = d["mask"]

print("Flattening features...")
# Flatten features but keep only valid particles
# X is (N, 100, 7), y is (N,)
# We want to broadcast y to (N, 100) and then flatten
y_expanded = np.broadcast_to(y[:, None], mask.shape)

valid_mask = mask.flatten()
X_flat = X.reshape(-1, 7)[valid_mask]
y_flat = y_expanded.flatten()[valid_mask]

top_X = X_flat[y_flat == 1]
qcd_X = X_flat[y_flat == 0]

# Subsample to speed up plotting if needed, but 1D histograms in matplotlib are fast
# Let's subsample to 1M particles to keep memory and drawing fast
if len(top_X) > 1000000:
    top_X = top_X[np.random.choice(len(top_X), 1000000, replace=False)]
if len(qcd_X) > 1000000:
    qcd_X = qcd_X[np.random.choice(len(qcd_X), 1000000, replace=False)]

feature_names = ["Delta Eta", "Delta Phi", "Log(pT)", "Log(E)", "Log(pT_rel)", "Log(E_rel)", "Delta R"]
ranges = [
    (-0.5, 0.5),   # deta
    (-0.5, 0.5),   # dphi
    (-3, 6),       # log pT
    (-3, 6),       # log E
    (-7, 0),       # log pT rel
    (-7, 0),       # log E rel
    (0, 0.5)       # dR
]

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for i in range(7):
    ax = axes[i]
    ax.hist(top_X[:, i], bins=60, range=ranges[i], alpha=0.5, density=True, label="Top (Signal)", color="blue")
    ax.hist(qcd_X[:, i], bins=60, range=ranges[i], alpha=0.5, density=True, label="QCD (Background)", color="red")
    ax.set_title(feature_names[i], fontsize=14)
    ax.set_ylabel("Normalized Density")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

# Remove the empty 8th subplot
fig.delaxes(axes[7])
plt.tight_layout()
plt.savefig("data/feature_overlay.png", dpi=150)
print("Saved data/feature_overlay.png")
