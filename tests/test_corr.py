import numpy as np

d = np.load("data/topquark_particles_train.npz", allow_pickle=True)
X = d["X"]
y = d["y"]
mask = d["mask"]

print(f"Total events: {len(y)}, Top: {y.sum()}, QCD: {(y==0).sum()}")

# 1. Check if number of particles perfectly separates
n_particles = mask.sum(axis=1)
print(f"n_particles Top: min={n_particles[y==1].min()} max={n_particles[y==1].max()} mean={n_particles[y==1].mean():.1f}")
print(f"n_particles QCD: min={n_particles[y==0].min()} max={n_particles[y==0].max()} mean={n_particles[y==0].mean():.1f}")

# 2. Check if any single feature perfectly separates (min/max overlap)
feature_names = ["deta", "dphi", "log_pT", "log_E", "log_pT_rel", "log_E_rel", "dR"]
for i, name in enumerate(feature_names):
    feat_mean = X[:, :, i].sum(axis=1) / np.clip(n_particles, 1, None)
    top_min, top_max = feat_mean[y==1].min(), feat_mean[y==1].max()
    qcd_min, qcd_max = feat_mean[y==0].min(), feat_mean[y==0].max()
    print(f"{name} mean - Top: [{top_min:.4f}, {top_max:.4f}]  QCD: [{qcd_min:.4f}, {qcd_max:.4f}]")

