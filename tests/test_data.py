import numpy as np
d = np.load("data/topquark_particles_train.npz", allow_pickle=True)
X = d["X"]
y = d["y"]
for i, name in enumerate(["deta", "dphi", "log_pT", "log_E", "log_pT_rel", "log_E_rel", "dR"]):
    print(f"{name}: Top={X[y==1, :, i].mean():.4f} QCD={X[y==0, :, i].mean():.4f}")
