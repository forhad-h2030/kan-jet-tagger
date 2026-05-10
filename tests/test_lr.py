import numpy as np
from sklearn.linear_model import LogisticRegression

d_tr = np.load("data/topquark_particles_train.npz", allow_pickle=True)
d_val = np.load("data/topquark_particles_val.npz", allow_pickle=True)

X_tr = d_tr["X"].reshape(len(d_tr["y"]), -1)
y_tr = d_tr["y"]

X_val = d_val["X"].reshape(len(d_val["y"]), -1)
y_val = d_val["y"]

clf = LogisticRegression(max_iter=1000)
clf.fit(X_tr, y_tr)
print("Train acc:", clf.score(X_tr, y_tr))
print("Val acc:", clf.score(X_val, y_val))
