import torch
import torch.nn as nn
import numpy as np

d = np.load("data/topquark_particles_train.npz", allow_pickle=True)
X = d["X"]
y = d["y"]
mask = d["mask"]

X_flat = (X * mask[:, :, None]).mean(axis=1)

X_tr = torch.tensor(X_flat[:10000], dtype=torch.float32)
y_tr = torch.tensor(y[:10000], dtype=torch.float32).unsqueeze(1)

X_va = torch.tensor(X_flat[-10000:], dtype=torch.float32)
y_va = torch.tensor(y[-10000:], dtype=torch.float32).unsqueeze(1)

model = nn.Linear(7, 1)
opt = torch.optim.Adam(model.parameters(), lr=0.1)
crit = nn.BCEWithLogitsLoss()

for epoch in range(100):
    opt.zero_grad()
    logits = model(X_tr)
    loss = crit(logits, y_tr)
    loss.backward()
    opt.step()

with torch.no_grad():
    p = (torch.sigmoid(model(X_va)) >= 0.5).float()
    acc = (p == y_va).float().mean().item()
    print("Simple Linear Model Acc:", acc)

