"""Chapter 8: listing 16, from the section on against chapter ref chap lreg.

Extracted from doc/BookML/chapter8.tex.
"""

import numpy as np
import torch

rng = np.random.default_rng(2718)
L, ntr = 40, 400
S = rng.choice([-1, 1], size=(10000, L))
E = -np.sum(S * np.roll(S, 1, axis=1), axis=1)
idx = rng.permutation(len(S))
Xall = torch.tensor(S[idx], dtype=torch.float64)
yall = torch.tensor(E[idx], dtype=torch.float64)
Xt, yt = Xall[:ntr], yall[:ntr]
torch.manual_seed(11)
g = torch.Generator().manual_seed(12)
model = torch.nn.Sequential(
    torch.nn.Linear(L, 200), torch.nn.ReLU(), torch.nn.Linear(200, 1)
).double()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
lossf = torch.nn.MSELoss()
for ep in range(400):
    perm = torch.randperm(ntr, generator=g)
    for s in range(0, ntr, 40):
        b = perm[s:s + 40]
        opt.zero_grad()
        lossf(model(Xt[b]).squeeze(-1), yt[b]).backward()
        opt.step()
with torch.no_grad():
    residual = model(Xall).squeeze(-1) - yall
    for rows in (slice(0, ntr), slice(ntr, None)):
        target = yall[rows]
        rss = residual[rows].square().sum()
        print(float(1 - rss / (target - target.mean()).square().sum()))
