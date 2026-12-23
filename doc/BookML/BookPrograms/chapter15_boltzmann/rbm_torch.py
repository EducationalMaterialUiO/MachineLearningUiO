"""Train a binary RBM on MNIST using PyTorch.

Use Eqs. (15.17)--(15.19) for the conditionals, free energy and Gibbs
sweep. Compare CD-1, CD-10 and PCD-1 at equal update counts using the
estimated log pseudo-likelihood and reconstruction error in Table 15.1.
The bias of the likelihood gradient is only measured on small models.

Run ``rbm_tf.py`` for the TensorFlow counterpart.
"""
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

from mnist_data import binary_mnist, log_pseudo_likelihood

out = open("torch.txt", "w", buffering=1)
SEED = 0
EPOCHS = int(os.getenv("CH15_EPOCHS", os.getenv("CH14_EPOCHS", "5")))
M, N, BATCH = 784, 128, 64

Xtr, Xte = map(torch.from_numpy, binary_mnist())
out.write(f"MNIST binarised: {len(Xtr)} train, {len(Xte)} test, "
          f"M = {M} visible, N = {N} hidden, {EPOCHS} epochs\n\n")


def free_energy(W, a, b, X):
    """Eq. (15.18), with the hidden units summed out exactly."""
    return -(X @ a) - torch.nn.functional.softplus(X @ W + b).sum(-1)


def gibbs(W, a, b, V, k, g):
    """k sweeps of block Gibbs, Eq. (15.19)."""
    for _ in range(k):
        ph = torch.sigmoid(V @ W + b)
        H = torch.bernoulli(ph, generator=g)
        pv = torch.sigmoid(H @ W.T + a)
        V = torch.bernoulli(pv, generator=g)
    return V


def train(mode, k, gamma=0.05, momentum=0.5):
    """`mode` is "cd" for CD-k started at the data, "pcd" for a persistent chain."""
    g = torch.Generator().manual_seed(SEED)
    W = 0.01 * torch.randn(M, N, generator=g)
    a = torch.zeros(M)
    b = torch.zeros(N)
    vW = torch.zeros_like(W)
    va = torch.zeros_like(a)
    vb = torch.zeros_like(b)
    chain = torch.bernoulli(0.5 * torch.ones(BATCH, M), generator=g)
    hist, t0 = [], time.time()
    for ep in range(1, EPOCHS + 1):
        perm = np.random.default_rng(SEED + ep).permutation(len(Xtr))
        for i in range(0, len(Xtr) - BATCH + 1, BATCH):
            X = Xtr[perm[i:i + BATCH]]
            ph_pos = torch.sigmoid(X @ W + b)                # positive phase
            start = X if mode == "cd" else chain
            V = gibbs(W, a, b, start, k, g)                  # negative phase
            if mode == "pcd":
                chain = V
            ph_neg = torch.sigmoid(V @ W + b)
            dW = X.T @ ph_pos / len(X) - V.T @ ph_neg / len(V)
            da = X.mean(0) - V.mean(0)
            db = ph_pos.mean(0) - ph_neg.mean(0)
            vW = momentum * vW + gamma * dW                    # Eq. (15.23)
            va = momentum * va + gamma * da
            vb = momentum * vb + gamma * db
            W, a, b = W + vW, a + va, b + vb
        pl = log_pseudo_likelihood(W.numpy(), a.numpy(), b.numpy(),
                                   Xte[:2000].numpy())
        rec = float(((torch.sigmoid(torch.sigmoid(Xte[:2000] @ W + b) @ W.T + a)
                      - Xte[:2000]) ** 2).mean())
        hist.append((ep, pl, rec, time.time() - t0))
        out.write(f"  {mode}-{k:<2d} epoch {ep}: log pseudo-likelihood {pl:9.2f}   "
                  f"reconstruction mse {rec:.5f}   ({hist[-1][3]:.0f}s)\n")
    return np.array(hist), (W, a, b)


out.write("=== the three training signals of Section 15.5, on real data ===\n")
runs = {}
for name, mode, k in [("CD-1", "cd", 1), ("CD-10", "cd", 10),
                      ("PCD-1", "pcd", 1)]:
    h, params = train(mode, k)
    runs[name] = h
    if name == "PCD-1":
        Wp, ap, bp = params
    out.write("\n")

out.write("  signal   final log pseudo-likelihood   final reconstruction mse"
          "   seconds/epoch\n")
for name, h in runs.items():
    out.write(f"  {name:7s} {h[-1,1]:23.2f}   {h[-1,2]:24.5f}"
              f"   {h[-1,3]/EPOCHS:13.0f}\n")
out.write("  log pseudo-likelihood is per image and needs no partition function;\n"
          "  larger is better and the scale is set by the 784 pixels\n\n")
for name, h in runs.items():
    np.save(f"hist_{name.replace('-','').lower()}.npy", h)

# ---------------------------------------------------------------------------
# Filters and binary samples from the PCD-1 run
# ---------------------------------------------------------------------------
out.write("=== samples from the trained machine ===\n")
g = torch.Generator().manual_seed(5)
V = torch.bernoulli(0.5 * torch.ones(8, M), generator=g)
snapshots = []
for s in range(1, 1001):
    V = gibbs(Wp, ap, bp, V, 1, g)
    if s in (1, 10, 100, 1000):
        snapshots.append(V.numpy())
        out.write(f"  after {s:5d} Gibbs sweeps: mean free energy "
                  f"{float(free_energy(Wp, ap, bp, V).mean()):9.2f}\n")
np.save("samples.npy", np.array(snapshots))
np.save("filters.npy", Wp[:, :64].T.numpy())
out.close()
print(open("torch.txt").read())
