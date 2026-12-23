"""Chapter 12: listing 2, from the section on our own.

Extracted from doc/BookML/chapter12.tex.
"""

from pathlib import Path
import os
import numpy as np

here = Path(globals().get("__file__", ".")).resolve()
roots = [here, *here.parents, Path.cwd(), *Path.cwd().parents]
folder = "chapter12_autoencoders"
paths = [r / sub for r in roots for sub in
         (".", "BookPrograms/" + folder, "BookML/BookPrograms/" + folder)]
programs = next(r for r in paths if (r / "ae.py").is_file())
import sys
sys.path.insert(0, str(programs))
from ae import init_ae, train_ae, encode, ae_forward as reconstruct

def helix(n, seed):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 1, n)
    a = 3*np.pi*t
    return np.c_[np.cos(a), np.sin(a), 2*t] + 0.03*rng.normal(size=(n, 3))

X, Xte = helix(800, 0), helix(400, 7)
mu = X.mean(axis=0)
X, Xte = X - mu, Xte - mu
acts = ["tanh", "tanh", "tanh", "identity"]
P = init_ae([3, 16, 1, 16, 3], acts, np.random.default_rng(0))
P, hist = train_ae(P, X, acts, n_epoch=600, batch=32, gamma=5e-3)
Z = encode(P, X, acts, layer=2)
err = reconstruct(P, Xte, acts)[0] - Xte
print("Test squared distance", np.mean(np.sum(err**2, axis=1)))
