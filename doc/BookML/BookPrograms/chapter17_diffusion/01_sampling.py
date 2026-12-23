"""Chapter 17: listing 1, from the section on sampling.

Extracted from doc/BookML/chapter17.tex.
"""

from pathlib import Path
import sys
import autograd.numpy as np

# Run from LectureNotes, BookML or the program directory.
folder = "BookPrograms/chapter17_diffusion"
for root in (Path.cwd(), *Path.cwd().parents):
    for base in (root, root / "BookML"):
        if (base / folder / "diffusion.py").is_file():
            sys.path.insert(0, str(base / folder))
            break
    else:
        continue
    break
from diffusion import eps_net, init_eps_net, linear_schedule

def q_sample(x0, t, abar, eps):
    a = abar[t][:, None]  # index zero denotes the first noisy state
    return np.sqrt(a) * x0 + np.sqrt(1.0 - a) * eps

def loss(P, x0, t, eps, abar, T):
    xt = q_sample(x0, t, abar, eps)
    return np.mean(np.sum((eps - eps_net(P, xt, t, T)) ** 2, axis=1))

T = 200
_, _, abar = linear_schedule(T)
rng = np.random.default_rng(17)
x0 = rng.normal(size=(512, 2))
eps = rng.normal(size=x0.shape)
t = rng.integers(0, T, len(x0))
xt = q_sample(x0, t, abar, eps)
optimal = np.sqrt(1 - abar[t, None]) * xt
print("Initial loss", loss(init_eps_net(), x0, t, eps, abar, T))
print("Gaussian oracle", np.mean(np.sum((eps - optimal)**2, axis=1)))
print("Expected oracle loss", 2 * abar.mean())
