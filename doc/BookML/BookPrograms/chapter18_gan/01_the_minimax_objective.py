"""Chapter 18: listing 1, from the section on the minimax objective.

Extracted from doc/BookML/chapter18.tex.
"""

from pathlib import Path
import sys
import autograd.numpy as np
from autograd import grad

folder = Path("BookPrograms/chapter18_gan")
for root in (Path.cwd(), *Path.cwd().parents):
    for base in (root, root / "BookML"):
        if (base / folder / "gan.py").is_file():
            sys.path.insert(0, str(base / folder))
            break
    else:
        continue
    break
from gan import generator, discriminator, critic, init_mlp

def softplus(u):
    """log(1+exp(u)), evaluated without overflow."""
    return np.maximum(u, 0.0) + np.log1p(np.exp(-np.abs(u)))


def value_function(Q, P, x_real, z):
    """V(G,D) = E[log D(x)] + E[log(1 - D(G(z)))],  Eq. (18.4)."""
    u_real = discriminator(Q, x_real)
    u_fake = discriminator(Q, generator(P, z))
    return -np.mean(softplus(-u_real)) - np.mean(softplus(u_fake))
