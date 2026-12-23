"""Chapter 18: listing 2, from the section on one sided label smoothing.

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

def d_loss(Q, P, x_real, z, smooth=1.0):
    """L_D = -V, with one-sided label smoothing s = `smooth`, Eq. (18.17)."""
    u_real = discriminator(Q, x_real)
    u_fake = discriminator(Q, generator(P, z))
    real = smooth * softplus(-u_real) + (1.0 - smooth) * softplus(u_real)
    return np.mean(real) + np.mean(softplus(u_fake))


def g_loss_nonsat(P, Q, z):
    """L_G = -E[log D(G(z))],  the non-saturating loss, Eq. (18.20)."""
    return np.mean(softplus(-discriminator(Q, generator(P, z))))


def g_loss_sat(P, Q, z):
    """L_G = E[log(1 - D(G(z)))],  the original minimax loss, Eq. (18.4)."""
    return -np.mean(softplus(discriminator(Q, generator(P, z))))

rng = np.random.default_rng(18)
P = init_mlp((2, 8, 2), rng)
Q = init_mlp((2, 8, 1), rng)
x = rng.normal(size=(32, 2))
z = rng.normal(size=x.shape)
assert np.isclose(d_loss(Q, P, x, z), -value_function(Q, P, x, z))
print("Generator losses", g_loss_sat(P, Q, z), g_loss_nonsat(P, Q, z))
