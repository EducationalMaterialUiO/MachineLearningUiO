"""Chapter 18: listing 3, from the section on the wasserstein distance.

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
def gradient_penalty(Q, x_real, x_fake, rng):
    """E[(||grad f_w(xhat)||_2 - 1)^2] on the segments between real and fake."""
    eps = rng.uniform(0.0, 1.0, (len(x_real), 1))
    xhat = eps * x_real + (1.0 - eps) * x_fake
    g = grad(lambda x: np.sum(critic(Q, x)))(xhat)
    return np.mean((np.sqrt(np.sum(g ** 2, axis=1) + 1e-12) - 1.0) ** 2)


def critic_loss(Q, P, x_real, z, rng, lam=10.0):
    """L_critic = E_pg[f] - E_pr[f] + lambda * GP,  Eq. (18.29)."""
    x_fake = generator(P, z)
    w = np.mean(critic(Q, x_fake)) - np.mean(critic(Q, x_real))
    return w + lam * gradient_penalty(Q, x_real, x_fake, rng)

updates = grad(critic_loss, 0)(Q, P, x, z, rng)
assert all(np.isfinite(a).all() for pair in updates for a in pair)
print("Gradient penalty", gradient_penalty(Q, x, generator(P, z), rng))
