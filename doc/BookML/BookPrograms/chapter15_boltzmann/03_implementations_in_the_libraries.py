"""Chapter 15: listing 3, from the section on implementations in the libraries.

Extracted from doc/BookML/chapter15.tex.
"""

import torch
import torch.nn as nn


class RBM(nn.Module):
    """Binary RBM trained by minimising a CD surrogate."""

    def __init__(self, M=784, N=256, k=1):
        super().__init__()
        self.W = nn.Parameter(torch.randn(M, N) * 0.01)
        self.a = nn.Parameter(torch.zeros(M))
        self.b = nn.Parameter(torch.zeros(N))
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k

    def free_energy(self, x):                       # Eq. (15.18)
        return -(x @ self.a) - torch.nn.functional.softplus(
            x @ self.W + self.b).sum(1)

    @torch.no_grad()
    def gibbs(self, x):                             # Eq. (15.19)
        ph = torch.sigmoid(x @ self.W + self.b)
        h = torch.bernoulli(ph)
        px = torch.sigmoid(h @ self.W.t() + self.a)
        return torch.bernoulli(px)

    def cd_loss(self, x):
        """A surrogate whose negative gradient gives Eq. (15.23).

        The negative sample is detached so that no gradient flows through the
        sampler: the chain supplies configurations, not a differentiable path.
        """
        v = x
        for _ in range(self.k):
            v = self.gibbs(v)
        return self.free_energy(x).mean() - self.free_energy(v.detach()).mean()


torch.manual_seed(15)
model = RBM(9, 5, k=1)
x = torch.randint(2, (32, 9)).float()
before = model.W.detach().clone()
opt = torch.optim.SGD(model.parameters(), lr=0.01)
opt.zero_grad()
model.cd_loss(x).backward()
opt.step()
assert not torch.equal(model.W, before)
