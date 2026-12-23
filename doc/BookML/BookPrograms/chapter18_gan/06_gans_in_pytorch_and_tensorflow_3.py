"""Chapter 18: listing 6, from the section on gans in pytorch and tensorflow.

Extracted from doc/BookML/chapter18.tex.
"""

import torch

def gradient_penalty(D, x_real, x_fake):
    shape = (len(x_real),) + (1,) * (x_real.dim() - 1)
    eps = x_real.new_empty(shape).uniform_()
    xhat = (eps * x_real + (1 - eps) * x_fake).requires_grad_(True)
    g = torch.autograd.grad(D(xhat).sum(), xhat, create_graph=True)[0]
    return ((g.flatten(1).norm(2, dim=1) - 1.0) ** 2).mean()

linear = torch.nn.Linear(2, 1, bias=False)
with torch.no_grad():
    linear.weight.copy_(torch.tensor([[3., 4.]]))
gp = gradient_penalty(linear, torch.zeros(8, 2), torch.ones(8, 2))
assert torch.allclose(gp, torch.tensor(16.0))
