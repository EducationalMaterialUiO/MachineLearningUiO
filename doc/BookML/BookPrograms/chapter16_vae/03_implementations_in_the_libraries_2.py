"""Chapter 16: listing 3, from the section on implementations in the libraries.

Extracted from doc/BookML/chapter16.tex.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    def __init__(self, d=784, d_h=16, hidden=256):
        super().__init__()
        self.fc = nn.Linear(d, hidden)
        self.fc_mu = nn.Linear(hidden, d_h)
        self.fc_logvar = nn.Linear(hidden, d_h)
        self.dec = nn.Sequential(nn.Linear(d_h, hidden), nn.ReLU(),
                                 nn.Linear(hidden, d))

    def encode(self, x):                              # Eq. (16.3)
        e = F.relu(self.fc(x))
        return self.fc_mu(e), self.fc_logvar(e)

    def reparameterise(self, mu, logvar):             # Eq. (16.9)
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def forward(self, x):
        mu, logvar = self.encode(x)
        h = self.reparameterise(mu, logvar)
        return self.dec(h), mu, logvar


def negative_elbo(logits, x, mu, logvar):
    """Eq. (16.14), summed over pixels and averaged over the batch."""
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(1)
    kl = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0).sum(1)
    return (rec + kl).mean()


torch.manual_seed(16)
model = VAE()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
xb = torch.randint(2, (32, 784)).float()
before = model.fc.weight.detach().clone()
logits, mu, logvar = model(xb)
loss = negative_elbo(logits, xb, mu, logvar)
opt.zero_grad()
loss.backward()
opt.step()
assert torch.isfinite(loss) and not torch.equal(model.fc.weight, before)

with torch.no_grad():
    probabilities = torch.sigmoid(model.dec(torch.randn(64, 16)))
    samples = torch.bernoulli(probabilities)
