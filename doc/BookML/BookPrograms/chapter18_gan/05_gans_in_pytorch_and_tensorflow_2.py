"""Chapter 18: listing 5, from the section on gans in pytorch and tensorflow.

Extracted from doc/BookML/chapter18.tex.
"""

import numpy as np
from pathlib import Path
import sys
for root in (Path.cwd(), *Path.cwd().parents):
    path = root / "BookML/BookPrograms/chapter18_gan"
    if (path / "gan_torch.py").is_file():
        sys.path.insert(0, str(path))
        break
from gan_torch import make_generator_fc, make_discriminator_fc
import torch
from torch import nn

torch.manual_seed(18)
archive = next(p for root in (Path.cwd(), *Path.cwd().parents)
               for p in (root / "Slides/mnist.npz",
                         root / "BookML/Slides/mnist.npz") if p.is_file())
with np.load(archive) as data:
    images = data["x_train"][:32].reshape(-1, 784)
loader = [(torch.tensor(images).float() / 127.5 - 1, None)]
smooth = 1.0
G, D = make_generator_fc(), make_discriminator_fc()
opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()

for x, _ in loader:                            # x in [-1,1], flattened
    n = x.size(0)

    # --- discriminator: gradient ascent on V, Eq. (18.15) --------------
    z = torch.randn(n, 100)
    x_fake = G(z).detach()                     # no gradient into G here
    u_real, u_fake = D(x), D(x_fake)
    loss_d = (bce(u_real, torch.full_like(u_real, smooth))   # smooth = 1.0 or 0.9
              + bce(u_fake, torch.zeros_like(u_fake)))       # Eq. (18.17)
    opt_d.zero_grad(set_to_none=True)
    loss_d.backward()
    opt_d.step()

    # --- generator: non-saturating loss, Eq. (18.20) ------------------
    z = torch.randn(n, 100)
    loss_g = bce(D(G(z)), torch.ones(n, 1))    # = -log D(G(z))
    opt_g.zero_grad(set_to_none=True)
    loss_g.backward()
    opt_g.step()
    assert torch.isfinite(loss_d + loss_g)
    print("PyTorch losses", loss_d.item(), loss_g.item())
