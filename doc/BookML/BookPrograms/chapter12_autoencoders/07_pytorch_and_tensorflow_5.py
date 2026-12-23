"""Chapter 12: listing 7, from the section on pytorch and tensorflow.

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
archive = os.getenv("MNIST_NPZ", programs / "mnist.npz")
import torch
import torch.nn as nn
torch.manual_seed(4)
with np.load(archive) as data:
    images = torch.from_numpy(data["x_train"]).float() / 255
    test = torch.from_numpy(data["x_test"]).float() / 255
train_loader = torch.utils.data.DataLoader(images, batch_size=128,
                                           shuffle=True)


class Autoencoder(nn.Module):
    """784 -> 256 -> 128 -> 256 -> 784, mirrored widths."""
    def __init__(self, x_dim=784, h_dim=256, z_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(x_dim, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU(),
            nn.Linear(h_dim, z_dim), nn.BatchNorm1d(z_dim), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU(),
            nn.Linear(h_dim, x_dim), nn.Sigmoid(),       # data in [0,1]
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


model = Autoencoder()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

epochs = int(os.getenv("CH12_DENSE_EPOCHS", 100))
for epoch in range(1, epochs + 1):
    model.train()
    total = 0.0
    for data in train_loader:
        inputs = data.view(-1, 784)
        loss = loss_fn(model(inputs), inputs)            # target == input
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += len(inputs) * loss.item()
    if epoch % 10 == 0 or epoch == epochs:
        print(f"epoch {epoch:3d}  train {total/len(images):.6f}")
model.eval()
with torch.no_grad():
    x = test.flatten(1)
    print("test MSE", loss_fn(model(x), x).item())
