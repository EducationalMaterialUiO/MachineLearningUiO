"""Chapter 11: listing 7, from the section on an lstm on mnist read row by row.

Extracted from doc/BookML/chapter11.tex.
"""

import os
from pathlib import Path
import numpy as np

def row_data():
    here = Path(__file__).parent if "__file__" in globals() else Path.cwd()
    sub = Path("BookPrograms/chapter11_recurrent_networks")
    roots = [here, here / sub, here.parent / "BookML" / sub,
             here / "doc/BookML" / sub]
    path = os.getenv("MNIST_NPZ") or next(
        (r / "mnist.npz" for r in roots if (r / "mnist.npz").exists()), None)
    if path is None:
        raise FileNotFoundError("Set MNIST_NPZ to the local mnist.npz")
    with np.load(path) as data:
        def split(name):
            x = data["x_" + name].astype("float32") / 255
            return x, data["y_" + name].astype("int64")
        return split("train"), split("test")

epochs = int(os.getenv("CH11_EPOCHS", "3"))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train, test = [TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
               for x, y in row_data()]
train_loader = DataLoader(train, batch_size=64, shuffle=True)
test_loader = DataLoader(test, batch_size=64)


class LSTMModel(nn.Module):
    """Eqs. (11.49)-(11.52)."""
    def __init__(self, input_size=28, hidden_size=128, num_classes=10):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.reshape(-1, 28, 28)              # image as a sequence of rows
        out, _ = self.lstm(x)                  # (batch, seq, hidden)
        return self.fc(out[:, -1, :])          # last state -> class scores


model = LSTMModel().to(device)
assert sum(v.numel() for v in model.parameters()) == 82186
# Gate order i, f, g, o. The two bias vectors add.
with torch.no_grad():
    model.lstm.bias_ih_l0[128:256].fill_(1.0)
    model.lstm.bias_hh_l0[128:256].zero_()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(epochs):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

model.eval()
correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        pred = model(images.to(device)).argmax(dim=1)
        correct += (pred == labels.to(device)).sum().item()
print(f"test accuracy {correct / len(test):.4f}")
