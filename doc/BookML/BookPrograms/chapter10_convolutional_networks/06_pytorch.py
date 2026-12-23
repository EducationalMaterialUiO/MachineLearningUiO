"""Chapter 10: listing 6, from the section on pytorch.

Extracted from doc/BookML/chapter10.tex.
"""

import os
from pathlib import Path
import numpy as np

def mnist_arrays():
    here = Path(__file__).parent if "__file__" in globals() else Path.cwd()
    sub = Path("BookPrograms/chapter10_convolutional_networks")
    roots = [here, here / sub, here.parent / "BookML" / sub,
             here / "doc/BookML" / sub]
    path = os.getenv("MNIST_NPZ") or next(
        (r / "mnist.npz" for r in roots if (r / "mnist.npz").exists()), None)
    if path is None:
        raise FileNotFoundError("Set MNIST_NPZ to the local mnist.npz")
    with np.load(path) as data:
        def split(name):
            x = data["x_" + name].astype("float32") / 255
            y = data["y_" + name].astype("int64")
            return (x - 0.1307) / 0.3081, y
        return split("train"), split("test")

epochs = int(os.getenv("CH10_EPOCHS", "5"))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

torch.manual_seed(1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def tensors(x, y):
    return torch.utils.data.TensorDataset(torch.from_numpy(x[:, None]),
                                          torch.from_numpy(y))

train_set, test_set = [tensors(x, y) for x, y in mnist_arrays()]
train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
test_loader  = torch.utils.data.DataLoader(test_set,  batch_size=64)


class CNN(nn.Module):
    """Eq. (10.35) with two conv blocks; 28 -> 14 -> 7 by Eq. (10.17)."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)   # 'same': 28 x 28
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)  # 'same': 14 x 14
        self.pool = nn.MaxPool2d(2, 2)                # halves each time
        self.fc1 = nn.Linear(64 * 7 * 7, 1024)
        self.fc2 = nn.Linear(1024, 10)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))          # (N, 32, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))          # (N, 64,  7,  7)
        x = x.view(-1, 64 * 7 * 7)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)                            # logits, not probabilities


model = CNN().to(device)
criterion = nn.CrossEntropyLoss()      # uses log-softmax internally
optimizer = optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(epochs):
    model.train()
    running = 0.0
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = criterion(model(data), target)
        loss.backward()                # Eqs. (10.29)-(10.33), by autograd
        optimizer.step()
        running += loss.item() * len(target)
    print(f"epoch {epoch+1}: loss {running/len(train_set):.4f}")

model.eval()
correct = total = 0
with torch.no_grad():
    for data, target in test_loader:
        pred = model(data.to(device)).argmax(dim=1)
        correct += (pred == target.to(device)).sum().item()
        total += target.size(0)
print(f"test accuracy {100*correct/total:.2f}%")
