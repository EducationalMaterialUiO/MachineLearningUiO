"""Chapter 8: listing 14, from the section on examples.

Extracted from doc/BookML/chapter8.tex.
"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.2, random_state=42)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

import torch
import torch.nn as nn

torch.manual_seed(11)
model = nn.Sequential(nn.Linear(64, 50),   # Eq. (8.21)
                      nn.ReLU(),           # Eq. (8.23)
                      nn.Linear(50, 10))   # softmax folded into the loss
loss_fn = nn.CrossEntropyLoss()            # Eq. (5.28)
optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)   # Sec. 4.11

Xt = torch.tensor(X_train, dtype=torch.float32)
yt = torch.tensor(y_train, dtype=torch.long)
for epoch in range(100):
    optimiser.zero_grad()
    loss = loss_fn(model(Xt), yt)
    loss.backward()                        # this is Eqs. (8.65)-(8.68)
    optimiser.step()                       # this is Eq. (8.70)
with torch.no_grad():
    logits = model(torch.tensor(X_test, dtype=torch.float32))
    print("test accuracy", np.mean(logits.argmax(1).numpy() == y_test))
