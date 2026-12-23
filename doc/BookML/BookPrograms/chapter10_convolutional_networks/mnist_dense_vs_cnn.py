"""Convolutional against dense networks on the full MNIST set, Section 10.cnnvsdense.

Eight runs, all on the sixty thousand training images and evaluated on the
ten thousand test images, all with the same seed (1) and, where the optimiser
is Adam, the same learning rate 1e-3 and batches of 64:

  numpy  mlp   784-100-10 ReLU/softmax, plain SGD (gamma 0.1, batches of 100)
  torch  mlp   the same architecture, Adam
  keras  mlp   the same architecture, Adam
  torch  cnn   the network of the chapter's listings (two conv blocks, dense 1024)
  keras  cnn   the same
  torch  gap   the same trunk with global average pooling in place of the dense head
  keras  gap   the same
  numpy  cnn   the chapter's own NumPy network, cnn.py, with K1 = 8 and K2 = 16
               filters (9098 parameters), three epochs

PyTorch and TensorFlow are imported in separate processes: run with no
argument and the script launches itself three times (numpy, torch, keras),
writes dense_vs_cnn_<part>.npz for each, merges them into dense_vs_cnn.npz
and prints the table of Section 10.cnnvsdense to dense_vs_cnn.txt.  The
figure is drawn by BookFigures/ch10_filters_figures.py from the .npz.
"""
import os
import subprocess
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mnist_data import load_mnist          # noqa: E402

SEED, EPOCHS, BATCH, LR = 1, int(os.environ.get("CH10_EPOCHS", 5)), 64, 1e-3


def arrays():
    """MNIST as (N, 1, 28, 28) arrays, standardised with mean 0.1307 and std 0.3081."""
    (xtr, ytr), (xte, yte) = load_mnist(normalise="standard")
    return xtr[:, None], ytr, xte[:, None], yte


# ------------------------------------------------------------------ NumPy
def numpy_mlp(epochs=EPOCHS, hidden=100, gamma=0.1, batch=100, seed=SEED):
    """A 784-100-10 network with ReLU and softmax, trained by plain SGD on the
    cross-entropy: the network of Chapter 8, in thirty lines."""
    import cnn
    Xtr, ytr, Xte, yte = arrays()
    Xf, Xef = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
    Ytr = np.eye(10)[ytr]
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2 / 784), (784, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, 10)); b2 = np.zeros(10)
    hist, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(Xf)); tot = 0.0
        for s in range(0, len(order), batch):
            i = order[s:s + batch]; xb, yb = Xf[i], Ytr[i]; n = len(i)
            Z1 = xb @ W1 + b1; A1 = cnn.relu(Z1)
            pr = cnn.softmax(A1 @ W2 + b2)
            tot += cnn.cross_entropy(pr, yb) * n
            d2 = (pr - yb) / n
            gW2, gb2 = A1.T @ d2, d2.sum(0)
            d1 = (d2 @ W2.T) * cnn.relu_prime(Z1)
            gW1, gb1 = xb.T @ d1, d1.sum(0)
            W1 -= gamma * gW1; b1 -= gamma * gb1; W2 -= gamma * gW2; b2 -= gamma * gb2
        pr = cnn.softmax(cnn.relu(Xef @ W1 + b1) @ W2 + b2)
        acc = float((pr.argmax(1) == yte).mean())
        hist.append((ep, tot / len(Xf), acc, time.time() - t0))
        print(f"  numpy mlp epoch {ep}: loss {tot/len(Xf):.4f}  test accuracy {acc:.4f}  ({time.time()-t0:.0f} s)", flush=True)
    return {"history": np.array(hist), "n_params": W1.size + b1.size + W2.size + b2.size,
            "pred": pr.argmax(1)}


def numpy_cnn(epochs=3, K1=8, K2=16, batch=32, gamma=3e-3, seed=SEED):
    """cnn.py -- the network of Eq. (10.arch) with K1 and K2 filters -- on all of MNIST."""
    import cnn
    Xtr, ytr, Xte, yte = arrays()
    p = cnn.init_cnn(K1=K1, K2=K2, flat=K2 * 7 * 7, rng=np.random.default_rng(seed))
    t0 = time.time()
    p, hist = cnn.train(p, Xtr, np.eye(10)[ytr], Xte, yte, epochs=epochs, batch=batch,
                        gamma=gamma, rng=np.random.default_rng(seed), verbose=True)
    hist = np.array([(ep, loss, acc, (time.time() - t0) * ep / epochs) for ep, loss, acc in hist])
    probs = np.concatenate([cnn.forward(p, Xte[i:i + 1000])[0] for i in range(0, len(Xte), 1000)])
    return {"history": hist, "n_params": cnn.n_params(p), "pred": probs.argmax(1),
            "filters": p["W1"][:, 0].copy()}


# ------------------------------------------------------------------ PyTorch
def torch_model(kind):
    import torch.nn as nn
    if kind == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 100), nn.ReLU(), nn.Linear(100, 10))
    trunk = [nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),      # (N,32,14,14)
             nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2)]     # (N,64, 7, 7)
    if kind == "cnn":
        head = [nn.Flatten(), nn.Linear(64 * 7 * 7, 1024), nn.ReLU(), nn.Dropout(0.5), nn.Linear(1024, 10)]
    else:
        head = [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10)]
    return nn.Sequential(*(trunk + head))


def torch_run(kind, epochs=EPOCHS, batch=BATCH, lr=LR, seed=SEED):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    Xtr, ytr, Xte, yte = arrays()
    Xtr, Ytr = torch.tensor(Xtr), torch.tensor(ytr)
    Xte, Yte = torch.tensor(Xte), torch.tensor(yte)
    net = torch_model(kind)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()                      # softmax inside: the net ends with logits
    hist, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        net.train()                                    # dropout on
        perm = torch.randperm(len(Xtr)); run_loss, nb = 0.0, 0
        for i in range(0, len(Xtr) - batch + 1, batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            loss = lossf(net(Xtr[idx]), Ytr[idx])
            loss.backward()                            # Eqs. (10.dconvW)-(10.dmaxpool), by autograd
            opt.step()
            run_loss += loss.item(); nb += 1
        net.eval()                                     # dropout off
        with torch.no_grad():
            pred = torch.cat([net(Xte[i:i + 1000]).argmax(1) for i in range(0, len(Xte), 1000)])
            acc = (pred == Yte).double().mean().item()
        hist.append((ep, run_loss / nb, acc, time.time() - t0))
        print(f"  torch {kind} epoch {ep}: loss {run_loss/nb:.4f}  test accuracy {acc:.4f}  ({time.time()-t0:.0f} s)", flush=True)
    out = {"history": np.array(hist), "n_params": sum(q.numel() for q in net.parameters()),
           "pred": pred.numpy()}
    if kind != "mlp":
        out["filters"] = net[0].weight.detach().numpy()[:, 0].copy()
    return out


# ------------------------------------------------------------------ Keras
def keras_model(kind):
    from tensorflow import keras
    from tensorflow.keras import layers
    if kind == "mlp":
        return keras.Sequential([keras.Input(shape=(28, 28, 1)), layers.Flatten(),
                                 layers.Dense(100, activation="relu"), layers.Dense(10)])
    trunk = [keras.Input(shape=(28, 28, 1)),
             layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D((2, 2)),
             layers.Conv2D(64, 3, padding="same", activation="relu"), layers.MaxPooling2D((2, 2))]
    if kind == "cnn":
        head = [layers.Flatten(), layers.Dense(1024, activation="relu"), layers.Dropout(0.5), layers.Dense(10)]
    else:
        head = [layers.GlobalAveragePooling2D(), layers.Dense(10)]
    return keras.Sequential(trunk + head)


def keras_run(kind, epochs=EPOCHS, batch=BATCH, lr=LR, seed=SEED):
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
    Xtr, ytr, Xte, yte = arrays()
    Xtr, Xte = Xtr.transpose(0, 2, 3, 1), Xte.transpose(0, 2, 3, 1)    # channels last
    m = keras_model(kind)
    m.compile(optimizer=keras.optimizers.Adam(lr),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    hist, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        h = m.fit(Xtr, ytr, epochs=1, batch_size=batch, verbose=0)
        _, acc = m.evaluate(Xte, yte, verbose=0)
        hist.append((ep, h.history["loss"][0], acc, time.time() - t0))
        print(f"  keras {kind} epoch {ep}: loss {hist[-1][1]:.4f}  test accuracy {acc:.4f}  ({time.time()-t0:.0f} s)", flush=True)
    return {"history": np.array(hist), "n_params": int(sum(np.prod(w.shape) for w in m.trainable_weights)),
            "pred": m.predict(Xte, verbose=0).argmax(1)}


# ------------------------------------------------------------------ driver
PARTS = {"numpy": lambda: {"numpy mlp": numpy_mlp(), "numpy cnn": numpy_cnn()},
         "torch": lambda: {f"torch {k}": torch_run(k) for k in ("mlp", "cnn", "gap")},
         "keras": lambda: {f"keras {k}": keras_run(k) for k in ("mlp", "cnn", "gap")}}
ORDER = ["numpy mlp", "torch mlp", "keras mlp", "torch cnn", "keras cnn",
         "torch gap", "keras gap", "numpy cnn"]
LABEL = {"numpy mlp": "NumPy   dense 784-100-10, SGD", "torch mlp": "PyTorch dense 784-100-10, Adam",
         "keras mlp": "Keras   dense 784-100-10, Adam", "torch cnn": "PyTorch CNN of the listings",
         "keras cnn": "Keras   CNN of the listings", "torch gap": "PyTorch CNN, global average pooling",
         "keras gap": "Keras   CNN, global average pooling", "numpy cnn": "NumPy   CNN K=8,16 (3 epochs)"}

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in PARTS:
        res = PARTS[sys.argv[1]]()
        flat = {}
        for name, r in res.items():
            for k, v in r.items():
                flat[f"{name}/{k}"] = v
        np.savez(os.path.join(HERE, f"dense_vs_cnn_{sys.argv[1]}.npz"), **flat)
        sys.exit(0)
    for part in ("numpy", "torch", "keras"):
        print(f"=== {part} ===", flush=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), part], check=True)
    merged = {}
    for part in ("numpy", "torch", "keras"):
        d = np.load(os.path.join(HERE, f"dense_vs_cnn_{part}.npz"))
        merged.update({k: d[k] for k in d.files})
    np.savez(os.path.join(HERE, "dense_vs_cnn.npz"), **merged)
    (_, _), (_, yte) = load_mnist()
    with open(os.path.join(HERE, "dense_vs_cnn.txt"), "w") as f:
        f.write(f"MNIST, 60000 training / 10000 test images, seed {SEED}; {EPOCHS} epochs unless stated\n")
        f.write(f"{'code / model':40s} {'parameters':>10s} {'test acc.':>9s} {'errors':>6s} {'s/epoch':>7s}\n")
        for name in ORDER:
            h = merged[f"{name}/history"]; n = int(merged[f"{name}/n_params"])
            err = int((merged[f"{name}/pred"] != yte).sum())
            f.write(f"{LABEL[name]:40s} {n:10d} {h[-1, 2]:9.4f} {err:6d} {h[-1, 3]/len(h):7.0f}\n")
    print(open(os.path.join(HERE, "dense_vs_cnn.txt")).read())
