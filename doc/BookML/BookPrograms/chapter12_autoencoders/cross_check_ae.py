"""Compare each library against identical NumPy weights in separate processes.

Run with --backend torch and --backend keras, in either order. See the
chapter figure script for the use of the two error arrays.
"""
import argparse
import numpy as np
import ae


def check(backend):
    widths = [12, 8, 3, 8, 12]
    acts = ["tanh", "tanh", "tanh", "identity"]
    x = np.random.default_rng(0).normal(size=(16, 12))
    params = ae.init_ae(widths, acts, np.random.default_rng(1))
    y, cache = ae.ae_forward(params, x, acts)
    grads = ae.ae_backward(params, cache, y, x, acts)
    if backend == "torch":
        import torch
        xx = torch.from_numpy(x)
        pairs = [(torch.tensor(w.T, requires_grad=True),
                  torch.tensor(b, requires_grad=True)) for w, b in params]
        pred = xx
        for (weight, bias), act in zip(pairs, acts):
            pred = torch.nn.functional.linear(pred, weight, bias)
            if act == "tanh":
                pred = pred.tanh()
        loss = 0.5 * (pred - xx).square().sum(1).mean()
        loss.backward()
        got = [(w.grad.numpy().T, b.grad.numpy()) for w, b in pairs]
        pred, cost = pred.detach().numpy(), loss.item()
    else:
        import tensorflow as tf
        tf.keras.backend.set_floatx("float64")
        net = tf.keras.Sequential([tf.keras.Input(shape=(12,), dtype="float64")] +
              [tf.keras.layers.Dense(k, activation=a if a != "identity" else None)
               for k, a in zip(widths[1:], acts)])
        for layer, pair in zip(net.layers, params):
            layer.set_weights(pair)
        with tf.GradientTape() as tape:
            pred = net(x)
            loss = 0.5 * tf.reduce_mean(tf.reduce_sum((pred - x)**2, axis=1))
        tensors = tape.gradient(loss, net.trainable_weights)
        got = [(w.numpy(), b.numpy()) for w, b in zip(tensors[::2], tensors[1::2])]
        pred, cost = pred.numpy(), loss.numpy()
    np.testing.assert_allclose(y, pred, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ae.cost(y, x), cost, rtol=0, atol=1e-12)
    errors = np.array([[np.max(np.abs(a-b)) for a,b in zip(ref, pair)]
                       for ref, pair in zip(grads, got)])
    np.testing.assert_allclose(errors, 0, atol=1e-12)
    print(backend, "cost", cost, "reconstruction", np.abs(y-pred).max(),
          "gradient", errors.max())
    np.save(f"ae_grad_errors_{backend}.npy", errors.max(axis=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["torch", "keras", "both"], default="both")
    backend = parser.parse_args().backend
    if backend == "both":
        import subprocess
        import sys
        for name in ("torch", "keras"):
            subprocess.run([sys.executable, __file__, "--backend", name], check=True)
    else:
        check(backend)
