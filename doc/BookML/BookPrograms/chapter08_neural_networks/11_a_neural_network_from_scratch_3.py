"""Chapter 8: listing 11, from the section on a neural network from scratch.

Extracted from doc/BookML/chapter8.tex.
"""

import numpy as np


def sigmoid(z):
    """Numerically stable logistic function, Eq. (8.22)."""
    out = np.empty_like(z, dtype=float)
    p, n = z >= 0, z < 0
    out[p] = 1.0 / (1.0 + np.exp(-z[p]))
    e = np.exp(z[n]); out[n] = e / (1.0 + e)
    return out

def sigmoid_prime(z):  s = sigmoid(z); return s * (1 - s)
def relu(z):           return np.maximum(0.0, z)            # Eq. (8.23)
def relu_prime(z):     return (z > 0).astype(float)
def leaky_relu(z, a=0.01):        return np.where(z > 0, z, a * z)
def leaky_relu_prime(z, a=0.01):  return np.where(z > 0, 1.0, a)
def elu(z, a=1.0):                                          # Eq. (8.25)
    return np.where(z > 0, z, a * (np.exp(np.minimum(z, 0)) - 1))
def elu_prime(z, a=1.0):
    return np.where(z > 0, 1.0, a * np.exp(np.minimum(z, 0)))
def tanh_(z):          return np.tanh(z)
def tanh_prime(z):     return 1 - np.tanh(z)**2
def identity(z):       return z
def identity_prime(z): return np.ones_like(z)

def softplus(z):       return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)
def softplus_prime(z): return sigmoid(z)

def gelu(z):
    """Exact GELU, Eq. (8.26); erf comes from scipy."""
    from scipy.special import erf
    return z * 0.5 * (1.0 + erf(z / np.sqrt(2.0)))

def gelu_prime(z):
    from scipy.special import erf
    Phi = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    phi = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)      # the normal density
    return Phi + z * phi                                   # d/dz [z Phi(z)]

def gelu_tanh(z):
    """The tanh approximation of Eq. (8.27)."""
    return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))

def swish(z):          return z * sigmoid(z)               # Eq. (8.28)
def swish_prime(z):
    s = sigmoid(z); return s + z * s * (1 - s)

def mish(z):                                               # Eq. (8.29)
    sp = np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)
    return z * np.tanh(sp)

def mish_prime(z, h=1e-6):
    return (mish(z + h) - mish(z - h)) / (2 * h)           # numerical is adequate

def softmax(z):
    """Eq. (8.75), with the shift of Eq. (5.30)."""
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

ACT = {"sigmoid": (sigmoid, sigmoid_prime), "relu": (relu, relu_prime),
       "leaky_relu": (leaky_relu, leaky_relu_prime), "elu": (elu, elu_prime),
       "tanh": (tanh_, tanh_prime), "identity": (identity, identity_prime),
       "softplus": (softplus, softplus_prime), "gelu": (gelu, gelu_prime),
       "swish": (swish, swish_prime), "mish": (mish, mish_prime)}

class NeuralNetwork:
    """Fully connected feed-forward network trained by backpropagation.

    layer_sizes : e.g. [64, 50, 10] for 64 inputs, one hidden layer of 50
                  units and 10 outputs.
    task        : "classification" (softmax + cross entropy) or
                  "regression" (linear output + half-squared error).
    """

    def __init__(self, layer_sizes, hidden_activation="sigmoid",
                 task="classification", gamma=0.1, lmbd=0.0, epochs=100,
                 batch_size=32, rng=None):
        self.sizes, self.task = layer_sizes, task
        self.f, self.fp = ACT[hidden_activation]
        self.gamma, self.lmbd = gamma, lmbd
        self.epochs, self.batch = epochs, batch_size
        self.rng = np.random.default_rng(0) if rng is None else rng
        self._init_parameters(hidden_activation)

    def _init_parameters(self, act):
        """Fan-in scaling or He (8.74) initialisation, by activation."""
        self.W, self.b = [], []
        for i in range(len(self.sizes) - 1):
            nin, nout = self.sizes[i], self.sizes[i + 1]
            s = np.sqrt(2.0 / nin) if act in ("relu", "leaky_relu", "elu") \
                else np.sqrt(1.0 / nin)
            self.W.append(self.rng.normal(0, s, (nin, nout)))
            self.b.append(np.zeros(nout) + 0.01)

    def _forward(self, X):
        """Eq. (8.21); keeps every z and a for the backward pass."""
        a, z = [X], []
        for l in range(len(self.W)):
            zl = a[-1] @ self.W[l] + self.b[l]
            z.append(zl)
            if l == len(self.W) - 1:
                a.append(softmax(zl) if self.task == "classification" else zl)
            else:
                a.append(self.f(zl))
        return a, z

    def _backward(self, X, Y):
        """The four equations (8.65)-(8.68)."""
        n = X.shape[0]
        a, z = self._forward(X)

        # With softmax + cross entropy, and with a linear output under the
        # half-squared error, the output error is the same expression:
        delta = (a[-1] - Y) / n                       # Eq. (8.69)

        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for l in range(len(self.W) - 1, -1, -1):
            gW[l] = a[l].T @ delta + self.lmbd * self.W[l]   # Eq. (8.68)
            gb[l] = np.sum(delta, axis=0)                    # Eq. (8.67)
            if l > 0:
                delta = (delta @ self.W[l].T) * self.fp(z[l - 1])  # Eq. (8.66)
        return gW, gb

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if self.task == "classification":
            self.classes_ = np.unique(y)
            idx = {c: i for i, c in enumerate(self.classes_)}
            Y = np.zeros((len(y), len(self.classes_)))        # one-hot
            Y[np.arange(len(y)), [idx[c] for c in y]] = 1
        else:
            Y = np.asarray(y, dtype=float).reshape(-1, 1)

        if Y.shape[1] != self.sizes[-1]:
            raise ValueError("Output width must match the target width")
        n = X.shape[0]
        self.loss_ = []
        for _ in range(self.epochs):
            order = self.rng.permutation(n)                   # shuffle, Sec. 4.15
            for s in range(0, n, self.batch):
                b = order[s:s + self.batch]
                gW, gb = self._backward(X[b], Y[b])
                for l in range(len(self.W)):                  # Eq. (8.70)
                    self.W[l] -= self.gamma * gW[l]
                    self.b[l] -= self.gamma * gb[l]
            self.loss_.append(self.cost(X, Y))
        return self

    def cost(self, X, Y):
        a, z = self._forward(X)
        penalty = 0.5 * self.lmbd * sum(np.sum(W**2) for W in self.W)
        if self.task == "classification":
            u = z[-1] - z[-1].max(axis=1, keepdims=True)
            logp = u - np.log(np.exp(u).sum(axis=1, keepdims=True))
            return float(-np.mean(np.sum(Y * logp, axis=1)) + penalty)
        return float(0.5 * np.mean((a[-1] - Y)**2) + penalty)

    def predict_proba(self, X):
        return self._forward(np.asarray(X, dtype=float))[0][-1]

    def predict(self, X):
        o = self.predict_proba(X)
        return (self.classes_[np.argmax(o, axis=1)]
                if self.task == "classification" else o.ravel())

def gradient_check(net, X, Y, h=1e-6, n_samples=15):
    """Compare backpropagation with the central difference (4.102)."""
    rng = np.random.default_rng(0)
    gW, gb = net._backward(X, Y)
    worst = 0.0
    for params, grads in ((net.W, gW), (net.b, gb)):
        for param, grad in zip(params, grads):
            for _ in range(n_samples):
                idx = tuple(rng.integers(k) for k in param.shape)
                old = param[idx]
                try:
                    param[idx] = old + h
                    plus = net.cost(X, Y)
                    param[idx] = old - h
                    minus = net.cost(X, Y)
                finally:
                    param[idx] = old
                num = (plus - minus) / (2*h)
                scale = max(1.0, abs(num), abs(grad[idx]))
                worst = max(worst, abs(num - grad[idx]) / scale)
    return worst

rng = np.random.default_rng(23)
X = rng.normal(size=(8, 3))
for task, Y in [("classification", np.eye(3)[np.arange(8) % 3]),
                ("regression", rng.normal(size=(8, 1)))]:
    for act in ACT:
        net = NeuralNetwork([3, 5, 4, Y.shape[1]], act, task, lmbd=0.01)
        err = gradient_check(net, X, Y)
        assert err < 1e-6, (task, act, err)

# Return to the three gates, now with learned sigmoid features.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)

for name, y in [("XOR", [0, 1, 1, 0]), ("OR", [0, 1, 1, 1]), ("AND", [0, 0, 0, 1])]:
    y = np.array(y)
    net = NeuralNetwork([2, 2, 2], "sigmoid", "classification",
                        gamma=1.0, epochs=4000, batch_size=4,
                        rng=np.random.default_rng(7)).fit(X, y)
    print(f"{name}: accuracy {np.mean(net.predict(X) == y):.2f}, "
          f"predictions {net.predict(X)}")
