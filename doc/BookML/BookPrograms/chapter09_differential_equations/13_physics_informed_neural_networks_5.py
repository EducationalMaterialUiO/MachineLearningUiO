"""Chapter 9: listing 13, from the section on physics informed neural networks.

Extracted from doc/BookML/chapter9.tex.
"""

import autograd.numpy as np
from autograd import grad, elementwise_grad

def sigmoid(z):   return 1.0/(1.0+np.exp(-z))
def tanh_(z):     return np.tanh(z)
def relu(z):      return np.maximum(0.0, z)
def leaky_relu(z,a=0.01): return np.where(z>0, z, a*z)
def elu(z,a=1.0): return np.where(z>0, z, a*(np.exp(np.minimum(z,0))-1))
def softplus(z):  return np.logaddexp(0.0, z)
def swish(z):     return z*sigmoid(z)
def gelu(z):      return 0.5*z*(1.0+np.tanh(np.sqrt(2.0/np.pi)*(z+0.044715*z**3)))
def mish(z):      return z*np.tanh(softplus(z))
ACT={"sigmoid":sigmoid,"tanh":tanh_,"relu":relu,"leaky_relu":leaky_relu,
     "elu":elu,"softplus":softplus,"swish":swish,"gelu":gelu,"mish":mish}

def network(P, X, activation="tanh"):
    """Feed-forward pass, Eq. (8.21), with a linear output layer."""
    f = ACT[activation]
    a = X
    for l, (W, b) in enumerate(P):
        z = a @ W + b
        a = f(z) if l < len(P) - 1 else z
    return a[:, 0]


def network_derivs(P, X, activation="tanh", order=2, k=0):
    """N, dN/dx_k and d2N/dx_k^2 by the forward recursions (9.5)
    and (9.6).  The activations and their derivatives are those
    of Section 8.13."""
    f = ACT[activation]
    fp = elementwise_grad(f)             # f'
    fpp = elementwise_grad(fp)           # f''

    a = X
    da = np.zeros_like(X) + (np.arange(X.shape[1]) == k)   # da0/dxk = e_k
    d2a = np.zeros_like(X)

    for l, (W, b) in enumerate(P):
        z, dz, d2z = a @ W + b, da @ W, d2a @ W
        if l < len(P) - 1:
            a, da, d2a = f(z), fp(z) * dz, fpp(z) * dz**2 + fp(z) * d2z
        else:                                              # linear output
            a, da, d2a = z, dz, d2z
    if order == 1:
        return a[:, 0], da[:, 0]
    return a[:, 0], da[:, 0], d2a[:, 0]

from autograd.misc import flatten

def adam_minimise(cost, P, n_iter, gamma, every=200):
    flat, unpack = flatten(P)
    gradient = grad(lambda v: cost(unpack(v)))
    m, v = np.zeros_like(flat), np.zeros_like(flat)
    history = []
    for i in range(1, n_iter + 1):
        g = gradient(flat)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        step = (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.999**i)) + 1e-8)
        flat = flat - gamma * step
        if i % every == 0 or i in (1, n_iter):
            history.append((i, cost(unpack(flat))))
    return unpack(flat), history

def init_parameters(layer_sizes, activation="tanh", rng=None):
    """Weight variance 2/nin for rectifiers and 1/nin otherwise."""
    rng = np.random.default_rng(0) if rng is None else rng
    P = []
    for i in range(len(layer_sizes) - 1):
        nin, nout = layer_sizes[i], layer_sizes[i + 1]
        s = np.sqrt(2.0 / nin) if activation in ("relu", "leaky_relu", "elu") \
            else np.sqrt(1.0 / nin)
        P.append([rng.normal(0, s, (nin, nout)), np.zeros(nout)])
    return P


def solve_de(residual, layer_sizes, X, activation="tanh", n_iter=2000,
             gamma=1e-2, rng=None):
    """Minimise the mean squared residual, Eq. (9.3), with Adam."""
    P = init_parameters(layer_sizes, activation, rng)
    cost = lambda P: np.mean(residual(P, X)**2)
    return adam_minimise(cost, P, n_iter=n_iter, gamma=gamma)

def d_dxk(fun, k):
    """Partial derivative of fun(P, X) with respect to input column k.

    Nesting this gives higher derivatives: d_dxk(d_dxk(u, 0), 0) is
    the second derivative with respect to x_0.
    """
    def wrapped(P, X):
        def scalarised(xk):
            Xn = np.concatenate([X[:, :k], xk.reshape(-1, 1), X[:, k+1:]], axis=1)
            return fun(P, Xn)
        return elementwise_grad(scalarised)(X[:, k])
    return wrapped

from autograd.misc import flatten

def adam_general(cost, params, n_iter=2000, gamma=1e-2, b1=0.9, b2=0.999, eps=1e-8):
    """Adam on any nested list of arrays -- here the weights and the scalar D."""
    flat, unflatten = flatten(params)
    gradient = grad(lambda f: cost(unflatten(f)))
    m = np.zeros_like(flat)
    v = np.zeros_like(flat)
    for it in range(1, n_iter + 1):
        g = gradient(flat)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        flat = flat - gamma * (m / (1 - b1**it)) / (np.sqrt(v / (1 - b2**it)) + eps)
    return unflatten(flat)

nx, nt = 20, 20
xs, ts = np.linspace(0, 1, nx), np.linspace(0, 1, nt)

Xi, Ti = np.meshgrid(xs[1:-1], ts[1:-1], indexing="ij")   # interior only
X_col = np.column_stack([Xi.ravel(), Ti.ravel()])         # 324 points
X_ic  = np.column_stack([xs, np.zeros(nx)])               # t = 0
X_l   = np.column_stack([np.zeros(nt), ts])               # x = 0
X_r   = np.column_stack([np.ones(nt),  ts])               # x = 1

D_true = 0.5
rng = np.random.default_rng(3)
X_obs = np.column_stack([rng.uniform(0, 1, 40), rng.uniform(0, 1, 40)])
y_obs = np.exp(-D_true * np.pi**2 * X_obs[:, 1]) * np.sin(np.pi * X_obs[:, 0]) \
        + rng.normal(0, 0.01, 40)

def u_net(P, X): return network(P[0], X, "tanh")     # P = [weights, D]
u_t, u_x = d_dxk(u_net, 1), d_dxk(u_net, 0)
u_xx = d_dxk(u_x, 0)

def cost(P):
    D = P[1][0]
    return np.mean((u_t(P, X_col) - D * u_xx(P, X_col)) ** 2) \
         + 10.0 * np.mean((u_net(P, X_obs) - y_obs) ** 2)   # Eq. (9.40)

P = [init_parameters([2, 30, 30, 1], "tanh", np.random.default_rng(1)),
     np.array([2.0])]                                 # initial guess D_0 = 2
P = adam_general(cost, P, n_iter=3000, gamma=1e-2)
print("Estimated D", P[1][0], "absolute error", abs(P[1][0] - D_true))
