"""Chapter 9: listing 12, from the section on physics informed neural networks.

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
