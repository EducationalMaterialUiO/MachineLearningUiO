"""Chapter 11: listing 8, from the section on learning an energy.

Extracted from doc/BookML/chapter11.tex.
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers

jax.config.update("jax_enable_x64", True)
PAIRS = np.triu_indices(7, 1)


def distances(R):
    return jnp.sqrt(jnp.sum((R[PAIRS[0]] - R[PAIRS[1]])**2, axis=-1))


def energy(R, A=0.1, xi=1.0, p=10.0, q=3.0):
    """The Gupta energy of Chapter 14, from the 21 distances."""
    rep = jnp.exp(-p * (distances(R) - 1))
    band = jnp.exp(-2 * q * (distances(R) - 1))
    atoms = jnp.zeros(7).at[PAIRS[0]].add(band).at[PAIRS[1]].add(band)
    return 2 * A * jnp.sum(rep) - xi * jnp.sum(jnp.sqrt(atoms))


force = jax.jit(jax.grad(lambda R: -energy(R)))
DT = 0.05                    # interval between frames
UNIT = 1.5e-3                # size of the second differences


def frames(R0, n, substeps=10):
    """n frames of a run from rest, by velocity Verlet."""
    h = DT / substeps

    def step(state, _):
        R, V = state
        V = V + 0.5 * h * force(R)
        R = R + h * V
        return (R, V + 0.5 * h * force(R)), None

    def frame(state, _):
        state = jax.lax.scan(step, state, None, length=substeps)[0]
        return state, state[0]
    return jax.lax.scan(frame, (R0, 0 * R0), None, length=n)[1]


# a ring of five atoms and two caps, relaxed; then displaced copies
angle = 2 * np.pi * np.arange(5) / 5
ring = np.c_[np.cos(angle), np.sin(angle), 0 * angle]
R_min = jnp.asarray(np.vstack([ring, [[0, 0, 0.6], [0, 0, -0.6]]]))
for _ in range(5000):
    R_min = R_min + 0.01 * force(R_min)
rng = np.random.default_rng(1)
starts = R_min + 0.03 * jnp.asarray(rng.normal(size=(129, 7, 3)))
runs = jax.jit(jax.vmap(lambda R0: frames(R0, 100)))(starts)
train, test = runs[:128], runs[128]
mu = jax.vmap(distances)(train[:, ::10].reshape(-1, 7, 3)).mean(0)


def learned_energy(params, R):
    h = (distances(R) - mu) / 0.03
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)
    return (h @ params[-1][0] + params[-1][1])[0]


def cell(params, previous, current):
    """One step of the recurrence: the hidden state is `previous`."""
    return (2 * current - previous - 0.03 * UNIT
            * jax.grad(learned_energy, 1)(params, current))


def cost(params, a, b, c):
    return jnp.mean((jax.vmap(lambda u, v: cell(params, u, v))(a, b)
                     - c)**2) / UNIT**2


sizes = [21, 128, 128, 1]
params = [(jnp.asarray(rng.standard_normal((m, n)) / np.sqrt(m)),
           jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]
init, update, get = optimizers.adam(
    optimizers.exponential_decay(2e-3, 1000, 0.6))
step = jax.jit(lambda i, s, *batch: update(
    i, jax.grad(cost)(get(s), *batch), s))
state = init(params)
for i in range(8000):
    r, k = rng.integers(0, 128, 128), rng.integers(0, 98, 128)
    state = step(i, state, train[r, k], train[r, k + 1],
                 train[r, k + 2])
params = get(state)

# roll the cell out on its own output from two frames of a new run
advance = jax.jit(cell)
roll = [test[0], test[1]]
for _ in range(98):
    roll.append(advance(params, roll[-2], roll[-1]))
roll = jnp.stack(roll)
gap = jnp.sqrt(jnp.mean(jnp.sum((roll - test)**2, axis=-1), axis=-1))
speed2 = jnp.sum((roll[2:] - roll[:-2])**2, (1, 2)) / (2 * DT)**2
total = jax.vmap(energy)(roll[1:-1]) + 0.5 * speed2
one = UNIT * jnp.sqrt(cost(params, test[:-2], test[1:-1], test[2:]))
print(f"rms error of one step: {float(one):.1e}")
print(f"rms distance at t = 1 and t = 5: {float(gap[19]):.1e}, "
      f"{float(gap[99]):.1e}")
print(f"largest estimated energy change: "
      f"{float(jnp.max(jnp.abs(total - total[0]))):.1e}")
