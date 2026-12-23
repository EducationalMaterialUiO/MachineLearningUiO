"""The seven-atom cluster of Section 14.5 as a dynamical system.

Chapter 14 integrates Newton's equations for a cluster of seven atoms with
the Gupta energy, once with the exact forces and once with those of a
graph network.  Chapters 9, 11 and 13 return to the same cluster: as an
equation whose solution is a network, and as a sequence to be continued by
a recurrent network and by attention.  This module holds what the three
have in common, so that all of them integrate the same atoms from the same
start.  It needs gnn_clusters.py and gnn_clusters.npz of this folder.
"""
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

import gnn_clusters as g

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
MASK = jnp.ones(7)
AMPLITUDE = 0.03          # standard deviation of the initial displacements


def energy(R):
    """The Gupta energy of Chapter 14 for seven atoms."""
    return g.gupta_energy(R, MASK)


force = jax.jit(lambda R: -jax.grad(energy)(R))


def start():
    """The initial positions of the molecular-dynamics run of Chapter 14:
    a minimum of the energy plus Gaussian displacements of size 0.03."""
    with np.load(HERE / "gnn_clusters.npz") as data:
        return jnp.asarray(data["cluster"])


def learned_force_field():
    """Times and rms distance to the Gupta-force Verlet run of
    Chapter 14 with the forces of the graph network."""
    with np.load(HERE / "gnn_clusters.npz") as data:
        return data["md_t"], data["md_dev"]


def minimum(R=None, steps=5000, gamma=0.01):
    """Relax the seed-77 geometry used before the Chapter 14 displacement.

    Reconstruct this from the generator, independently of the held-out
    trajectory. Relaxing the test frame itself would retain its centre
    of mass and orientation in the preprocessing of the training set.
    """
    if R is None:
        R = g.make_clusters(7, 1, seed=77)[0][0]
    grad = jax.jit(jax.grad(energy))
    for _ in range(steps):
        R = R - gamma * grad(R)
    return R


def normal_modes(R_min):
    """Angular frequencies and mode vectors of the 15 vibrations: the
    eigenvectors of the Hessian with non-zero eigenvalue (unit masses)."""
    hessian = jax.hessian(lambda x: energy(x.reshape(7, 3)))(R_min.ravel())
    values, vectors = np.linalg.eigh(np.asarray(hessian))
    keep = values > 1e-6
    return np.sqrt(values[keep]), vectors[:, keep]


def displaced(R_min, seed, amplitude=AMPLITUDE):
    """R_min plus independent Gaussian displacements."""
    rng = np.random.default_rng(seed)
    return R_min + amplitude * jnp.asarray(rng.normal(size=R_min.shape))


def _run(R0, V0, dt, every, n, f):
    def step(state, _):
        R, V, F = state
        R = R + dt * V + 0.5 * dt**2 * F
        F_new = f(R)
        return (R, V + 0.5 * dt * (F + F_new), F_new), None

    def sample(state, _):
        state, _ = jax.lax.scan(step, state, None, length=every)
        return state, (state[0], state[1])

    return jax.lax.scan(sample, (R0, V0, f(R0)), None, length=n)[1]


def trajectory(R0, t_end, dt=0.00125, every=1, V0=None, field=None):
    """Velocity Verlet with unit masses from positions R0 and velocities V0
    (zero if not given).  Returns positions and velocities after every
    `every` steps, without the initial state.  `field` replaces the exact
    force."""
    f = force if field is None else field
    V0 = jnp.zeros_like(R0) if V0 is None else V0
    n = int(round(t_end / (dt * every)))
    R, V = _run(R0, V0, dt, every, n, f)
    return np.asarray(R), np.asarray(V)


def trajectories(starts, t_end, dt=0.00125, every=1):
    """Positions of many runs from rest, one for each row of `starts`
    (shape (n, 7, 3)), with the initial positions as the first frame:
    an array (n, frames, 7, 3)."""
    n = int(round(t_end / (dt * every)))
    zero = jnp.zeros_like(starts[0])
    run = jax.jit(jax.vmap(lambda R0: _run(R0, zero, dt, every, n, force)[0]))
    return np.concatenate([np.asarray(starts)[:, None],
                           np.asarray(run(jnp.asarray(starts)))], axis=1)


DELTA = 0.05             # sampling interval of the stored sequences


def sequences(n=400, t_end=10.0, first_seed=8):
    """n runs from rest, each from the minimum plus its own displacements,
    sampled at intervals DELTA: an array (n, frames, 21) of coordinates,
    and the 21 coordinates of the minimum."""
    if first_seed <= 7 < first_seed + n:
        raise ValueError("seed 7 is reserved for the Chapter 14 test trajectory")
    R_min = minimum()
    starts = jnp.stack([displaced(R_min, first_seed + i) for i in range(n)])
    X = trajectories(starts, t_end, every=int(round(DELTA / 0.00125)))
    return X.reshape(n, -1, 21), np.asarray(R_min).ravel()


def test_sequence(t_end=30.0, scale=1.0):
    """The run of Chapter 14 sampled at DELTA, shape (frames, 21); with
    scale = 2 the initial displacements are twice as large."""
    R_min = minimum()
    R0 = R_min + scale * (start() - R_min)
    return trajectories(R0[None], t_end,
                        every=int(round(DELTA / 0.00125)))[0].reshape(-1, 21)


def rms_distance(a, b):
    """Root of the mean squared distance between corresponding atoms, the
    measure of Chapter 14; a and b are (..., 7, 3)."""
    return np.sqrt(np.mean(np.sum((np.asarray(a) - np.asarray(b))**2, -1), -1))


def total_energy(R, V):
    return np.asarray(jax.vmap(energy)(jnp.asarray(R))) + 0.5 * np.sum(
        np.asarray(V)**2, axis=(-2, -1))
