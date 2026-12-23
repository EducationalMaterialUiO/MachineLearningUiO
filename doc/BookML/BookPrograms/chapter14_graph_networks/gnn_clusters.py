"""Graph neural networks for the energy of small clusters (Chapter 14).

The nodes of the graph are atoms and the edges join atoms closer than a
cutoff.  The energy to be learned is the Gupta (second-moment) potential of
a metal cluster,

    E = sum_i [ A sum_j exp(-p (r_ij - 1)) - xi sqrt(sum_j exp(-2q (r_ij - 1))) ],

which is NOT a sum over pairs: the square root makes the energy of an atom
depend on all its neighbours together.  A Lennard-Jones cluster, which is a
sum over pairs, is the control.

  1. symmetries: permutation and rotation of a cluster, for the exact
     energy, a message-passing network and a dense network on coordinates;
  2. linear message passing on a path graph is the explicit scheme for the
     diffusion equation;
  3. energies: a pair model, message-passing networks with one and two
     layers, trained on 3-6 atoms and tested on up to 10;
  4. forces by automatic differentiation, with and without forces in the
     cost function;
  5. molecular dynamics with the learned forces.

Run:  python3 gnn_clusters.py > gnn_clusters.txt   (about six minutes; it
also writes gnn_clusters.npz for the figures)
"""
import os
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers

jax.config.update("jax_enable_x64", True)

A_REP, XI, P_REP, Q_ATT = 0.1, 1.0, 10.0, 3.0      # Gupta potential
R_CUT = 2.5                                        # cutoff of the graph
MU = jnp.linspace(0.5, R_CUT, 16)                  # radial basis


# ----------------------------------------------------------------------
# Geometry and the two exact energies
# ----------------------------------------------------------------------
def pair_distances(R, mask):
    """R: (N, 3) positions, mask: (N,) with 1 for real atoms.  Returns the
    distances r_ij and the pair mask (1 for i != j, both real)."""
    n = R.shape[0]
    pm = mask[:, None] * mask[None, :] * (1 - jnp.eye(n))
    d2 = jnp.sum((R[:, None, :] - R[None, :, :]) ** 2, -1)
    return jnp.sqrt(d2 * pm + (1 - pm)), pm      # 1 where masked: no 0/0


def gupta_energy(R, mask):
    r, pm = pair_distances(R, mask)
    rep = jnp.sum(pm * jnp.exp(-P_REP * (r - 1)), 1)
    rho = jnp.sum(pm * jnp.exp(-2 * Q_ATT * (r - 1)), 1)
    return jnp.sum(mask * (A_REP * rep - XI * jnp.sqrt(rho + (1 - mask))))


def lj_energy(R, mask):
    r, pm = pair_distances(R, mask)
    return 0.5 * jnp.sum(pm * 4 * (r ** -12 - r ** -6))


# ----------------------------------------------------------------------
# Data: relaxed clusters with random displacements
# ----------------------------------------------------------------------
def connected(R, n, r_bond=1.6):
    """Is the graph of the first n atoms with edges r < r_bond connected?"""
    d = np.linalg.norm(R[:n, None] - R[None, :n], axis=-1)
    adj = (d < r_bond).astype(float)
    reach = np.linalg.matrix_power(adj, n)
    return bool(np.all(reach > 0)) and d[~np.eye(n, dtype=bool)].min() > 0.6


def make_clusters(n, n_conf, seed, energy=gupta_energy, scale=1.0, pad=None):
    """n_conf configurations of n atoms: random starts are relaxed by
    gradient descent on the exact energy and then displaced at random.
    The arrays are padded to `pad` atoms, with mask = 0 for the padding."""
    rng = np.random.default_rng(seed)
    pad = n if pad is None else pad
    if n < 2 or pad < n or n_conf < 1 or scale <= 0:
        raise ValueError("Require 2 <= n <= pad, n_conf >= 1 and positive scale")
    mask = jnp.asarray((np.arange(pad) < n).astype(float))
    grad = jax.grad(energy)

    @jax.jit
    def relax(R):
        def step(R, _):
            g = grad(R, mask)
            g = g / jnp.maximum(1.0, jnp.linalg.norm(g, axis=1, keepdims=True))
            return R - 0.02 * g, None
        return jax.lax.scan(step, R, None, length=600)[0]

    out = []
    while len(out) < n_conf:
        R0 = rng.normal(size=(256, pad, 3)) * 0.4 * scale * n ** (1 / 3)
        R0 = R0 * np.asarray(mask)[None, :, None]
        R1 = np.asarray(jax.vmap(relax)(jnp.asarray(R0)))
        out += [R for R in R1 if connected(R, n, 1.6 * scale)]
    R = np.array(out[:n_conf])
    delta = rng.uniform(0.005, 0.04, (n_conf, 1, 1)) * scale
    R = R + delta * rng.normal(size=R.shape) * np.asarray(mask)[None, :, None]
    R = jnp.asarray(R)
    M = jnp.tile(mask, (n_conf, 1))
    return R, M, jax.vmap(energy)(R, M)


# ----------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------
def init_dense(sizes, rng):
    return [(jnp.asarray(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n))),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def dense(params, x):
    for W, b in params[:-1]:
        x = jnp.tanh(x @ W + b)
    return x @ params[-1][0] + params[-1][1]


def cutoff(r):
    """Goes smoothly from 1 at r = 0 to 0 at r = R_CUT."""
    return 0.5 * (1 + jnp.cos(jnp.pi * jnp.minimum(r, R_CUT) / R_CUT))


def radial_features(r):
    """Edge features: Gaussians in the distance.  (...,) -> (..., 16)."""
    return jnp.exp(-((r[..., None] - MU) / 0.15) ** 2)


def gnn_init(layers, d=16, width=32, seed=1):
    rng = np.random.default_rng(seed)
    k = MU.shape[0]
    return {"h0": jnp.asarray(rng.standard_normal(d) * 0.5),
            "msg": [init_dense([2 * d + k, width, width], rng)
                    for _ in range(layers)],
            "upd": [init_dense([d + width, width, d], rng)
                    for _ in range(layers)],
            "out": init_dense([d, width, 1], rng)}


def gnn_energy(p, R, mask):
    """Message passing.  m_ij = phi_M(h_i, h_j, e_ij) is summed over
    the neighbours j, h_i <- h_i + phi_U(h_i, sum_j m_ij), and the
    energy is sum_i rho(h_i)."""
    n = R.shape[0]
    r, pm = pair_distances(R, mask)
    e = radial_features(r)                   # edge features (n, n, k)
    w = (pm * cutoff(r))[..., None]          # edge weights
    h = jnp.tile(p["h0"], (n, 1))            # the same for all atoms
    for msg, upd in zip(p["msg"], p["upd"]):
        hi = jnp.broadcast_to(h[:, None, :], (n, n, h.shape[1]))
        hj = jnp.broadcast_to(h[None, :, :], (n, n, h.shape[1]))
        m = dense(msg, jnp.concatenate([hi, hj, e], -1))
        mbar = jnp.sum(w * m, axis=1)        # sum over the neighbours
        h = h + dense(upd, jnp.concatenate([h, mbar], -1))
    return jnp.sum(mask * dense(p["out"], h)[:, 0])


def pair_init(width=32, seed=1):
    rng = np.random.default_rng(seed)
    return init_dense([MU.shape[0], width, width, 1], rng)


def pair_energy(p, R, mask):
    """E = sum over pairs of a learned function of the distance."""
    r, pm = pair_distances(R, mask)
    return 0.5 * jnp.sum(pm * cutoff(r) * dense(p, radial_features(r))[..., 0])


def coords_energy(p, R, mask):
    """A dense network on the 3n coordinates of a cluster of fixed size."""
    n = int(p[0][0].shape[0] // 3)
    x = R[:n] - jnp.mean(R[:n], axis=0)
    return dense(p, x.ravel())[0]


def force_mse(delta, masks):
    """Mean over real Cartesian components within each configuration, then batch."""
    squared = jnp.sum(delta ** 2, axis=-1)
    per_cluster = jnp.sum(masks * squared, axis=1) / (3 * jnp.sum(masks, axis=1))
    return jnp.mean(per_cluster)


def fit(model, p, data, steps=6000, batch=64, gamma=3e-3, seed=0,
        force_weight=0.0, exact=gupta_energy):
    """Adam on the mean squared error of the energy per atom; with
    force_weight > 0 the forces -dE/dR enter the cost as well."""
    R, M, E = data
    n_at = jnp.sum(M, 1)
    F = -jax.vmap(jax.grad(exact))(R, M) if force_weight > 0 else None
    key0 = jax.random.PRNGKey(seed)
    sched = optimizers.exponential_decay(gamma, max(1, steps // 4), 0.5)
    opt_init, opt_update, get = optimizers.adam(sched)

    def loss(p, i):
        idx = jax.random.choice(jax.random.fold_in(key0, i), R.shape[0],
                                (batch,), replace=False)
        pred = jax.vmap(lambda R, m: model(p, R, m))(R[idx], M[idx])
        cost = jnp.mean(((pred - E[idx]) / n_at[idx]) ** 2)
        if force_weight > 0:
            f = -jax.vmap(jax.grad(lambda R, m: model(p, R, m)))(R[idx],
                                                                  M[idx])
            cost = cost + force_weight * force_mse(f - F[idx], M[idx])
        return cost

    step = jax.jit(lambda i, s: opt_update(i, jax.grad(loss)(get(s), i), s))
    state = opt_init(p)
    for i in range(steps):
        state = step(i, state)
    return get(state)


def rmse_per_atom(model, p, data):
    R, M, E = data
    pred = jax.vmap(lambda R, m: model(p, R, m))(R, M)
    return float(jnp.sqrt(jnp.mean(((pred - E) / jnp.sum(M, 1)) ** 2)))


def force_rmse(model, p, data, exact=gupta_energy):
    R, M, _ = data
    f = jax.vmap(jax.grad(lambda R, m: model(p, R, m)))(R, M)
    f0 = jax.vmap(jax.grad(exact))(R, M)
    n = jnp.sum(M) * 3
    return float(jnp.sqrt(jnp.sum((f - f0) ** 2) / n))


def stack(sets):
    return tuple(jnp.concatenate([s[k] for s in sets]) for k in range(3))


# ----------------------------------------------------------------------
# Molecular dynamics
# ----------------------------------------------------------------------
def velocity_verlet(energy, R0, mask, dt=0.01, n_steps=3000):
    """Newton's equations with unit masses and forces -dE/dR."""
    force = lambda R: -jax.grad(energy)(R, mask)

    def step(state, _):
        R, V, F = state
        R = R + dt * V + 0.5 * dt ** 2 * F
        F_new = force(R)
        V = V + 0.5 * dt * (F + F_new)
        return (R, V, F_new), (R, 0.5 * jnp.sum(V ** 2))

    state = (R0, jnp.zeros_like(R0), force(R0))
    _, (traj, kin) = jax.lax.scan(step, state, None, length=n_steps)
    return traj, kin


if __name__ == "__main__":
    t_start = time.perf_counter()
    out = {}
    rng = np.random.default_rng(0)

    # ------------------------------------------------------------ 1
    print("1. Symmetries: change of the energy of a 6-atom cluster under a")
    print("   random rotation and a relabelling of the atoms (untrained")
    print("   networks)")
    R6, M6, _ = make_clusters(6, 1, seed=5)
    R, mask = R6[0], M6[0]
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    Q[:, -1] *= np.sign(np.linalg.det(Q))
    perm = rng.permutation(6)
    R_rot, R_perm = R @ jnp.asarray(Q).T, R[perm]
    p_g = gnn_init(2)
    p_c = init_dense([18, 64, 64, 1], np.random.default_rng(1))
    print("                             rotation   relabelling")
    for name, f in (("exact energy", gupta_energy),
                    ("message passing", lambda R, m: gnn_energy(p_g, R, m)),
                    ("dense, coordinates", lambda R, m: coords_energy(p_c, R, m))):
        print(f"   {name:22s}  {abs(f(R_rot, mask) - f(R, mask)):9.1e}"
              f"   {abs(f(R_perm, mask) - f(R, mask)):9.1e}")

    # ------------------------------------------------------------ 2
    print("\n2. Linear message passing on a path graph of 51 nodes against")
    print("   the explicit scheme for the diffusion equation, 200 steps")
    n, g = 51, 0.4
    A = np.eye(n, k=1) + np.eye(n, k=-1)
    h = np.sin(np.pi * np.arange(n) / (n - 1))
    h[0] = h[-1] = 0.0
    u = h.copy()
    for _ in range(200):
        msg = A * (h[None, :] - h[:, None])          # m_ij = h_j - h_i
        h = h + g * msg.sum(1)
        h[0] = h[-1] = 0.0
        u[1:-1] = u[1:-1] + g * (u[2:] - 2 * u[1:-1] + u[:-2])
    print(f"   largest difference: {np.max(np.abs(h - u)):.1e}")

    # ------------------------------------------------------------ 3
    print("\n3. Energies of Gupta clusters.  Training: 1500 clusters each of")
    print("   3, 4, 5 and 6 atoms; 6000 Adam steps.  Test: 400 new clusters")
    print("   of each size.  Root-mean-square error per atom:")
    train = stack([make_clusters(n, 1500, seed=n, pad=6)
                   for n in (3, 4, 5, 6)])
    test = {n: make_clusters(n, 400, seed=100 + n) for n in (3, 4, 5, 6, 8, 10)}
    models = {}
    t0 = time.perf_counter()
    models["pair"] = (pair_energy, fit(pair_energy, pair_init(), train))
    for layers in (1, 2):
        models[f"gnn{layers}"] = (gnn_energy,
                                  fit(gnn_energy, gnn_init(layers), train))
    t_fit = time.perf_counter() - t0
    e_all = np.asarray(train[2] / jnp.sum(train[1], 1))
    print(f"   (spread of the energy per atom in the training set: "
          f"{e_all.std():.3f})")
    print("    atoms   pair model   1 layer    2 layers")
    rows = []
    for n in (3, 4, 5, 6, 8, 10):
        e = [rmse_per_atom(*models[k], test[n]) for k in ("pair", "gnn1", "gnn2")]
        rows.append([n] + e)
        tag = "" if n <= 6 else "   (not in training)"
        print(f"   {n:6d}   {e[0]:10.2e}  {e[1]:8.2e}  {e[2]:10.2e}{tag}")
    out["energy_rows"] = np.array(rows)
    npar = lambda p: sum(x.size for x in jax.tree_util.tree_leaves(p))
    print(f"   parameters: {npar(models['pair'][1])}, "
          f"{npar(models['gnn1'][1])}, {npar(models['gnn2'][1])};"
          f"  training: {t_fit:.0f} s for the three")

    print("\n   The control: Lennard-Jones clusters, a sum over pairs")
    lj = lambda n, m, s, pad=None: make_clusters(n, m, seed=s, pad=pad,
                                                 energy=lj_energy, scale=1.12)
    train_lj = stack([lj(n, 1500, 200 + n, 6) for n in (3, 4, 5, 6)])
    p_pair = fit(pair_energy, pair_init(), train_lj, exact=lj_energy)
    p_gnn = fit(gnn_energy, gnn_init(1), train_lj, exact=lj_energy)
    print("    atoms   pair model   1 layer")
    for n in (5, 10):
        t = lj(n, 400, 300 + n)
        print(f"   {n:6d}   {rmse_per_atom(pair_energy, p_pair, t):10.2e}"
              f"  {rmse_per_atom(gnn_energy, p_gnn, t):8.2e}")

    print("\n   A dense network on the 15 coordinates of 5-atom clusters")
    tr5 = make_clusters(5, 1500, seed=5)
    p_c = fit(coords_energy, init_dense([15, 64, 64, 1],
                                        np.random.default_rng(1)), tr5)
    R5, M5, E5 = test[5]
    print(f"   spread of the energy per atom  {float(jnp.std(E5)) / 5:.2e}")
    Qs = np.stack([np.linalg.qr(rng.standard_normal((3, 3)))[0]
                   for _ in range(len(R5))])
    R5_rot = jnp.einsum("nij,nkj->nki", jnp.asarray(Qs), R5)
    print(f"   error on the training set      "
          f"{rmse_per_atom(coords_energy, p_c, tr5):.2e}")
    print(f"   error on the test set          "
          f"{rmse_per_atom(coords_energy, p_c, test[5]):.2e}")
    print(f"   test set, clusters rotated     "
          f"{rmse_per_atom(coords_energy, p_c, (R5_rot, M5, E5)):.2e}")

    # ------------------------------------------------------------ 4
    print("\n4. Forces F = -dE/dR by automatic differentiation of the")
    print("   2-layer network.  Root-mean-square error of a component;")
    f_scale = float(jnp.sqrt(jnp.mean(
        jax.vmap(jax.grad(gupta_energy))(test[5][0], test[5][1])[:, :5] ** 2)))
    print(f"   N=5 exact components have rms {f_scale:.3f}")
    t0 = time.perf_counter()
    p_f = fit(gnn_energy, gnn_init(2), train, force_weight=0.1)
    t_f = time.perf_counter() - t0
    models["gnn2f"] = (gnn_energy, p_f)
    print("    atoms   energies only   energies and forces")
    for n in (5, 8, 10):
        print(f"   {n:6d}   {force_rmse(*models['gnn2'], test[n]):13.2e}"
              f"   {force_rmse(gnn_energy, p_f, test[n]):19.2e}")
    print("   energy error per atom with forces in the cost:")
    print("   " + "  ".join(f"N={n}: {rmse_per_atom(gnn_energy, p_f, test[n]):.1e}"
                             for n in (5, 8, 10)))
    print(f"   training with forces: {t_f:.0f} s")

    # ------------------------------------------------------------ 5
    print("\n5. Molecular dynamics of a 7-atom cluster (a size not in the")
    print("   training set), velocity Verlet, dt = 0.01, 3000 steps")
    R7, M7, _ = make_clusters(7, 1, seed=77)
    mask = M7[0]
    grad7 = jax.jit(jax.grad(gupta_energy))
    R0 = R7[0]
    for _ in range(5000):                  # relax to a minimum, then displace
        R0 = R0 - 0.01 * grad7(R0, mask)
    print(f"   start: a minimum (largest force {float(jnp.max(jnp.abs(grad7(R0, mask)))):.0e})"
          " plus displacements 0.03")
    R0 = R0 + 0.03 * jnp.asarray(np.random.default_rng(7).normal(size=R0.shape))
    tr_ex, kin_ex = velocity_verlet(gupta_energy, R0, mask)
    model = lambda R, m: gnn_energy(p_f, R, m)
    tr_nn, kin_nn = velocity_verlet(model, R0, mask)
    e_model = jax.vmap(lambda R: model(R, mask))(tr_nn) + kin_nn
    e_true = jax.vmap(lambda R: gupta_energy(R, mask))(tr_nn) + kin_nn
    e_ex = jax.vmap(lambda R: gupta_energy(R, mask))(tr_ex) + kin_ex
    print(f"   mean kinetic energy per atom             {float(kin_ex.mean()) / 7:.4f}")
    print(f"   exact forces: std of the total energy    {float(e_ex.std()):.1e}")
    print(f"   learned forces: std of the model energy  {float(e_model.std()):.1e}")
    print(f"   learned forces: std of the exact energy  {float(e_true.std()):.1e}")
    dev = jnp.sqrt(jnp.mean(jnp.sum((tr_nn - tr_ex)[:, :7] ** 2, -1), -1))
    print("   rms distance between the two trajectories")
    print("   " + "  ".join(f"t={t:g}: {float(dev[int(t / 0.01) - 1]):.1e}"
                             for t in (1, 5, 10, 20, 30)))
    bond = lambda tr: jnp.linalg.norm(tr[:, 0] - tr[:, 1], axis=-1)
    out.update(md_t=0.01 * np.arange(1, 3001), md_bond_exact=bond(tr_ex),
               md_bond_nn=bond(tr_nn), md_e_exact=e_ex, md_e_model=e_model, md_e_true=e_true,
               md_dev=dev, cluster=np.asarray(R0[:7]))
    R8, M8, E8 = test[8]
    for k in ("pair", "gnn1", "gnn2"):
        f, p = models[k]
        out["parity_" + k] = np.asarray(jax.vmap(lambda R, m: f(p, R, m))(R8, M8)) / 8
    out["parity_exact"] = np.asarray(E8) / 8
    print(f"\nseconds: {time.perf_counter() - t_start:.0f}")
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "gnn_clusters.npz"), **out)
