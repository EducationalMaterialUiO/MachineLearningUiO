"""The seven-atom cluster of Chapter 14 as a sequence: the experiments of
the section "A cluster of atoms as a sequence" of Chapter 11.

The data are positions only, sampled at intervals of 0.05 along 400 runs
of the cluster (module cluster_md.py in BookPrograms/chapter14_graph_
networks).  Every model is trained to predict the next frame and is then
rolled out on its own predictions along the run of Section 14.5.

  1. the data, and two predictors without parameters
  2. a linear recurrence with two delays
  3. a gated recurrent unit that sees one frame at a time
  4. the Verlet recurrence as a cell, with a network as the force
  5. the same cell with the force as minus the gradient of a learned
     energy, of the coordinates and of the interatomic distances
  6. what the models were not told: a rotated cluster, relabelled atoms,
     a larger amplitude
  7. all of them next to the force field of Chapter 14

Run:  python3 cluster_sequences.py > cluster_sequences.txt   (about six
minutes on two cores; --quick trains for a tenth of the steps).
Writes cluster_sequences.npz, read by BookFigures/ch11_cluster_figure.py.
"""
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers

sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "chapter14_graph_networks"))
import cluster_md as md

DELTA = md.DELTA
SCALE = md.AMPLITUDE      # coordinates are measured from the minimum,
TIMES = (1, 5, 10, 20, 30)  # in units of the initial displacement
PAIRS = np.triu_indices(7, 1)
KEYS = {"exact force": "exact", "network force": "vector",
        "energy, coord.": "coord", "energy, dist.": "dist"}


# ----------------------------------------------------------------- tools
def load():
    """Training, validation and test frames in scaled coordinates
    z = (x - x_min) / SCALE, and x_min."""
    X, x_min = md.sequences()
    Z = (X - x_min) / SCALE
    test = (md.test_sequence() - x_min) / SCALE
    return Z[:360], Z[360:], test, x_min


def init_mlp(sizes, seed):
    rng = np.random.default_rng(seed)
    return [(jnp.asarray(rng.standard_normal((m, n)) / np.sqrt(m)),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def mlp(params, a):
    for W, b in params[:-1]:
        a = jnp.tanh(a @ W + b)
    return a @ params[-1][0] + params[-1][1]


def adam(loss, params, batches, steps, gamma=2e-3):
    """Adam with continuous exponential decay by a factor 0.6 per eighth."""
    schedule = optimizers.exponential_decay(gamma, max(steps // 8, 1), 0.6)
    init, update, get = optimizers.adam(schedule)
    step = jax.jit(lambda i, s, *b: update(i, jax.grad(loss)(get(s), *b), s))
    state = init(params)
    for i in range(steps):
        state = step(i, state, *batches(i))
    return get(state)


def distance(roll, truth, x_min):
    """rms distance between corresponding atoms, frame by frame."""
    to_R = lambda z: (np.asarray(z) * SCALE + x_min).reshape(-1, 7, 3)
    return md.rms_distance(to_R(roll), to_R(truth))


def energy_error(roll, x_min):
    """Largest change of the Gupta total-energy estimate, using
    velocities from central differences."""
    R = (np.asarray(roll) * SCALE + x_min).reshape(-1, 7, 3)
    V = (R[2:] - R[:-2]) / (2 * DELTA)
    E = (np.asarray(jax.vmap(md.energy)(jnp.asarray(R[1:-1])))
         + 0.5 * np.sum(V**2, axis=(1, 2)))
    return float(np.max(np.abs(E - E[0]))), E - E[0]


def at(d, t):
    return d[int(round(t / DELTA))]


def row(name, d, extra=""):
    print(f" {name:22s}" + " ".join(f"{at(d, t):7.1e}" for t in TIMES)
          + extra)


# ------------------------------------------------- the Verlet cell
def cell_rollout(force, params, z0, z1, n):
    """z_(n+1) = 2 z_n - z_(n-1) + force(z_n), n times."""
    def step(carry, _):
        previous, current = carry
        nxt = 2 * current - previous + force(params, current)
        return (current, nxt), nxt
    return jax.lax.scan(step, (z0, z1), None, length=n)[1]


def fit_cell(force, params, Z_train, steps, seed=0):
    """Fit the second differences of the training frames."""
    Zj = jnp.asarray(Z_train)
    n_run, n_frame, _ = Z_train.shape
    rng = np.random.default_rng(seed)

    def loss(params, a, b, c):
        pred = jax.vmap(lambda u, v: 2 * v - u + force(params, v))(a, b)
        return jnp.mean((pred - c)**2)

    def batches(i):
        r = rng.integers(0, n_run, 128)
        k = rng.integers(0, n_frame - 2, 128)
        return Zj[r, k], Zj[r, k + 1], Zj[r, k + 2]

    return adam(loss, params, batches, steps)


def cell_one_step(force, params, Z):
    Zj = jnp.asarray(Z)
    pred = jax.vmap(jax.vmap(lambda u, v: 2 * v - u + force(params, v)))(
        Zj[:, :-2], Zj[:, 1:-1])
    return float(jnp.sqrt(jnp.mean((pred - Zj[:, 2:])**2))) * SCALE


def run_cell(force, params, seq):
    """Roll the cell out from the first two frames of seq."""
    seq = jnp.asarray(seq)
    roll = jax.jit(lambda p, a, b: cell_rollout(force, p, a, b,
                                                seq.shape[0] - 2))
    return np.concatenate([np.asarray(seq[:2]),
                           np.asarray(roll(params, seq[0], seq[1]))])


def pair_distances(z, x_min):
    R = (z * SCALE + x_min).reshape(7, 3)
    d = R[PAIRS[0]] - R[PAIRS[1]]
    return jnp.sqrt(jnp.sum(d**2, axis=-1))


# ------------------------------------------------------------- the GRU
def init_gru(n_h, seed, n_in=21):
    rng = np.random.default_rng(seed)
    g = lambda m, n: jnp.asarray(rng.standard_normal((m, n)) / np.sqrt(n))
    p = {k: g(n_h, n_in) for k in ("Wzx", "Wrx", "Whx")}
    p.update({k: g(n_h, n_h) for k in ("Wzh", "Wrh", "Whh")})
    p.update({k: jnp.zeros(n_h) for k in ("bz", "br", "bh")})
    p.update({"V": 0.1 * g(n_in, n_h), "c": jnp.zeros(n_in)})
    return p


def gru_cell(p, h, x):
    """GRU update and the next frame as x plus a linear readout."""
    sig = jax.nn.sigmoid
    z = sig(p["Wzx"] @ x + p["Wzh"] @ h + p["bz"])
    r = sig(p["Wrx"] @ x + p["Wrh"] @ h + p["br"])
    cand = jnp.tanh(p["Whx"] @ x + p["Whh"] @ (r * h) + p["bh"])
    h = (1 - z) * h + z * cand
    return h, x + p["V"] @ h + p["c"]


def gru_forced(p, seq):
    """Hidden states and predictions of seq[1:], fed with the true
    frames seq[:-1]."""
    def step(h, x):
        h, y = gru_cell(p, h, x)
        return h, (h, y)
    return jax.lax.scan(step, jnp.zeros(p["bz"].shape[0]), seq[:-1])[1]


def gru_rollout(p, seq, warm):
    """True frames for the first `warm` inputs, then its own output."""
    if not 1 <= warm < seq.shape[0]:
        raise ValueError("observe at least one frame and leave one to predict")

    def forced(carry, x):
        h, y = gru_cell(p, carry[0], x)
        return (h, y), y

    def free(carry, _):
        h, y = gru_cell(p, *carry)
        return (h, y), y

    start = (jnp.zeros(p["bz"].shape[0]), seq[0])
    carry, _ = jax.lax.scan(forced, start, seq[:warm])
    tail = jax.lax.scan(free, carry, None, length=seq.shape[0] - warm - 1)[1]
    # carry[1] predicts frame warm from the last observed frame.
    return jnp.concatenate([seq[:warm], carry[1][None], tail])


# ----------------------------------------------------------------------
def main(quick=False):
    f = 10 if quick else 1
    Z_train, Z_valid, Z_test, x_min = load()
    n_test = Z_test.shape[0]
    out = {"t": DELTA * np.arange(n_test)}
    table = []

    print("=== 1. the data ===")
    print(f"  {Z_train.shape[0]} training and {Z_valid.shape[0]} "
          f"validation runs of {Z_train.shape[1]} frames,")
    print(f"  interval {DELTA}; test run of {n_test} frames (t = 0 to 30)")
    d1 = Z_valid[:, 2:] - Z_valid[:, 1:-1]
    d2 = Z_valid[:, 2:] - 2 * Z_valid[:, 1:-1] + Z_valid[:, :-2]
    print("  rms error per coordinate of the next frame, validation runs")
    print(f"    x_(n+1) = x_n                    {np.sqrt(np.mean(d1**2)) * SCALE:.2e}")
    print(f"    x_(n+1) = 2 x_n - x_(n-1)        {np.sqrt(np.mean(d2**2)) * SCALE:.2e}")
    R_min = jnp.asarray(x_min.reshape(7, 3))
    hessian = np.asarray(jax.hessian(
        lambda x: md.energy(x.reshape(7, 3)))(R_min.ravel()))
    u = np.asarray(md.start()).ravel() - x_min
    F = np.asarray(md.force(md.start())).ravel()
    print("  force at the start of the test run: |F - F_harm| / |F| "
          f"= {np.linalg.norm(F + hessian @ u) / np.linalg.norm(F):.2f}")
    print()

    print("=== 2. a linear recurrence with two delays ===")
    def design(Z):
        return np.concatenate([Z[:, 1:-1], Z[:, :-2],
                               np.ones_like(Z[:, 1:-1, :1])], -1).reshape(-1, 43)
    A, Y = design(Z_train), Z_train[:, 2:].reshape(-1, 21)
    W = np.linalg.lstsq(A, Y, rcond=None)[0]
    err = design(Z_valid) @ W - Z_valid[:, 2:].reshape(-1, 21)
    print(f"  one-step rms error, validation     {np.sqrt(np.mean(err**2)) * SCALE:.2e}")
    roll = [Z_test[0], Z_test[1]]
    for _ in range(n_test - 2):
        roll.append(np.concatenate([roll[-1], roll[-2], [1.0]]) @ W)
    d_lin = distance(np.array(roll), Z_test, x_min)
    e_lin, _ = energy_error(np.array(roll), x_min)
    table.append(("linear, two delays", d_lin, e_lin))
    print("  free rollout of the test run, rms distance")
    print("        t=1     t=5    t=10    t=20    t=30")
    print("    " + " ".join(f"{at(d_lin, t):7.1e}" for t in TIMES))
    print()

    print("=== 3. a gated recurrent unit on positions ===")
    n_h, length, skip, warm = 128, 40, 4, 10
    Zj = jnp.asarray(Z_train)
    rng = np.random.default_rng(0)

    def gru_loss(p, windows):
        pred = jax.vmap(lambda s: gru_forced(p, s)[1])(windows)
        return jnp.mean((pred[:, skip:] - windows[:, skip + 1:])**2)

    def gru_batches(i):
        r = rng.integers(0, Zj.shape[0], 64)
        k = rng.integers(0, Zj.shape[1] - length + 1, 64)
        return (Zj[r[:, None], k[:, None] + np.arange(length)[None]],)

    gru = adam(gru_loss, init_gru(n_h, 0), gru_batches, 6000 // f)
    H, P = jax.vmap(lambda s: gru_forced(gru, s))(jnp.asarray(Z_valid))
    H, P = np.asarray(H), np.asarray(P)
    print(f"  {n_h} hidden units, trained on windows of {length} frames")
    e = P[:, 10:] - Z_valid[:, 11:]
    print("  one-step rms error, validation,")
    print(f"    predictions 11 and later         {np.sqrt(np.mean(e**2)) * SCALE:.2e}")
    # is the velocity in the hidden state?  linear readout, fitted on
    # half of the validation runs and tested on the other half
    vel = SCALE * (Z_valid[:, 2:] - Z_valid[:, :-2]) / (2 * DELTA)          # at frames 1..
    def r2(features):
        half = features.shape[0] // 2
        a = features[:half].reshape(-1, features.shape[-1])
        b = features[half:].reshape(-1, features.shape[-1])
        a = np.concatenate([a, np.ones((len(a), 1))], 1)
        b = np.concatenate([b, np.ones((len(b), 1))], 1)
        ya, yb = vel[:half, 9:].reshape(-1, 21), vel[half:, 9:].reshape(-1, 21)
        w = np.linalg.lstsq(a, ya, rcond=None)[0]
        return 1 - np.sum((b @ w - yb)**2) / np.sum((yb - yb.mean(0))**2)
    print("  linear readout of central velocities from n = 10 (R^2)")
    print(f"    from the positions x_n alone       {r2(Z_valid[:, 10:-1]):.3f}")
    print(f"    from the hidden state h_n          {r2(H[:, 10:]):.3f}")
    roll_gru = np.asarray(jax.jit(gru_rollout, static_argnums=2)(
        gru, jnp.asarray(Z_test), warm))
    d_gru = distance(roll_gru, Z_test, x_min)
    e_gru, de_gru = energy_error(roll_gru, x_min)
    table.append(("GRU", d_gru, e_gru))
    print(f"  free rollout after {warm} true frames, rms distance")
    print("        t=1     t=5    t=10    t=20    t=30")
    print("    " + " ".join(f"{at(d_gru, t):7.1e}" for t in TIMES))
    print()

    def cell_table(names):
        print("  force               one step     t=1     t=5    t=30"
              "   energy")
        for name in names:
            force, params = models[name]
            rolls[name] = run_cell(force, params, Z_test)
            d = distance(rolls[name], Z_test, x_min)
            e, de = energy_error(rolls[name], x_min)
            key = KEYS[name]
            out["d_" + key], out["e_" + key] = d, de
            table.append(("cell: " + name, d, e))
            print(f"  {name:19s}{cell_one_step(force, params, Z_valid):9.1e} "
                  + " ".join(f"{at(d, t):7.1e}" for t in (1, 5, 30))
                  + f" {e:8.1e}")

    print("=== 4. the Verlet recurrence as a cell ===")
    exact = lambda _, z: jnp.asarray(DELTA**2 / SCALE) * md.force(
        (z * SCALE + x_min).reshape(7, 3)).ravel()
    target = float(np.std(Z_train[:, 2:] - 2 * Z_train[:, 1:-1]
                          + Z_train[:, :-2]))
    vector = lambda p, z: target * mlp(p, z)
    p_vec = fit_cell(vector, init_mlp([21, 128, 128, 21], 0), Z_train,
                     4000 // f)
    models = {"exact force": (exact, None), "network force": (vector, p_vec)}
    rolls = {}
    print("  x_(n+1) = 2 x_n - x_(n-1) + dt^2 F(x_n), dt = 0.05:")
    print("  rms error of one step on the validation runs, rms")
    print("  distance to the reference after initialization with")
    print("  first two frames, largest change of estimated Gupta energy")
    cell_table(("exact force", "network force"))
    print()

    print("=== 5. the force as the gradient of a learned energy ===")
    conservative = lambda p, z: -target * jax.grad(
        lambda y: mlp(p, y)[0])(z)
    p_con = fit_cell(conservative, init_mlp([21, 128, 128, 1], 0), Z_train,
                     4000 // f)
    D = np.asarray(jax.vmap(lambda z: pair_distances(z, x_min))(
        jnp.asarray(Z_train[::4, ::5].reshape(-1, 21))))
    mu, sd = jnp.asarray(D.mean(0)), jnp.asarray(D.std(0))
    invariant = lambda p, z: -target * jax.grad(
        lambda y: mlp(p, (pair_distances(y, x_min) - mu) / sd)[0])(z)
    p_inv = fit_cell(invariant, init_mlp([21, 128, 128, 1], 0), Z_train,
                     20000 // f)
    models["energy, coord."] = (conservative, p_con)
    models["energy, dist."] = (invariant, p_inv)
    print("  the same cell; the network returns one number, of the 21")
    print("  coordinates or of the 21 distances between the atoms")
    cell_table(("energy, coord.", "energy, dist."))
    print()

    print("=== 6. what the models were not told ===")
    rng = np.random.default_rng(3)
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    Q *= np.sign(np.linalg.det(Q))
    R_test = (Z_test * SCALE + x_min).reshape(-1, 7, 3)
    centre = R_test.mean(axis=(0, 1))
    scaled = lambda R: (R.reshape(-1, 21) - x_min) / SCALE
    rotated = scaled((R_test - centre) @ Q.T + centre)
    relabel = np.array([1, 0, 2, 3, 4, 5, 6])
    swapped = scaled(R_test[:, relabel])
    larger = (md.test_sequence(scale=2.0) - x_min) / SCALE
    tests = (("as trained", Z_test), ("rotated", rotated),
             ("atoms swapped", swapped), ("twice as far", larger))
    print("  rms distance at t = 1 and t = 5 of the free rollout of")
    print("  the test run, of the same run rotated as a whole, of the")
    print("  same run with atoms 1 and 2 relabelled, and of a run that")
    print("  starts twice as far from the minimum")
    print("                      GRU      energy, coord.  energy, dist.")
    print("                   t=1    t=5     t=1    t=5     t=1    t=5")
    for label, seq in tests:
        cols = []
        g = np.asarray(jax.jit(gru_rollout, static_argnums=2)(
            gru, jnp.asarray(seq), warm))
        cols.append(distance(g, seq, x_min))
        for name in ("energy, coord.", "energy, dist."):
            cols.append(distance(run_cell(*models[name], seq), seq, x_min))
        print(f"  {label:15s}" + " ".join(
            f"{at(d, 1):7.0e} {at(d, 5):6.0e}" for d in cols))
        if label == "twice as far":
            e2, _ = energy_error(run_cell(*models["energy, dist."], seq),
                                 x_min)
            e2x, _ = energy_error(run_cell(exact, None, seq), x_min)
            dx = distance(run_cell(exact, None, seq), seq, x_min)
    print("  twice as far, to t = 30: largest change of estimated Gupta energy")
    print(f"    energy of distances {e2:.1e}, exact force {e2x:.1e}")
    print(f"    exact force: rms distance {at(dx, 1):.0e} "
          f"(t = 1), {at(dx, 5):.0e} (t = 5)")
    print()

    print("=== 7. side by side: rms distance to the reference run ===")
    t_ff, d_ff = md.learned_force_field()
    print(" model                     t=1     t=5    t=10    t=20    t=30")
    for name, d, e in table:
        row(name, d)
    print(f" {'Chapter 14, Verlet':22s}" + " ".join(
        f"{d_ff[int(round(t / 0.01)) - 1]:7.1e}" for t in TIMES))
    print("  largest change of estimated Gupta energy along the rollout")
    for name, d, e in table:
        print(f"    {name:26s} {e:8.1e}")
    R_test = (Z_test * SCALE + x_min).reshape(-1, 7, 3)
    swing = np.sqrt(np.mean(np.sum((R_test - R_test.mean(0))**2, -1)))
    print(f"  (rms motion {swing:.3f}; independent draws from the same")
    print(f"  empirical distribution differ by {np.sqrt(2) * swing:.3f} rms)")

    out.update(d_linear=d_lin, d_gru=d_gru, e_gru=de_gru, t_ff=t_ff,
               d_ff=d_ff)
    np.savez("cluster_sequences.npz", **out)
    return models, (Z_train, Z_valid, Z_test, x_min)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
