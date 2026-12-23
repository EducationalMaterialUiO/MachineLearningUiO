"""Attention on the seven-atom cluster of Chapter 14: the experiments of
the section "Attention over time or over atoms" of Chapter 13.

The data and the task are those of Chapter 11 (cluster_sequences.py in
BookPrograms/chapter11_recurrent_networks): positions sampled at intervals
of 0.05, predict the next frame, then roll the model out on its own
predictions along the run of Section 14.5.  The tokens can be chosen in
two ways.

  1. frames as tokens: the transformer block of Chapter 13 reads the
     last K frames; how many does it need, and where does it look?
  2. atoms as tokens: attention between the seven atoms, with scores
     that depend on the distance between them, gives an energy; minus
     its gradient is the force in the Verlet cell of Chapter 11
  3. what the two models were not told: a rotated cluster, relabelled
     atoms, a larger amplitude
  4. side by side with the models of Chapters 11 and 14

Run:  python3 cluster_attention.py > cluster_attention.txt   (about six
minutes on two cores; --quick trains for a tenth of the steps).
Writes cluster_attention.npz, read by BookFigures/ch13_cluster_figure.py.
"""
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chapter14_graph_networks"))
sys.path.insert(0, str(HERE.parent / "chapter11_recurrent_networks"))
import cluster_md as md
import cluster_sequences as cs

DELTA, SCALE, TIMES = cs.DELTA, cs.SCALE, cs.TIMES
D_MODEL, HEADS = 64, 2


def dense(rng, m, n, scale=1.0):
    return jnp.asarray(scale * rng.standard_normal((m, n)) / np.sqrt(m))


def layer_norm(x, gain, bias):
    """Layer normalisation across the features of each token."""
    mean = x.mean(-1, keepdims=True)
    return gain * (x - mean) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5) + bias


# ------------------------------------------------- 1. frames as tokens
def init_frames(context, seed, d=D_MODEL, blocks=2):
    rng = np.random.default_rng(seed)
    p = {"embed": dense(rng, 21, d), "position": dense(rng, context, d, 0.3),
         "readout": dense(rng, d, 21, 0.1), "c": jnp.zeros(21), "blocks": []}
    for _ in range(blocks):
        p["blocks"].append({
            "Q": dense(rng, d, d), "K": dense(rng, d, d),
            "V": dense(rng, d, d), "O": dense(rng, d, d, 0.5),
            "W1": dense(rng, d, 2 * d), "b1": jnp.zeros(2 * d),
            "W2": dense(rng, 2 * d, d, 0.5), "b2": jnp.zeros(d),
            "g1": jnp.ones(d), "be1": jnp.zeros(d),
            "g2": jnp.ones(d), "be2": jnp.zeros(d)})
    return p


def frames_model(p, window):
    """window: the last K frames, oldest first.  Returns the next frame
    and the attention matrices (heads, K, K) of every block."""
    x = window @ p["embed"] + p["position"]
    n, d = x.shape
    d_k = d // HEADS
    maps = []
    for b in p["blocks"]:
        y = layer_norm(x, b["g1"], b["be1"])
        q = (y @ b["Q"]).reshape(n, HEADS, d_k)
        k = (y @ b["K"]).reshape(n, HEADS, d_k)
        v = (y @ b["V"]).reshape(n, HEADS, d_k)
        A = jax.nn.softmax(
            jnp.einsum("ihd,jhd->hij", q, k) / jnp.sqrt(d_k), axis=-1)
        x = x + jnp.einsum("hij,jhd->ihd", A, v).reshape(n, d) @ b["O"]
        y = layer_norm(x, b["g2"], b["be2"])
        x = x + jax.nn.gelu(y @ b["W1"] + b["b1"]) @ b["W2"] + b["b2"]
        maps.append(A)
    return window[-1] + x[-1] @ p["readout"] + p["c"], maps


def fit_frames(context, Z_train, steps, seed=0):
    Zj = jnp.asarray(Z_train)
    rng = np.random.default_rng(seed)

    def loss(p, windows, target):
        pred = jax.vmap(lambda w: frames_model(p, w)[0])(windows)
        return jnp.mean((pred - target)**2)

    def batches(i):
        r = rng.integers(0, Zj.shape[0], 128)
        k = rng.integers(0, Zj.shape[1] - context, 128)
        w = Zj[r[:, None], k[:, None] + np.arange(context + 1)[None]]
        return w[:, :context], w[:, context]

    return cs.adam(loss, init_frames(context, seed), batches, steps,
                   gamma=1e-3)


def frames_rollout(p, seq, context):
    def step(window, _):
        nxt = frames_model(p, window)[0]
        return jnp.concatenate([window[1:], nxt[None]]), nxt
    tail = jax.lax.scan(step, seq[:context], None,
                        length=seq.shape[0] - context)[1]
    return jnp.concatenate([seq[:context], tail])


# -------------------------------------------------- 2. atoms as tokens
N_BASIS, WIDTH = 12, 0.12
CENTRES = jnp.linspace(0.8, 2.1, N_BASIS)
OFF = 1.0 - jnp.eye(7)


def init_atoms(seed, d=32, blocks=1):
    rng = np.random.default_rng(seed)
    p = {"embed": dense(rng, N_BASIS, d), "out1": dense(rng, d, d),
         "b_out": jnp.zeros(d), "out2": dense(rng, d, 1), "blocks": []}
    for _ in range(blocks):
        p["blocks"].append({
            "Q": dense(rng, d, d), "K": dense(rng, d, d),
            "G": dense(rng, N_BASIS, HEADS),
            "V": dense(rng, d + N_BASIS, d), "O": dense(rng, d, d, 0.5),
            "W1": dense(rng, d, 2 * d), "b1": jnp.zeros(2 * d),
            "W2": dense(rng, 2 * d, d, 0.5), "b2": jnp.zeros(d)})
    return p


def radial(R):
    """Distances (7, 7) and Gaussians of them (7, 7, N_BASIS); the
    diagonal is removed."""
    diff = R[:, None] - R[None]
    dist = jnp.sqrt(jnp.sum(diff**2, axis=-1) + jnp.eye(7))
    basis = jnp.exp(-(dist[..., None] - CENTRES)**2 / (2 * WIDTH**2))
    return dist, basis * OFF[..., None]


def atoms_energy(p, R, with_maps=False):
    """One token per atom.  The score of atom j for atom i is the scaled dot
    product plus a learned function of their
    distance; the value carries the distance as well."""
    _, e = radial(R)
    x = jnp.tanh(e.sum(axis=1) @ p["embed"])
    d = x.shape[1]
    d_k = d // HEADS
    maps = []
    for b in p["blocks"]:
        q = (x @ b["Q"]).reshape(7, HEADS, d_k)
        k = (x @ b["K"]).reshape(7, HEADS, d_k)
        score = (jnp.einsum("ihd,jhd->hij", q, k) / jnp.sqrt(d_k)
                 + jnp.einsum("ijb,bh->hij", e, b["G"]))
        A = jax.nn.softmax(jnp.where(OFF[None] > 0, score, -1e9), axis=-1)
        pair = jnp.concatenate([jnp.broadcast_to(x[None], (7, 7, d)), e], -1)
        v = (pair @ b["V"]).reshape(7, 7, HEADS, d_k)
        x = x + jnp.einsum("hij,ijhd->ihd", A, v).reshape(7, d) @ b["O"]
        x = x + jnp.tanh(x @ b["W1"] + b["b1"]) @ b["W2"] + b["b2"]
        maps.append(A)
    energy = jnp.sum(jnp.tanh(x @ p["out1"] + p["b_out"]) @ p["out2"])
    return (energy, maps) if with_maps else energy


# ----------------------------------------------------------------------
def main(quick=False):
    f = 10 if quick else 1
    Z_train, Z_valid, Z_test, x_min = cs.load()
    out = {"t": DELTA * np.arange(Z_test.shape[0])}
    to_R = lambda z: (z * SCALE + x_min).reshape(7, 3)

    print("=== 1. frames as tokens ===")
    print("  two transformer blocks, d = 64, two heads; the last")
    print("  K frames in, the next frame out")
    print("   K   one step     t=1     t=5   attention of the newest")
    print("                                  frame, newest first")
    frames = {}
    for context in (1, 2, 4):
        p = fit_frames(context, Z_train, 4000 // f)
        idx = np.arange(Z_valid.shape[1] - context)
        w = jnp.asarray(Z_valid[:, idx[:, None]
                                + np.arange(context + 1)[None]])
        w = w.reshape(-1, context + 1, 21)
        pred, maps = jax.jit(jax.vmap(lambda u: frames_model(p, u)))(
            w[:, :context])
        one = float(jnp.sqrt(jnp.mean((pred - w[:, context])**2))) * SCALE
        look = np.asarray(maps[-1].mean(axis=(0, 1))[-1])[::-1]
        roll = np.asarray(jax.jit(frames_rollout, static_argnums=2)(
            p, jnp.asarray(Z_test), context))
        d = cs.distance(roll, Z_test, x_min)
        frames[context] = (p, d)
        print(f"   {context}   {one:8.1e} {cs.at(d, 1):7.1e} "
              f"{cs.at(d, 5):7.1e}   "
              + " ".join(f"{a:.2f}" for a in look))
        out[f"d_frames{context}"] = d
        out[f"look{context}"] = look
    print("  (attention in the second block, mean over heads and over")
    print("  the validation windows)")
    print()

    print("=== 2. atoms as tokens ===")
    target = float(np.std(Z_train[:, 2:] - 2 * Z_train[:, 1:-1]
                          + Z_train[:, :-2]))
    force = lambda p, z: -target * jax.grad(
        lambda y: atoms_energy(p, to_R(y)))(z)
    p_atoms = cs.fit_cell(force, init_atoms(0), Z_train, 6000 // f)
    n_par = sum(int(np.size(v)) for v in jax.tree_util.tree_leaves(p_atoms))
    roll = cs.run_cell(force, p_atoms, Z_test)
    d_atoms = cs.distance(roll, Z_test, x_min)
    e_atoms, de_atoms = cs.energy_error(roll, x_min)
    out.update(d_atoms=d_atoms, e_atoms=de_atoms)
    print("  one block, d = 32, two heads; the output is an energy and")
    print("  the force of the Verlet cell is minus its gradient")
    print(f"  parameters                          {n_par}")
    print(f"  one-step rms error, validation      "
          f"{cs.cell_one_step(force, p_atoms, Z_valid):.1e}")
    print("  free rollout of the test run, rms distance")
    print("        t=1     t=5    t=10    t=20    t=30")
    print("    " + " ".join(f"{cs.at(d_atoms, t):7.1e}" for t in TIMES))
    print(f"  largest change of estimated energy  {e_atoms:.1e}")
    # where does an atom look?
    R_some = jnp.asarray((Z_test[::20] * SCALE + x_min).reshape(-1, 7, 3))
    maps = jax.vmap(lambda R: atoms_energy(p_atoms, R, True)[1][0])(R_some)
    dist = np.asarray(jax.vmap(lambda R: radial(R)[0])(R_some))
    near = (dist < 1.2) & (np.asarray(OFF) > 0)
    share = np.asarray(maps) * near[:, None]
    print("  attention on the neighbours closer than 1.2 "
          f"({near.sum() / near.shape[0] / 7:.1f} of the six")
    print("  other atoms on average): "
          + ", ".join(f"head {h + 1} {share[:, h].sum(-1).mean():.2f}"
                      for h in range(HEADS)))
    out.update(attention=np.asarray(maps).mean(0), distances=dist.mean(0))
    print()

    print("=== 3. what the two models were not told ===")
    rng = np.random.default_rng(3)
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    Q *= np.sign(np.linalg.det(Q))
    R_test = (Z_test * SCALE + x_min).reshape(-1, 7, 3)
    centre = R_test.mean(axis=(0, 1))
    scaled = lambda R: (R.reshape(-1, 21) - x_min) / SCALE
    tests = (("as trained", Z_test),
             ("rotated", scaled((R_test - centre) @ Q.T + centre)),
             ("atoms swapped", scaled(R_test[:, [1, 0, 2, 3, 4, 5, 6]])),
             ("twice as far", (md.test_sequence(scale=2.0) - x_min) / SCALE))
    print("  rms distance of the free rollout, as in Chapter 11")
    print("                   frames, K = 2     atoms as tokens")
    print("                   t=1     t=5       t=1     t=5")
    for label, seq in tests:
        a = cs.distance(np.asarray(jax.jit(frames_rollout, static_argnums=2)(
            frames[2][0], jnp.asarray(seq), 2)), seq, x_min)
        b = cs.distance(cs.run_cell(force, p_atoms, seq), seq, x_min)
        print(f"  {label:15s}{cs.at(a, 1):7.0e} {cs.at(a, 5):7.0e}   "
              f"{cs.at(b, 1):7.0e} {cs.at(b, 5):7.0e}")
        if label == "twice as far":
            e2, _ = cs.energy_error(cs.run_cell(force, p_atoms, seq), x_min)
    print("  twice as far, atoms as tokens: largest change of the")
    print(f"  estimated energy to t = 30: {e2:.1e}")
    print()

    print("=== 4. side by side: rms distance to the reference run ===")
    print(" model                     t=1     t=5    t=10    t=20    t=30")
    cs.row("frames as tokens, K=2", frames[2][1])
    cs.row("atoms as tokens", d_atoms)
    archive = HERE.parent / "chapter11_recurrent_networks" / \
        "cluster_sequences.npz"
    if archive.exists():
        with np.load(archive) as old:
            cs.row("Chapter 11: GRU", old["d_gru"])
            cs.row("  energy, distances", old["d_dist"])
            cs.row("  exact force in cell", old["d_exact"])
    t_ff, d_ff = md.learned_force_field()
    print(f" {'Chapter 14, Verlet':22s}" + " ".join(
        f"{d_ff[int(round(t / 0.01)) - 1]:7.1e}" for t in TIMES))
    np.savez("cluster_attention.npz", **out)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
