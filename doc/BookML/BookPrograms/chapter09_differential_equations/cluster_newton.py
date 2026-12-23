"""Newton's equations for the seven-atom cluster of Chapter 14, solved
with a network as the solution: the experiments of the section "A network
as the solution, or a network in the equation" of Chapter 9.

The cluster, its energy and its starting point are those of the
molecular-dynamics run of Section 14.5 (module cluster_md.py in
BookPrograms/chapter14_graph_networks).  Here the forces are exact and the
question is how the equations of motion are integrated:

  1. the cluster as a system of ordinary differential equations;
  2. the velocity Verlet scheme and its convergence;
  3. how fast two neighbouring trajectories separate;
  4. the harmonic approximation, which is the exact solution of the
     linearised equations;
  5. a network as the solution, on sixty time intervals, with initial
     position and velocity built into the trial function;
  6. all of them next to the run of Chapter 14, in which the integrator
     is exact enough and the forces come from a graph network.

Run:  python3 cluster_newton.py > cluster_newton.txt   (ten minutes on two
cores; --quick shortens the training); writes cluster_newton.npz for
BookFigures/ch09_cluster_figure.py.
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers
from jax.flatten_util import ravel_pytree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "chapter14_graph_networks"))
import cluster_md as md

T_END = 30.0
TIMES = (1, 5, 10, 20, 30)
DT_REF = 0.00125


def at(traj, t, dt):
    """The frame of a stored trajectory at time t."""
    index = int(round(t / dt))
    if not 1 <= index <= len(traj) or not np.isclose(index * dt, t):
        raise ValueError("time is outside the sampled grid")
    return traj[index - 1]


# ----------------------------------------------------------------------
# 5. A network as the solution
# ----------------------------------------------------------------------
def init_mlp(sizes, seed):
    rng = np.random.default_rng(seed)
    return [(jnp.asarray(rng.standard_normal((m, n)) / np.sqrt(m)),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def mlp(params, x):
    for W, b in params[:-1]:
        x = jnp.tanh(x @ W + b)
    return x @ params[-1][0] + params[-1][1]


def trial(R0, V0, width):
    """r(params, s) on 0 <= s <= width with r(0) = R0 and r'(0) = V0 for
    every value of the parameters.  The acceleration at s = 0 is taken
    from the equation, so the network only has to supply the s^3 term."""
    A0 = md.force(R0)

    def r(params, s):
        tau = s / width
        z = jnp.array([2 * tau - 1, jnp.sin(jnp.pi * tau),
                       jnp.cos(jnp.pi * tau)])
        return (R0 + V0 * s + 0.5 * A0 * s**2
                + s**3 * mlp(params, z).reshape(7, 3))
    return r


def residual(r, params, s):
    """rho = r'' - F(r), by automatic differentiation in time."""
    velocity = jax.jacfwd(lambda s: r(params, s))
    return jax.jacfwd(velocity)(s) - md.force(r(params, s))


def solve_interval(R0, V0, width, params, adam, lbfgs, n_col=64):
    """Minimise the mean squared residual on one interval; return the new
    parameters, the state at its end, and residual norms on fresh
    points."""
    r = trial(R0, V0, width)
    s_col = jnp.asarray((np.arange(n_col) + 0.5) * width / n_col)

    def loss(params, s):
        rho = jax.vmap(lambda si: residual(r, params, si))(s)
        return jnp.mean(jnp.sum(rho**2, axis=(1, 2)))

    init, update, get = optimizers.adam(2e-3)

    @jax.jit
    def step(i, state):
        return update(i, jax.grad(loss)(get(state), s_col), state)

    state = init(params)
    for i in range(adam):
        state = step(i, state)
    flat, unravel = ravel_pytree(get(state))
    vg = jax.jit(jax.value_and_grad(lambda z: loss(unravel(z), s_col)))

    def fun(z):
        value, grad = vg(jnp.asarray(z))
        return float(value), np.array(grad, dtype=float, copy=True)

    result = minimize(fun, np.asarray(flat), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=lbfgs, maxfun=3 * lbfgs,
                                   ftol=0.0, gtol=1e-12, maxcor=30))
    params = unravel(jnp.asarray(result.x))
    fresh = jnp.asarray((np.arange(4 * n_col) + 0.5) * width / (4 * n_col))
    rho = jax.vmap(lambda si: residual(r, params, si))(fresh)
    norm = np.sqrt(np.sum(np.asarray(rho)**2, axis=(1, 2)))   # |rho(s)|
    R1 = r(params, width)
    V1 = jax.jacfwd(lambda s: r(params, s))(width)
    return params, R1, V1, norm


def network_solution(R0, width=0.5, adam=1000, lbfgs=2000, hidden=64):
    """March over [0, T_END]: every interval starts from the position and
    velocity at which the previous one ended."""
    params = init_mlp([3, hidden, hidden, 21], 0)
    R, V = R0, jnp.zeros_like(R0)
    ends, positions, velocities, integral = [], [], [], [0.0]
    for k in range(int(round(T_END / width))):
        params, R, V, norm = solve_interval(R, V, width, params, adam, lbfgs)
        ends.append((k + 1) * width)
        positions.append(np.asarray(R))
        velocities.append(np.asarray(V))
        integral.append(integral[-1] + norm.mean() * width)
    return (np.array(ends), np.array(positions), np.array(velocities),
            np.array(integral[1:]))


# ----------------------------------------------------------------------
def main(quick=False):
    budget = dict(adam=100, lbfgs=100, hidden=32) if quick else {}
    R0 = md.start()
    R_min = md.minimum()
    omega, modes = md.normal_modes(R_min)
    ref, ref_v = md.trajectory(R0, T_END, dt=DT_REF)

    print("=== 1. the cluster as a system of differential equations ===")
    print("  seven atoms, 21 coordinates, 42 first-order equations")
    print(f"  energy at the minimum            : {float(md.energy(R_min)):.4f}")
    print(f"  energy at the start, at rest     : {float(md.energy(R0)):.4f}")
    print(f"  vibration frequencies            : {omega.min():.2f} to "
          f"{omega.max():.2f}")
    print(f"  periods                          : {2 * np.pi / omega.max():.2f} "
          f"to {2 * np.pi / omega.min():.2f}")
    mean = ref.mean(axis=0)
    swing = float(np.sqrt(np.mean(np.sum((ref - mean)**2, -1))))
    print(f"  rms distance of an atom from its mean position: {swing:.4f}")
    print()

    print("=== 2. velocity Verlet ===")
    print(f"  rms distance to the run with dt = {DT_REF}, and the")
    print("  standard deviation of the total energy")
    print("      dt     t=1      t=5     t=10     t=20     t=30   energy")
    verlet = {}
    for dt in (0.02, 0.01, 0.005, 0.0025):
        tic = time.perf_counter()
        R, V = md.trajectory(R0, T_END, dt=dt)
        seconds = time.perf_counter() - tic
        verlet[dt] = (R, V, seconds)
        d = [md.rms_distance(at(R, t, dt), at(ref, t, DT_REF)) for t in TIMES]
        print(f"   {dt:6.4f} " + " ".join(f"{v:8.1e}" for v in d)
              + f" {md.total_energy(R, V).std():8.1e}")
    print()

    print("=== 3. how fast neighbouring trajectories separate ===")
    print("  two Verlet runs (dt = 0.0025), initial rms gap 1e-8:")
    print("  their distance, in units of 1e-8")
    print("   start                    t=1     t=5    t=10    t=20    t=30")
    rng = np.random.default_rng(0)
    # Hold the perturbation direction fixed across amplitudes.
    kick = rng.normal(size=(7, 3))
    kick *= 1e-8 / np.sqrt(np.mean(np.sum(kick**2, -1)))
    growth = {}
    for scale, label in ((1.0, "as in Chapter 14"), (2.0, "twice as far")):
        Rs = R_min + scale * (R0 - R_min)
        a, _ = md.trajectory(Rs, T_END, dt=0.0025)
        b, _ = md.trajectory(Rs + jnp.asarray(kick), T_END, dt=0.0025)
        growth[scale] = md.rms_distance(a, b) / 1e-8
        print(f"   {label:20s} " + " ".join(
            f"{at(growth[scale], t, 0.0025):7.1e}" for t in TIMES))
    Rs = R_min + 2.0 * (R0 - R_min)
    a, _ = md.trajectory(Rs, T_END, dt=0.01)
    b, _ = md.trajectory(Rs, T_END, dt=DT_REF)
    d = [md.rms_distance(at(a, t, 0.01), at(b, t, DT_REF)) for t in TIMES]
    print("  twice as far: velocity Verlet with dt = 0.01 against")
    print(f"  dt = {DT_REF}, rms distance")
    print("   " + 21 * " " + " ".join(f"{v:7.1e}" for v in d))
    print()

    print("=== 4. the harmonic approximation ===")
    u0 = np.asarray(R0 - R_min).ravel()
    amplitude = modes.T @ u0
    rigid = u0 - modes @ amplitude            # no restoring force
    t_ref = DT_REF * np.arange(1, ref.shape[0] + 1)
    harmonic = (np.asarray(R_min).ravel() + rigid
                + (np.cos(np.outer(t_ref, omega)) * amplitude) @ modes.T)
    harmonic = harmonic.reshape(-1, 7, 3)
    d_harm = md.rms_distance(harmonic, ref)
    print("  fifteen normal modes with the amplitudes of the start;")
    print("  rms distance to the reference")
    print("       t=1     t=5    t=10    t=20    t=30")
    print("   " + " ".join(f"{at(d_harm, t, DT_REF):7.1e}" for t in TIMES))
    print()

    print("=== 5. a network as the solution ===")
    tic = time.perf_counter()
    ends, R_net, V_net, integral = network_solution(R0, **budget)
    net_seconds = time.perf_counter() - tic
    exact = np.array([at(ref, t, DT_REF) for t in ends])
    d_net = md.rms_distance(R_net, exact)
    e_net = md.total_energy(R_net, V_net)
    e0 = float(md.energy(R0))
    print(f"  {len(ends)} intervals of length {ends[0]:.1f}, one network of two")
    print("  hidden layers carried from interval to interval")
    print("      t   rms distance   energy - E(0)   int |rho|   /omega_min")
    for t in TIMES:
        k = int(np.argmin(np.abs(ends - t)))
        print(f"   {t:4d} {d_net[k]:14.1e} {e_net[k] - e0:15.1e} "
              f"{integral[k]:11.1e} {integral[k] / omega.min():12.1e}")
    print(f"  Euclidean error of all 21 coordinates at t = 30: "
          f"{np.sqrt(7) * d_net[-1]:.1e}")
    f_ref = np.asarray(jax.vmap(md.force)(jnp.asarray(ref[::40])))
    print(f"  mean |rho| {integral[-1] / T_END:.1e}, mean |F| on the "
          f"reference {np.sqrt(np.sum(f_ref**2, axis=(1, 2))).mean():.2f}")
    print(f"  wall-clock time: {net_seconds / 60:.1f} minutes")
    print()

    print("=== 6. side by side: rms distances, reference as indicated ===")
    t_ff, d_ff = md.learned_force_field()
    Rv, Vv, verlet_seconds = verlet[0.01]
    rows = (("harmonic approximation", [at(d_harm, t, DT_REF) for t in TIMES]),
            ("network as solution",
             [d_net[int(np.argmin(np.abs(ends - t)))] for t in TIMES]),
            ("Verlet, dt = 0.01",
             [md.rms_distance(at(Rv, t, 0.01), at(ref, t, DT_REF))
              for t in TIMES]),
            ("Verlet, network forces",
             [d_ff[int(round(t / 0.01)) - 1] for t in TIMES]))
    print(" method                     t=1     t=5    t=10    t=20    t=30")
    for name, values in rows:
        print(f" {name:23s}" + " ".join(f"{v:7.1e}" for v in values))
    print("  (network forces: both runs use dt = 0.01, graph network")
    print("  trained on clusters of three to six atoms)")
    print(f"  seconds: Verlet with dt = 0.01: {verlet_seconds:.2f}; "
          f"network solution: {net_seconds:.0f}")

    np.savez("cluster_newton.npz", t_ref=t_ref[7::8], d_harm=d_harm[7::8],
             ends=ends, d_net=d_net, e_net=e_net - e0, integral=integral,
             t_verlet=0.01 * np.arange(1, Rv.shape[0] + 1),
             d_verlet=md.rms_distance(Rv, ref[7::8]),
             e_verlet=md.total_energy(Rv, Vv) - e0,
             t_ff=t_ff, d_ff=d_ff, omega=omega, swing=swing,
             t_growth=0.0025 * np.arange(1, len(growth[1.0]) + 1),
             growth_1=growth[1.0], growth_2=growth[2.0])


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
