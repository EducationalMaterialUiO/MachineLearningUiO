"""A wave packet meets a barrier: the experiments of the section "An
extended example: quantum tunnelling" of Chapter 9.

The time-dependent Schroedinger equation (hbar = m = 1)

    i psi_t = -psi_xx / 2 + V(x) psi,   psi(0, t) = psi(L, t) = 0,

with a rectangular barrier of height V0 on a < x < b and a Gaussian packet
of mean momentum k0 as initial state, is solved

  1. by exact propagation of the finite-difference Hamiltonian, and by the
     Crank-Nicolson and forward Euler schemes;
  2. (the same reference, analysed) through the stationary transmission
     coefficient averaged over the momenta in the packet;
  3. by an ordinary network fitted to values of the reference solution;
  4. by physics-informed networks: one network for all times with plain
     and with physically motivated inputs, and a sequence of networks on
     ten time intervals;
  5. together with an error bound computed from the residual alone.

JAX supplies all derivatives, as in pinn_extensions.py.

Run:  python3 tunnelling.py > tunnelling.txt      (about forty minutes on
two cores; --quick runs everything with a small budget in two minutes;
it also writes tunnelling.npz for BookFigures/ch09_tunnelling_figures.py)
"""
import sys
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.optimize import minimize

import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers
from jax.flatten_util import ravel_pytree

jax.config.update("jax_enable_x64", True)


def trapezoid(y, x, axis=-1):
    """The trapezoidal rule (numpy.trapezoid is new in NumPy 2)."""
    y = np.moveaxis(np.asarray(y), axis, -1)
    return np.sum(0.5 * (y[..., 1:] + y[..., :-1]) * np.diff(x), axis=-1)

# ----------------------------------------------------------------------
# The problem
# ----------------------------------------------------------------------
L, T_END = 10.0, 1.0            # box and final time
A, B, V0 = 4.0, 5.0, 20.0       # the barrier
X0, K0, SIGMA = 2.0, 5.0, 0.5   # the packet
E0 = K0**2 / 2                  # its central energy, 12.5 < V0
WALL = 0.5                      # range of the wall factor
SEED = 2026


def wall(x, xp=jnp):
    """Vanishes at both walls and is one, to four digits, for 2 < x < 8."""
    return xp.tanh(x / WALL) * xp.tanh((L - x) / WALL)


def _packet(x, xp):
    return wall(x, xp) * xp.exp(-(x - X0)**2 / (4 * SIGMA**2)
                               + 1j * K0 * (x - X0))


_x = np.linspace(0, L, 20001)
_NORM = np.sqrt(trapezoid(np.abs(_packet(_x, np))**2, _x))


def psi_start(x, xp=jnp):
    """The initial state: a Gaussian packet times the wall factor."""
    return _packet(x, xp) / _NORM


def potential(x):
    return V0 * ((x > A) & (x < B))


# ----------------------------------------------------------------------
# 1. Finite differences
# ----------------------------------------------------------------------
def hamiltonian(nx):
    """Grid, diagonal and off-diagonal of the second-order Hamiltonian on
    the interior nodes.  A node on a barrier edge gets half the height."""
    x = np.linspace(0, L, nx)
    h = x[1] - x[0]
    V = V0 * ((x > A) & (x < B)).astype(float)
    V[np.isclose(x, A) | np.isclose(x, B)] = V0 / 2
    return x, 1 / h**2 + V[1:-1], np.full(nx - 3, -0.5 / h**2)


def exact_propagation(nx, times):
    """exp(-i H t) psi_0 from the eigenvectors of H: no error in time."""
    x, diag, off = hamiltonian(nx)
    values, vectors = eigh_tridiagonal(diag, off)
    c = vectors.T @ psi_start(x, np)[1:-1]
    out = np.zeros((len(times), nx), complex)
    out[:, 1:-1] = (np.exp(-1j * np.outer(times, values)) * c) @ vectors.T
    return x, out


def crank_nicolson(nx, dt, t_end=T_END):
    x, diag, off = hamiltonian(nx)
    u = psi_start(x, np)[1:-1]
    steps = int(round(t_end / dt))
    z = 0.5j * dt
    band = np.zeros((3, len(diag)), complex)
    band[0, 1:], band[1], band[2, :-1] = z * off, 1 + z * diag, z * off
    for _ in range(steps):
        rhs = (1 - z * diag) * u
        rhs[:-1] -= z * off * u[1:]
        rhs[1:] -= z * off * u[:-1]
        u = solve_banded((1, 1), band, rhs)
    return x, np.concatenate([[0], u, [0]])


def forward_euler(nx, dt, t_end=T_END):
    x, diag, off = hamiltonian(nx)
    u = psi_start(x, np)[1:-1]
    for _ in range(int(round(t_end / dt))):
        Hu = diag * u
        Hu[:-1] += off * u[1:]
        Hu[1:] += off * u[:-1]
        u = u - 1j * dt * Hu
    return x, np.concatenate([[0], u, [0]])


def l2(u, x):
    return float(np.sqrt(trapezoid(np.abs(u)**2, x)))


def right_of_barrier(u, x):
    """The probability of finding the particle beyond the barrier."""
    m = x >= B
    return trapezoid(np.abs(u[..., m])**2, x[m], axis=-1)


# ----------------------------------------------------------------------
# 2. Stationary scattering
# ----------------------------------------------------------------------
def transmission(E):
    """|t(E)|^2 of the rectangular barrier, below and above its top."""
    kappa = np.sqrt(2 * (V0 - E).astype(complex))
    s2 = np.sinh(kappa * (B - A))**2
    return 1 / (1 + (V0**2 * s2 / (4 * E * (V0 - E))).real)


def momentum_distribution(n=2**16, k_max=14.0):
    """|phi(k)|^2 of the initial state on a grid of positive momenta."""
    x = np.linspace(0, L, 4001)
    k = np.linspace(0.02, k_max, 1400)
    phi = trapezoid(psi_start(x, np)[None, :]
                       * np.exp(-1j * np.outer(k, x)), x, axis=1)
    weight = np.abs(phi)**2
    return k, weight / trapezoid(weight, k)


# ----------------------------------------------------------------------
# The network
# ----------------------------------------------------------------------
def init_mlp(sizes, seed):
    rng = np.random.default_rng(seed)
    return [(jnp.asarray(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n))),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


N_INPUTS = {"plain": 2, "physics": 8}
BUMP = 0.3


def inputs(x, tau, kind):
    """What the network sees.  'plain': position and time, scaled.
    'physics' adds the carrier wave and, for each barrier edge c, two
    functions of (x - c)_+ whose second derivative jumps at c, as that of
    the wave function does, while the first stays continuous."""
    if kind == "plain":
        return jnp.array([2 * x / L - 1, tau])
    phase = K0 * (x - X0)
    sa, sb = jnp.maximum(x - A, 0.0), jnp.maximum(x - B, 0.0)
    return jnp.array([2 * x / L - 1, tau, jnp.sin(phase), jnp.cos(phase),
                      sa**2 / L, sb**2 / L,
                      (sa / BUMP)**2 * jnp.exp(-sa / BUMP),
                      (sb / BUMP)**2 * jnp.exp(-sb / BUMP)])


def make_psi(kind, t0, t1):
    """psi(params, x, t) on the time interval [t0, t1]: two real outputs
    make a complex amplitude; the wall factor enforces the boundary
    conditions; with 'physics' the phase exp(-i E0 t) is factored out."""
    def psi(params, x, t):
        h = inputs(x, 2 * (t - t0) / (t1 - t0) - 1, kind)
        for W, b in params[:-1]:
            h = jnp.tanh(h @ W + b)
        u, v = h @ params[-1][0] + params[-1][1]
        phase = jnp.exp(-1j * E0 * t) if kind == "physics" else 1.0
        return phase * wall(x) * (u + 1j * v) / jnp.sqrt(L)
    return psi


def residual(psi, params, x, t):
    """r = i psi_t + psi_xx / 2 - V psi, by automatic differentiation."""
    f = lambda x, t: psi(params, x, t)
    return (1j * jax.jacfwd(f, 1)(x, t)
            + 0.5 * jax.jacfwd(jax.jacfwd(f, 0), 0)(x, t)
            - potential(x) * f(x, t))


def on_grid(psi, params, x, t):
    f = jax.jit(jax.vmap(lambda tt: jax.vmap(
        lambda xx: psi(params, xx, tt))(jnp.asarray(x))))
    return np.asarray(f(jnp.asarray(t)))


def collocation(n, t0, t1, seed):
    """Random points, a third of them in each region of constant potential,
    with weights that restore the uniform average over the box."""
    rng = np.random.default_rng(seed)
    counts = [n // 3, n // 3, n - 2 * (n // 3)]
    xs, ws = [], []
    for lo, hi, count in zip((0.0, A, B), (A, B, L), counts):
        xs.extend(rng.uniform(lo + 1e-8, hi - 1e-8, count))
        ws.extend([n * (hi - lo) / (L * count)] * count)
    return (jnp.asarray(xs), jnp.asarray(rng.uniform(t0, t1, n)),
            jnp.asarray(ws))


def minimise(loss, params, adam, lbfgs, batches):
    """Adam on changing batches, then L-BFGS on a fixed one.  `loss(params,
    batch)` returns a scalar; `batches(i)` returns the batch of step i."""
    init, update, get = optimizers.adam(1e-3)

    @jax.jit
    def step(i, state, batch):
        return update(i, jax.grad(loss)(get(state), batch), state)

    state = init(params)
    for i in range(adam):
        if i % 100 == 0:
            batch = batches(i)
        state = step(i, state, batch)
    params = get(state)
    if lbfgs:
        flat, unravel = ravel_pytree(params)
        fixed = batches(-1)
        vg = jax.jit(jax.value_and_grad(lambda z: loss(unravel(z), fixed)))

        def fun(z):
            value, grad = vg(jnp.asarray(z))
            return float(value), np.asarray(grad, dtype=float)

        result = minimize(fun, np.asarray(flat), jac=True, method="L-BFGS-B",
                          options=dict(maxiter=lbfgs, maxfun=3 * lbfgs,
                                       ftol=0.0, gtol=1e-10, maxcor=30))
        params = unravel(jnp.asarray(result.x))
    return params


# ----------------------------------------------------------------------
# 4. Physics-informed networks
# ----------------------------------------------------------------------
X_IC = jnp.linspace(0, L, 401)


def pde_loss(psi, params, points):
    """L <|r|^2> / E0^2: the squared L2 norm of the residual in units of
    the central energy, estimated on the collocation points."""
    xs, ts, w = points
    r = jax.vmap(lambda x, t: residual(psi, params, x, t))(xs, ts)
    return L * jnp.mean(w * jnp.abs(r / E0)**2)


def train_pinn(kind, n_slabs, adam, adam_later, lbfgs, n_col, width=48,
               seed=SEED, weight=20.0, report=None):
    """A sequence of networks, one per time interval; each starts from the
    weights of its predecessor and takes its initial values from it."""
    params = init_mlp([N_INPUTS[kind], width, width, 2], seed)
    target = psi_start(X_IC)
    edges = np.linspace(0, T_END, n_slabs + 1)
    slabs = []
    for s in range(n_slabs):
        t0, t1 = float(edges[s]), float(edges[s + 1])
        psi = make_psi(kind, t0, t1)

        def loss(params, batch, psi=psi, t0=t0):
            points, target = batch
            start = jax.vmap(lambda x: psi(params, x, t0))(X_IC)
            return (pde_loss(psi, params, points)
                    + weight * L * jnp.mean(jnp.abs(start - target)**2))

        def batches(i, t0=t0, t1=t1, s=s, target=target):
            size = n_col if i >= 0 else 2 * n_col
            return collocation(size, t0, t1, seed + 10000 * s + i), target

        params = minimise(loss, params, adam if s == 0 else adam_later,
                          lbfgs, batches)
        slabs.append((t0, t1, psi, params))
        target = jax.vmap(lambda x: psi(params, x, t1))(X_IC)
        if report:
            report(s, slabs)
    return slabs


def evaluate_slabs(slabs, x, t):
    """The prediction on a grid; a time on an interface belongs to the
    earlier interval."""
    out = np.zeros((len(t), len(x)), complex)
    for k, (t0, t1, psi, params) in enumerate(slabs):
        m = (t > t0 - 1e-12) & (t <= t1 + 1e-12) if k else t <= t1 + 1e-12
        if m.any():
            out[m] = on_grid(psi, params, x, t[m])
    return out


def residual_norms(slabs, n_x=3000, n_t=10):
    """||r(t)|| in L2(0, L) at n_t midpoints of every time interval, by the
    midpoint rule on cells whose edges include the barrier edges."""
    xm = (np.arange(n_x) + 0.5) * L / n_x
    times, norms = [], []
    for t0, t1, psi, params in slabs:
        tm = t0 + (np.arange(n_t) + 0.5) * (t1 - t0) / n_t
        f = jax.jit(jax.vmap(lambda t: jax.vmap(
            lambda x: residual(psi, params, x, t))(jnp.asarray(xm))))
        r = np.asarray(f(jnp.asarray(tm)))
        times.extend(tm)
        norms.extend(np.sqrt(np.sum(np.abs(r)**2, axis=1) * L / n_x))
    return np.array(times), np.array(norms)


def error_bound(slabs, x):
    """The three terms of the a-posteriori bound at the end of every time
    interval: initial error, jumps between networks, integral of ||r||."""
    t0, _, psi, params = slabs[0]
    jump = [l2(on_grid(psi, params, x, np.array([0.0]))[0]
               - psi_start(x, np), x)]
    for (_, t1, psi_a, p_a), (_, _, psi_b, p_b) in zip(slabs[:-1], slabs[1:]):
        t = np.array([t1])
        jump.append(l2(on_grid(psi_b, p_b, x, t)[0]
                       - on_grid(psi_a, p_a, x, t)[0], x))
    times, norms = residual_norms(slabs)
    per_slab = norms.reshape(len(slabs), -1).mean(axis=1) * np.array(
        [t1 - t0 for t0, t1, _, _ in slabs])
    ends = np.array([t1 for _, t1, _, _ in slabs])
    return ends, np.cumsum(jump), np.cumsum(per_slab), (times, norms)


# ----------------------------------------------------------------------
# 3. An ordinary network fitted to data
# ----------------------------------------------------------------------
def train_supervised(kind, x_data, t_data, values, adam, lbfgs, width=48,
                     seed=SEED):
    psi = make_psi(kind, 0.0, T_END)
    params = init_mlp([N_INPUTS[kind], width, width, 2], seed)
    data = (jnp.asarray(x_data), jnp.asarray(t_data), jnp.asarray(values))

    def loss(params, batch):
        xs, ts, target = batch
        fit = jax.vmap(lambda x, t: psi(params, x, t))(xs, ts)
        return L * jnp.mean(jnp.abs(fit - target)**2)

    params = minimise(loss, params, adam, lbfgs, lambda i: data)
    return [(0.0, T_END, psi, params)], float(np.sqrt(loss(params, data) / L))


# ----------------------------------------------------------------------
def main(quick=False):
    budget = dict(adam=2000, adam_later=300, lbfgs=2500, n_col=2048)
    # one network for all times: the budget of one interval, and the
    # budget of all ten together
    small = dict(adam=2000, adam_later=0, lbfgs=2500, n_col=2048)
    whole = dict(adam=4700, adam_later=0, lbfgs=25000, n_col=2048)
    fit = dict(adam=3000, lbfgs=3000)
    if quick:
        budget = dict(adam=300, adam_later=100, lbfgs=100, n_col=512)
        small = dict(adam=300, adam_later=0, lbfgs=100, n_col=512)
        whole = dict(adam=1200, adam_later=0, lbfgs=1000, n_col=512)
        fit = dict(adam=500, lbfgs=200)

    print("=== 1. the reference solution ===")
    t_eval = np.linspace(0, T_END, 101)
    print("  exact propagation of the finite-difference Hamiltonian")
    print("     nodes   P(x > b) at t = 1   distance to finest")
    fields = {}
    for nx in (401, 801, 1601, 3201):
        x, fields[nx] = exact_propagation(nx, t_eval)
    x_eval = np.linspace(0, L, 801)
    reference = fields[3201][:, ::4]
    for nx in (401, 801, 1601, 3201):
        stride = (nx - 1) // 400
        coarse = np.linspace(0, L, 401)
        d = l2(fields[nx][-1, ::stride] - fields[3201][-1, ::8], coarse)
        p = right_of_barrier(fields[nx][-1], np.linspace(0, L, nx))
        tail = f"{d:14.2e}" if nx < 3201 else "             -"
        print(f"   {nx:7d} {p:19.6f} {tail}")
    p_ref = right_of_barrier(reference, x_eval)
    tic = time.perf_counter()
    x_cn, u_cn = crank_nicolson(801, 5e-4)
    cn_seconds = time.perf_counter() - tic
    cn_error = l2(u_cn - reference[-1], x_eval)
    print("  Crank-Nicolson, 801 nodes, time step 5e-4:")
    print(f"    distance to exact propagation on the same grid : "
          f"{l2(u_cn - fields[801][-1], x_cn):.1e}")
    print(f"    norm - 1 at t = 1                              : "
          f"{l2(u_cn, x_cn)**2 - 1:+.1e}")
    print(f"    distance to the reference                      : "
          f"{cn_error:.1e}")
    print(f"    P(x > b) at t = 1                              : "
          f"{right_of_barrier(u_cn, x_cn):.5f}")
    x_fe, u_fe = forward_euler(401, 1e-5)
    print("  forward Euler, 401 nodes, time step 1e-5:")
    print(f"    norm at t = 1                                  : "
          f"{l2(u_fe, x_fe)**2:.1e}")
    print()

    print("=== 2. where the transmitted probability comes from ===")
    k, weight = momentum_distribution()
    T = transmission(k**2 / 2)
    above = k**2 / 2 > V0
    mean_T = trapezoid(weight * T, k)
    print(f"  central energy E0 = {E0:.1f}, barrier V0 = {V0:.0f}")
    print(f"  transmission coefficient at E0             : "
          f"{float(transmission(np.array([E0]))[0]):.5f}")
    print(f"  part of the packet with energy above V0    : "
          f"{trapezoid(weight * above, k):.4f}")
    print(f"  transmission averaged over the packet      : {mean_T:.4f}")
    print(f"    of which from energies above V0          : "
          f"{trapezoid(weight * T * above, k) / mean_T:.2f}")
    inside = (x_eval >= A) & (x_eval <= B)
    print("  the reference solution in time:")
    print("      t   P(x > b)   inside the barrier")
    for tt in (0.2, 0.4, 0.6, 0.8, 1.0):
        j = int(round(tt * 100))
        q = trapezoid(np.abs(reference[j, inside])**2, x_eval[inside])
        print(f"   {tt:4.1f} {p_ref[j]:10.4f} {q:14.4f}")
    print()

    def scores(slabs):
        """Error against the reference in time, P(x > b), norm."""
        u = evaluate_slabs(slabs, x_eval, t_eval)
        error = np.array([l2(a - b, x_eval) for a, b in zip(u, reference)])
        norm = np.array([l2(a, x_eval)**2 for a in u])
        return u, error, right_of_barrier(u, x_eval), norm

    def fresh_pde(slabs):
        return max(float(pde_loss(psi, params, collocation(
            8192, t0, t1, SEED + 900000 + s)))
            for s, (t0, t1, psi, params) in enumerate(slabs))

    results = {}

    print("=== 3. an ordinary network fitted to reference values ===")
    print("  two hidden layers of 48 tanh units, as the networks of")
    print("  block 4; n values of the reference at random (x, t)")
    print("  (fit rms: misfit at these points; error: distance to the")
    print("  reference, its largest value over time and at t = 1)")
    print("   inputs       n  times   fit rms    error   at t=1   P(x>b)")
    rng = np.random.default_rng(SEED)
    X, Tt = np.meshgrid(x_eval, t_eval)
    for kind, n, t_max in (("plain", 4000, 1.0), ("physics", 250, 1.0),
                           ("physics", 1000, 1.0), ("physics", 4000, 1.0),
                           ("physics", 4000, 0.5)):
        allowed = np.flatnonzero(Tt.ravel() <= t_max + 1e-12)
        pick = rng.choice(allowed, n, replace=False)
        tic = time.perf_counter()
        slabs, rms = train_supervised(kind, X.ravel()[pick], Tt.ravel()[pick],
                                      reference.ravel()[pick], **fit)
        seconds = time.perf_counter() - tic
        u, error, p, norm = scores(slabs)
        key = f"fit, {kind}, n={n}, t<={t_max}"
        results[key] = dict(error=error, p=p, norm=norm, final=u[-1],
                            pde=fresh_pde(slabs), seconds=seconds)
        print(f"   {kind:8s} {n:5d}  0-{t_max:3.1f} {rms:9.1e} {error.max():8.4f}"
              f" {error[-1]:8.4f} {p[-1]:8.4f}")
    print(f"   reference P(x > b) at t = 1: {p_ref[-1]:.4f}")
    print("  the equation, which these networks were never shown:")
    print("   inputs       n  times   L<|r|^2>/E0^2   largest |norm-1|")
    for key, r in results.items():
        _, kind, n, tr = key.split(", ")
        print(f"   {kind:8s} {n[2:]:>5s}  0-{tr[3:]:3s} {r['pde']:15.2e}"
              f" {np.abs(r['norm'] - 1).max():18.4f}")
    print()

    print("=== 4. physics-informed networks ===")
    print("  no reference values enter the training; the single")
    print("  network with physics inputs gets as many optimisation")
    print("  steps as the ten together, the one with plain inputs as")
    print("  many as one of the ten")
    runs = (("plain inputs, one network", "plain", 1, small),
            ("physics inputs, one network", "physics", 1, whole),
            ("physics inputs, ten networks", "physics", 10, budget))
    trained = {}
    for name, kind, n_slabs, b in runs:
        tic = time.perf_counter()
        slabs = train_pinn(kind, n_slabs, **b)
        seconds = time.perf_counter() - tic
        u, error, p, norm = scores(slabs)
        ends, jumps, integral, (tr, rn) = error_bound(slabs, x_eval)
        results[name] = dict(error=error, p=p, norm=norm, final=u[-1],
                             pde=fresh_pde(slabs), seconds=seconds, ends=ends,
                             jumps=jumps, integral=integral, tr=tr, rn=rn,
                             density=np.abs(u[[30, 60, 100]])**2)
        trained[name] = slabs
    print("   network                      L<|r|^2>/E0^2 |norm-1| minutes")
    for name, *_ in runs:
        r = results[name]
        print(f"   {name:28s} {r['pde']:13.1e} {np.abs(r['norm'] - 1).max():8.4f}"
              f" {r['seconds'] / 60:7.1f}")
    print("  distance to the reference, largest and at t = 1:")
    print("   network                        largest    at t=1    P(x>b)")
    for name, *_ in runs:
        r = results[name]
        print(f"   {name:28s} {r['error'].max():9.4f} {r['error'][-1]:9.4f}"
              f" {r['p'][-1]:9.4f}")
    print(f"   reference P(x > b) at t = 1: {p_ref[-1]:.4f}")
    print()

    print("=== 5. an error bound that needs no reference ===")
    name = "physics inputs, ten networks"
    r = results[name]
    print("  ten networks; all columns are L2 norms over the box")
    print("      t   start+jumps   int ||r||     bound   true error")
    for i, t1 in enumerate(r["ends"]):
        j = int(round(t1 * 100))
        print(f"   {t1:4.1f} {r['jumps'][i]:13.4f} {r['integral'][i]:11.4f}"
              f" {r['jumps'][i] + r['integral'][i]:9.4f} {r['error'][j]:12.4f}")
    print("  the same at t = 1 for the networks covering all times:")
    for name in ("plain inputs, one network", "physics inputs, one network"):
        q = results[name]
        print(f"   {name:28s} bound {q['jumps'][-1] + q['integral'][-1]:7.3f}"
              f"   true {q['error'][-1]:6.3f}")
    print()

    print("=== 6. the methods side by side, at t = 1 ===")
    print("   method                          error    P(x>b)   seconds")
    print(f"   {'Crank-Nicolson, 801 nodes':30s} {cn_error:7.4f}"
          f" {right_of_barrier(u_cn, x_cn):9.4f} {cn_seconds:9.2f}")
    rows = (("network fitted to 4000 values", "fit, physics, n=4000, t<=1.0"),
            ("the same, values up to t=0.5", "fit, physics, n=4000, t<=0.5"),
            ("PINN, one network", "physics inputs, one network"),
            ("PINN, ten networks", "physics inputs, ten networks"))
    for label, key in rows:
        q = results[key]
        print(f"   {label:30s} {q['error'][-1]:7.4f} {q['p'][-1]:9.4f}"
              f" {q['seconds']:9.0f}")
    print(f"   {'reference':30s} {'':7s} {p_ref[-1]:9.4f}")

    assert tuple(results) == RESULTS
    np.savez("tunnelling.npz", x=x_eval, t=t_eval, k=k, weight=weight, T=T,
             p_ref=p_ref, density_ref=np.abs(reference[[0, 30, 60, 100]])**2,
             final_ref=reference[-1],
             # one row per network, in the order of RESULTS below
             errors=np.array([r["error"] for r in results.values()]),
             p=np.array([r["p"] for r in results.values()]),
             norms=np.array([r["norm"] for r in results.values()]),
             finals=np.array([r["final"] for r in results.values()]),
             ends=r["ends"], jumps=r["jumps"], integral=r["integral"],
             res_t=r["tr"], res_norm=r["rn"], density_pinn=r["density"])


# the rows of the arrays errors, p, norms and finals in tunnelling.npz
RESULTS = ("fit, plain, n=4000, t<=1.0", "fit, physics, n=250, t<=1.0",
           "fit, physics, n=1000, t<=1.0", "fit, physics, n=4000, t<=1.0",
           "fit, physics, n=4000, t<=0.5", "plain inputs, one network",
           "physics inputs, one network", "physics inputs, ten networks")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
