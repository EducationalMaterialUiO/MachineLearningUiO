"""The experiments of Section "More space dimensions, other geometries and a
non-linear equation" of Chapter 9.

  A. the diffusion equation in d = 1, 2, 3 and 5 space dimensions with a
     trial solution and randomly drawn collocation points, against an
     explicit finite-difference scheme where a grid can still be afforded;
  B. the Poisson equation on the unit square (hard constraints) and on an
     annulus (soft constraints), a domain that is not a box;
  C. Burgers' equation, the standard non-linear test of a physics-informed
     network, against the exact Cole-Hopf solution.

It uses the network and the training loop of pinn_extensions.py.

Run:  python3 pinn_multid.py > pinn_multid.txt     (about ten minutes on two
cores; it also writes pinn_multid.npz for the figures)
"""
import os
import time
import numpy as np
import jax
import jax.numpy as jnp

from pinn_extensions import init_mlp, mlp, train

jax.config.update("jax_enable_x64", True)


def laplacian(u, d):
    """Sum of the second derivatives of the scalar function u(z)
    with respect to z_0, ..., z_{d-1}; z = (x_1, ..., x_d, t)."""
    def lap(z):
        gradient = jax.grad(u)
        e = jnp.eye(z.shape[0])

        def second(i):               # d^2 u / d z_i^2
            return jax.jvp(gradient, (z,), (e[i],))[1][i]
        return sum(second(i) for i in range(d))
    return lap


# ---------------------------------------------------------------- A
D_COEFF, T_END = 0.1, 1.0


def u0_diff(x):
    return jnp.prod(jnp.sin(jnp.pi * x))


def exact_diff(x, t):
    d = x.shape[0]
    return jnp.exp(-d * jnp.pi ** 2 * D_COEFF * t) * u0_diff(x)


def diffusion_pinn(d, steps=5000, batch=1024, seed=1, width=64):
    """u_t = D Laplace u on [0,1]^d, u = 0 on the boundary,
    u(x, 0) = prod_i sin(pi x_i).  Trial solution
        g_t = (1 - t) u0(x) + t B(x) N(x, t),  B = prod_i 4 x_i (1 - x_i),
    and fresh uniformly drawn collocation points at every step."""
    params = init_mlp([d + 1, width, width, 1], seed)
    key0 = jax.random.PRNGKey(seed)

    def u(p, z):                       # z = (x_1, ..., x_d, t)
        x, t = z[:d], z[d]
        return ((1 - t / T_END) * u0_diff(x)
                + (t / T_END) * jnp.prod(4 * x * (1 - x)) * mlp(p, z))

    def residual(p, z):
        return (jax.grad(lambda z: u(p, z))(z)[d]
                - D_COEFF * laplacian(lambda z: u(p, z), d)(z))

    def loss(p, i):
        z = jax.random.uniform(jax.random.fold_in(key0, i), (batch, d + 1))
        z = z.at[:, d].multiply(T_END)
        return jnp.mean(jax.vmap(lambda z: residual(p, z))(z) ** 2)

    t0 = time.perf_counter()
    p = train(loss, params, steps)
    t = time.perf_counter() - t0
    zt = jax.random.uniform(jax.random.PRNGKey(999), (20000, d + 1))
    zt = zt.at[:, d].multiply(T_END)
    pred = jax.vmap(lambda z: u(p, z))(zt)
    ex = jax.vmap(lambda z: exact_diff(z[:d], z[d]))(zt)
    rel = float(jnp.sqrt(jnp.mean((pred - ex) ** 2) / jnp.mean(ex ** 2)))
    n_par = sum(W.size + b.size for W, b in params)
    return rel, float(jnp.max(jnp.abs(pred - ex))), n_par, t


def diffusion_fd(d, n=50):
    """Explicit (FTCS) scheme on a grid with n intervals per direction."""
    h = 1.0 / n
    dt = 0.9 * h * h / (2 * d * D_COEFF)
    steps = int(np.ceil(T_END / dt))
    dt = T_END / steps
    x = np.linspace(0, 1, n + 1)
    grids = np.meshgrid(*([x] * d), indexing="ij")
    u = np.prod([np.sin(np.pi * g) for g in grids], axis=0)
    u0 = u.copy()
    t0 = time.perf_counter()
    inner = tuple([slice(1, -1)] * d)
    for _ in range(steps):
        lap = -2 * d * u[inner]
        for ax in range(d):
            up = [slice(1, -1)] * d
            dn = [slice(1, -1)] * d
            up[ax], dn[ax] = slice(2, None), slice(0, -2)
            lap = lap + u[tuple(up)] + u[tuple(dn)]
        u[inner] += D_COEFF * dt / h ** 2 * lap
    t = time.perf_counter() - t0
    ex = np.exp(-d * np.pi ** 2 * D_COEFF * T_END) * u0
    rel = np.sqrt(np.mean((u - ex) ** 2) / np.mean(ex ** 2))
    return rel, (n - 1) ** d, steps, t


# ---------------------------------------------------------------- B
def poisson_square(steps=5000, batch=1024, seed=1, width=64):
    """-Laplace u = f on the unit square, u = 0 on the boundary, with
    u = sin(pi x) sin(2 pi y); trial solution x(1-x)y(1-y) N(x, y)."""
    u_ex = lambda z: jnp.sin(jnp.pi * z[0]) * jnp.sin(2 * jnp.pi * z[1])
    f = lambda z: 5 * jnp.pi ** 2 * u_ex(z)
    params = init_mlp([2, width, width, 1], seed)
    key0 = jax.random.PRNGKey(seed)

    def u(p, z):
        return 16 * z[0] * (1 - z[0]) * z[1] * (1 - z[1]) * mlp(p, z)

    def loss(p, i):
        z = jax.random.uniform(jax.random.fold_in(key0, i), (batch, 2))
        r = jax.vmap(lambda z: laplacian(lambda z: u(p, z), 2)(z) + f(z))(z)
        return jnp.mean(r ** 2)

    p = train(loss, params, steps)
    g = jnp.linspace(0, 1, 101)
    Z = jnp.stack(jnp.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    pred = jax.vmap(lambda z: u(p, z))(Z)
    ex = jax.vmap(u_ex)(Z)
    return float(jnp.max(jnp.abs(pred - ex))), float(
        jnp.sqrt(jnp.mean((pred - ex) ** 2) / jnp.mean(ex ** 2)))


def poisson_square_fd(n=100):
    """Five-point formula and a dense direct solve, for the comparison."""
    h = 1.0 / n
    x = np.linspace(0, 1, n + 1)[1:-1]
    X, Y = np.meshgrid(x, x, indexing="ij")
    ex = np.sin(np.pi * X) * np.sin(2 * np.pi * Y)
    f = 5 * np.pi ** 2 * ex
    m = n - 1
    T = 2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)
    lam, Q = np.linalg.eigh(T)                 # fast diagonalisation
    t0 = time.perf_counter()
    F = Q.T @ f @ Q
    U = Q @ (F * h ** 2 / (lam[:, None] + lam[None, :])) @ Q.T
    return float(np.max(np.abs(U - ex))), time.perf_counter() - t0


A_IN, B_OUT, F_ANN = 1.0, 2.0, 8.0          # radii and the constant source
C1 = (B_OUT ** 2 - A_IN ** 2) / (4 * np.log(B_OUT / A_IN))


def annulus_exact(z):
    """u(r) = F [(b^2 - r^2)/4 + c ln(r/b)], c = (b^2 - a^2)/(4 ln(b/a))."""
    r = jnp.sqrt(z[0] ** 2 + z[1] ** 2)
    return F_ANN * ((B_OUT ** 2 - r ** 2) / 4 + C1 * jnp.log(r / B_OUT))


def sample_annulus(key, n):
    k1, k2 = jax.random.split(key)
    r = jnp.sqrt(jax.random.uniform(k1, (n,), minval=A_IN ** 2,
                                    maxval=B_OUT ** 2))
    th = jax.random.uniform(k2, (n,), maxval=2 * jnp.pi)
    return jnp.stack([r * jnp.cos(th), r * jnp.sin(th)], 1)


def poisson_annulus(steps=6000, batch=1024, n_b=256, lam=100.0, seed=1,
                    width=64):
    """-Laplace u = 8 on the annulus 1 < r < 2 with u = 0 on both circles.
    No trial solution: the network is the solution and the two boundary
    conditions are penalties (soft constraints)."""
    params = init_mlp([2, width, width, 1], seed)
    key0 = jax.random.PRNGKey(seed)
    u = lambda p, z: mlp(p, z)

    def loss(p, i):
        k1, k2 = jax.random.split(jax.random.fold_in(key0, i))
        z = sample_annulus(k1, batch)
        r = jax.vmap(lambda z: laplacian(lambda z: u(p, z), 2)(z) + F_ANN)(z)
        th = jax.random.uniform(k2, (n_b,), maxval=2 * jnp.pi)
        circ = jnp.stack([jnp.cos(th), jnp.sin(th)], 1)
        b = jnp.concatenate([jax.vmap(lambda z: u(p, z))(A_IN * circ),
                             jax.vmap(lambda z: u(p, z))(B_OUT * circ)])
        return jnp.mean(r ** 2) + lam * jnp.mean(b ** 2)

    p = train(loss, params, steps)
    zt = sample_annulus(jax.random.PRNGKey(999), 20000)
    pred = jax.vmap(lambda z: u(p, z))(zt)
    ex = jax.vmap(annulus_exact)(zt)
    th = jnp.linspace(0, 2 * jnp.pi, 400)
    circ = jnp.stack([jnp.cos(th), jnp.sin(th)], 1)
    b = jnp.concatenate([jax.vmap(lambda z: u(p, z))(A_IN * circ),
                         jax.vmap(lambda z: u(p, z))(B_OUT * circ)])
    return (float(jnp.max(jnp.abs(pred - ex))),
            float(jnp.sqrt(jnp.mean((pred - ex) ** 2) / jnp.mean(ex ** 2))),
            float(jnp.max(jnp.abs(b))), np.asarray(zt),
            np.asarray(jnp.abs(pred - ex)))


# ---------------------------------------------------------------- C
def burgers_exact(x, t, nu, n_quad=100):
    """Cole-Hopf solution of u_t + u u_x = nu u_xx on [-1, 1] with
    u(x, 0) = -sin(pi x) and u(+-1, t) = 0, by Gauss-Hermite quadrature."""
    eta, w = np.polynomial.hermite.hermgauss(n_quad)
    x = np.asarray(x)[:, None]
    y = x - np.sqrt(4 * nu * t) * eta[None, :]
    f = np.exp(-np.cos(np.pi * y) / (2 * np.pi * nu))
    return -(np.sum(w * np.sin(np.pi * y) * f, 1) / np.sum(w * f, 1))


def burgers_pinn(nu=0.01 / np.pi, steps=15000, batch=2000, seed=1, width=32,
                 depth=4):
    """Burgers' equation with the trial solution
        g_t = -sin(pi x) + t (1 - x^2) N(x, t)
    on [-1, 1] x [0, 1], which satisfies the initial and boundary conditions
    exactly; random collocation points."""
    params = init_mlp([2] + [width] * depth + [1], seed)
    key0 = jax.random.PRNGKey(seed)

    def u(p, z):                       # z = (x, t)
        return -jnp.sin(jnp.pi * z[0]) + z[1] * (1 - z[0] ** 2) * mlp(p, z)

    def residual(p, z):
        g = jax.grad(lambda z: u(p, z))
        gz = g(z)
        u_xx = jax.jvp(g, (z,), (jnp.array([1.0, 0.0]),))[1][0]
        return gz[1] + u(p, z) * gz[0] - nu * u_xx

    def loss(p, i):
        k1, k2 = jax.random.split(jax.random.fold_in(key0, i))
        x = jax.random.uniform(k1, (batch,), minval=-1.0, maxval=1.0)
        t = jax.random.uniform(k2, (batch,))
        z = jnp.stack([x, t], 1)
        return jnp.mean(jax.vmap(lambda z: residual(p, z))(z) ** 2)

    t0 = time.perf_counter()
    p = train(loss, params, steps)
    tt = time.perf_counter() - t0
    xs = np.linspace(-1, 1, 401)
    out, errs = {}, []
    for t in (0.25, 0.5, 0.75, 1.0):
        pred = np.asarray(jax.vmap(lambda x: u(p, jnp.array([x, t])))(
            jnp.asarray(xs)))
        ex = burgers_exact(xs, t, nu)
        out[t] = (pred, ex)
        errs.append((t, np.sqrt(np.mean((pred - ex) ** 2) / np.mean(ex ** 2)),
                     np.max(np.abs(pred - ex))))
    return errs, xs, out, tt


if __name__ == "__main__":
    out = {}
    print("A. Diffusion equation u_t = 0.1 Laplace u on [0,1]^d, T = 1;")
    print("   network [d+1, 64, 64, 1], 5000 Adam steps of 1024 random points")
    print("     d  parameters  rel. error  max error  seconds")
    rows = []
    for d in (1, 2, 3, 5):
        rel, mx, n_par, t = diffusion_pinn(d)
        rows.append((d, n_par, rel, mx, t))
        print(f"   {d:3d}  {n_par:10d}  {rel:10.2e}  {mx:9.2e}  {t:7.0f}",
              flush=True)
    out["A_pinn"] = np.array(rows)
    print("   explicit finite differences, h = 1/50")
    print("     d    unknowns  time steps  rel. error  seconds")
    rows = []
    for d in (1, 2, 3):
        rel, n_unk, steps, t = diffusion_fd(d)
        rows.append((d, n_unk, steps, rel, t))
        print(f"   {d:3d}  {n_unk:10d}  {steps:10d}  {rel:10.2e}  {t:7.2f}")
    print(f"     5  {49**5:10d}  {int(np.ceil(1 / (0.9 / 2500 / 1.0))):10d}"
          "  (not run: 2.8e8 unknowns)")
    out["A_fd"] = np.array(rows)

    print("\nB. Poisson equation in two dimensions (5000 Adam steps on the")
    print("   square, 6000 on the annulus)")
    print("                                     max error  rel. error")
    mx, rel = poisson_square()
    print(f"   unit square, trial solution       {mx:9.2e}  {rel:10.2e}")
    mxf, tf = poisson_square_fd()
    print(f"   unit square, five-point, h=1/100  {mxf:9.2e}")
    mx, rel, bmax, zt, err = poisson_annulus()
    out["B_points"], out["B_err"] = zt, err
    print(f"   annulus, soft constraints         {mx:9.2e}  {rel:10.2e}")
    print(f"   annulus, largest boundary value   {bmax:9.2e}")

    print("\nC. Burgers' equation, nu = 0.01/pi, network [2, 32, 32, 32, 32, "
          "1],")
    print("   15000 Adam steps of 2000 random points")
    errs, xs, sol, tt = burgers_pinn()
    print("      t   rel. error  max error")
    for t, rel, mx in errs:
        print(f"   {t:4.2f}  {rel:10.2e}  {mx:9.2e}")
    print(f"   seconds: {tt:.0f}")
    out["C_x"] = xs
    for t, (pred, ex) in sol.items():
        out[f"C_pred_{t}"], out[f"C_exact_{t}"] = pred, ex
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "pinn_multid.npz"), **out)
