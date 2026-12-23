"""Chapter 15: every verification quoted in Sections 15.6 and 15.6.1."""
import numpy as np
import rbm

# --- 1. the gradient identity, Theorem 15.2 ---------------------------------
print("--- exact gradient vs finite differences of the log-likelihood ---")
rng = np.random.default_rng(0)
M, N = 6, 4
P = rbm.init_rbm(M, N, rng, scale=0.5)
X = (rng.random((40, M)) < 0.5).astype(float)
g = rbm.exact_gradient(P, X)


def ll():
    return rbm.log_likelihood(P, X)


for k in ["W", "a", "b"]:
    A = P[k]; err = 0.0
    it = np.nditer(A, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index; old = A[i]; h = 1e-6
        A[i] = old + h; fp = ll()
        A[i] = old - h; fm = ll()
        A[i] = old
        num = (fp - fm) / (2 * h)
        err = max(err, abs(num - g[k][i]) / max(1e-12, abs(num) + abs(g[k][i])))
        it.iternext()
    assert err < 1.e-5
    print(f"  {k}: max relative error over all {A.size} entries = {err:.2e}")

# --- 2. block Gibbs samples the model, Section 15.4.1 ---------------------
print("\n=== does block Gibbs sample the model distribution? ===")
M2 = 6
P2 = rbm.init_rbm(M2, 3, np.random.default_rng(1), scale=1.2)
V = rbm.all_states(M2)
logp = -rbm.free_energy(P2, V); logp -= np.logaddexp.reduce(logp)
pex = np.exp(logp)
codes = 2 ** np.arange(M2 - 1, -1, -1)
rng = np.random.default_rng(0)
for nsweep, burn in [(200, 50), (2000, 200), (20000, 500)]:
    counts = np.zeros(len(V))
    Xs = (rng.random((500, M2)) < 0.5).astype(float)
    for t in range(nsweep):
        Xs, _, _, _ = rbm.gibbs_step(P2, Xs, rng)
        if t >= burn:
            counts += np.bincount((Xs @ codes).astype(int), minlength=len(V))
    tv = 0.5 * np.abs(counts / counts.sum() - pex).sum()
    print(f"  {nsweep:6d} sweeps: total-variation distance to the exact p(v) = {tv:.4f}")
print(f"  (a uniform guess would give "
      f"{0.5*np.abs(np.ones(len(V))/len(V) - pex).sum():.4f})")

# --- 3. the bias of CD-k, Section 15.6.1 ------------------------------------
M3, N3 = 8, 4
P3 = rbm.init_rbm(M3, N3, np.random.default_rng(1), scale=1.0)
base = (np.random.default_rng(2).random((4, M3)) < 0.5).astype(float)
X3 = base[np.random.default_rng(3).integers(0, 4, 200)]
flat = lambda d: np.concatenate([np.ravel(d[k]) for k in ("W", "a", "b")])
ge = flat(rbm.exact_gradient(P3, X3))
print("   k   sampled error   exact bias    TV distance    exact cosine")
expected = {k: (flat(g), tv) for k, g, tv in rbm.expected_cd(P3, X3, 100)}
for k in [1, 2, 5, 10, 25, 100]:
    acc = None
    for r in range(60):                    # average away the sampling noise
        gk = flat(rbm.cd_gradient(P3, X3, k=k, rng=np.random.default_rng(1000 + r)))
        acc = gk if acc is None else acc + gk
    gk = acc / 60
    mean, tv = expected[k]
    assert abs(mean - ge).max() <= tv + 1.e-12
    cos = float(mean @ ge / (np.linalg.norm(mean) * np.linalg.norm(ge)))
    bias = np.linalg.norm(mean - ge) / np.linalg.norm(ge)
    rel = float(np.linalg.norm(gk - ge) / np.linalg.norm(ge))
    print(f" {k:3d}      {rel:.5f}       {bias:.3e}     {tv:.3e}      {cos:.6f}")
