"""Chapter 16: a variational autoencoder for the two-dimensional Ising model.

Section 16.7.  Spin configurations of a 16 x 16 periodic lattice are sampled
with the Metropolis algorithm at sixteen temperatures around the critical
temperature T_c = 2/log(1 + sqrt 2) = 2.269 (J = k_B = 1) and handed, without
the temperature, to the VAE of vae.py.  The program prints

1. the sampler against exact enumeration on a 4 x 4 lattice and against
   Onsager's energy of the infinite lattice,
2. what the latent variable has learned: the magnetisation,
3. energy of posterior reconstructions,

and writes the arrays behind Figure 16.3 to ising_vae.npz.  It takes about
three minutes.  The experiment follows Wetzel, Phys. Rev. E 96, 022140 (2017).
"""
import itertools

import autograd.numpy as np
from scipy.special import ellipkm1

import vae

TC = 2.0 / np.log(1.0 + np.sqrt(2.0))


def metropolis(L, temps, n, sweeps, rng):
    """n independent chains at each temperature, each started from an ordered
    state of random sign and updated by checkerboard Metropolis sweeps.

    Returns the last state of every chain, shape (len(temps), n, L, L), with
    spins +1 and -1.  Independent chains cost more than one long chain but
    give independent configurations, which is what a training set should be.
    """
    if L % 2:
        raise ValueError("Periodic checkerboard updates require even L")
    T = np.asarray(temps, np.float32)[:, None, None, None]
    S = np.ones((len(temps), n, L, L), np.float32)
    S = S * rng.choice([-1.0, 1.0], size=(len(temps), n, 1, 1))
    i, j = np.indices((L, L))
    for sweep in range(sweeps):
        for colour in (0, 1):
            nb = (np.roll(S, 1, 2) + np.roll(S, -1, 2)
                  + np.roll(S, 1, 3) + np.roll(S, -1, 3))
            accept = rng.random(S.shape, np.float32) < np.exp(-2.0 * S * nb / T)
            S = np.where(accept & ((i + j) % 2 == colour), -S, S)
    return S


def energy(S):
    """Energy per spin, -(1/N) sum over bonds of s_i s_j."""
    return -(S * (np.roll(S, 1, -1) + np.roll(S, 1, -2))).mean((-1, -2))


def onsager(T):
    """Energy per spin of the infinite lattice."""
    # At criticality the prefactor tends to zero while K diverges.
    if abs(T - 2 / np.log(1 + np.sqrt(2))) < 1e-14:
        return -np.sqrt(2.)
    b = 1.0 / T
    c = 2 * np.tanh(2 * b) ** 2 - 1
    return -(1 / np.tanh(2 * b)) * (
        1 + (2 / np.pi) * c * ellipkm1(c ** 2))


def exact_4x4(T):
    """Energy per spin and <|m|> of the 4 x 4 lattice, from all 65536 states."""
    S = np.array(list(itertools.product((-1.0, 1.0), repeat=16)))
    S = S.reshape(-1, 4, 4)
    E = 16 * energy(S)
    w = np.exp(-(E - E.min()) / T)
    w = w / w.sum()
    return w @ E / 16, w @ np.abs(S.mean((1, 2)))


def sigmoid(a):
    return np.exp(-np.logaddexp(0.0, -a))


def run(verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    rng = np.random.default_rng(0)
    temps = np.round(np.linspace(1.0, 4.0, 16), 3)

    # --- 1. the sampler -----------------------------------------------------
    say("=== the sampler ===")
    say("4 x 4 lattice, 2000 chains of 200 sweeps, against enumeration")
    say("      T    E/N sampled     exact   <|m|> sampled     exact")
    Tsmall = (1.5, 2.269, 3.5)
    S4 = metropolis(4, Tsmall, 2000, 200, rng)
    for T, s in zip(Tsmall, S4):
        e, m = exact_4x4(T)
        say(f"  {T:5.3f}    {energy(s).mean():10.4f}  {e:8.4f}"
            f"   {np.abs(s.mean((1, 2))).mean():12.4f}  {m:8.4f}")
    say("16 x 16 lattice, 400 chains of 1000 sweeps at each temperature")
    say("      T    E/N sampled   Onsager     <|m|>")
    S = metropolis(16, temps, 400, 1000, rng)
    for T, s in list(zip(temps, S))[::3]:
        say(f"  {T:5.3f}    {energy(s).mean():10.4f}  {onsager(T):8.4f}"
            f"   {np.abs(s.mean((1, 2))).mean():7.4f}")

    # --- 2. the latent variable ---------------------------------------------
    nT, n = S.shape[:2]
    X = ((S + 1) / 2).reshape(nT, n, -1).astype(float)
    Xtr = X[:, :n // 2].reshape(-1, 256)
    Xte = X[:, n // 2:].reshape(-1, 256)
    St = S[:, n // 2:]
    m_te = St.mean((2, 3))
    say("\n=== what the latent variable learns ===")
    say(f"{len(Xtr)} training, {len(Xte)} test configurations;"
        " 128 hidden units")
    say("  d_h   test ELBO   reconstruction      KL   active   |corr(mu, m)|")
    out, models = {}, {}
    for dh in (1, 2, 8):
        P = vae.init_vae(256, dh, hidden=128, rng=np.random.default_rng(0))
        P, _ = vae.train_vae(P, Xtr, n_iter=7500, batch=64, gamma=1e-3,
                             rng=np.random.default_rng(1), every=7500)
        mu, logvar = vae.encode(P, Xte)
        eps = np.random.default_rng(2).normal(size=mu.shape)
        H = mu + np.exp(0.5 * logvar) * eps
        rec = float(np.mean(vae.bernoulli_logpdf(vae.decode(P, H), Xte)))
        klj = 0.5 * np.mean(mu**2 + np.exp(logvar) - logvar - 1.0, axis=0)
        j = int(np.argmax(klj))
        corr = abs(np.corrcoef(mu[:, j], m_te.ravel())[0, 1])
        say(f"  {dh:3d}   {rec - klj.sum():9.2f}   {rec:14.2f}  {klj.sum():6.2f}"
            f"   {int((klj > 0.01).sum())}/{dh}   {corr:13.4f}")
        models[dh] = (P, mu, logvar)
        if dh == 1:
            out["mu"] = mu[:, 0].reshape(nT, -1)
            out["m"] = m_te
    say("the d_h = 1 machine, by temperature")
    say("      T   " + " ".join(f"{T:6.2f}" for T in temps[::3]))
    say("  <|m|>   " + " ".join(
        f"{v:6.3f}" for v in np.abs(out["m"]).mean(1)[::3]))
    say("  <|mu|>  " + " ".join(
        f"{v:6.3f}" for v in np.abs(out["mu"]).mean(1)[::3]))

    # --- 3. the energy of generated configurations ---------------------------
    say("\n=== energy of posterior reconstructions ===")
    say("energy per spin: test configurations; independent spins of the same")
    say("magnetisation (-2 m^2); samples x ~ p(x|h), h ~ q(h|x)")
    e_data = energy(St).mean(1)
    e_mf = -2 * (m_te ** 2).mean(1)
    out["e_data"], out["e_mf"] = e_data, e_mf
    rows = [("data", e_data), ("-2 m^2", e_mf)]
    rng = np.random.default_rng(3)
    for dh, (P, mu, logvar) in models.items():
        H = mu + np.exp(0.5 * logvar) * rng.normal(size=mu.shape)
        prob = sigmoid(vae.decode(P, H))
        Xs = 2.0 * (rng.random(prob.shape) < prob) - 1.0
        e = energy(Xs.reshape(nT, -1, 16, 16)).mean(1)
        out[f"e_{dh}"] = e
        rows.append((f"d_h = {dh}", e))
    say("      T      " + " ".join(f"{T:7.2f}" for T in temps[::3]))
    for name, e in rows:
        say(f"  {name:8s}   " + " ".join(f"{v:7.3f}" for v in e[::3]))
    out["temps"] = temps
    return out


if __name__ == "__main__":
    out = run()
    np.savez("ising_vae.npz", **out)
