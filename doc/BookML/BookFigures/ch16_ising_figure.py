"""Figure 16.3: the variational autoencoder and the Ising model, Section 16.7.

Reads ising_vae.npz from BookPrograms/chapter16_vae; if the file is not there
the program ising_vae.py is run first (about three minutes).
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "BookPrograms", "chapter16_vae")
sys.path.insert(0, HERE)
sys.path.insert(0, PROG)
from common import plt, np, save

npz = os.path.join(os.getenv("CH16_RUN", PROG), "ising_vae.npz")
if os.path.exists(npz):
    d = dict(np.load(npz))
else:
    import ising_vae
    d = ising_vae.run(verbose=False)
    np.savez(npz, **d)

T = d["temps"]
Tc = 2.0 / np.log(1.0 + np.sqrt(2.0))
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))

# (a) the latent mean against the magnetisation, every test configuration
TT = np.repeat(T[:, None], d["m"].shape[1], 1)
sc = axs[0].scatter(d["m"].ravel(), d["mu"].ravel(), c=TT.ravel(), s=4,
                    cmap="coolwarm")
plt.colorbar(sc, ax=axs[0]).set_label("temperature $T$")
axs[0].set_xlabel("magnetisation per spin $m$")
axs[0].set_ylabel(r"latent mean $\mu(x)$")
axs[0].set_title("(a) code and magnetisation, $d_h=1$")

# (b) both as functions of temperature
a = np.abs(d["mu"]).mean(1)
axs[1].plot(T, np.abs(d["m"]).mean(1), "C0o-", ms=4,
            label=r"$\langle|m|\rangle$")
axs[1].plot(T, a / a.max(), "C3s-", ms=4,
            label=r"$\langle|\mu|\rangle$, scaled to one")
axs[1].axvline(Tc, color="k", ls=":", lw=1)
axs[1].text(Tc + 0.05, 0.9, "$T_c$", fontsize=9)
axs[1].set_xlabel("temperature $T$")
axs[1].set_title("(b) an order parameter, found without labels")
axs[1].legend(fontsize=8)

# (c) the energy of generated configurations
axs[2].plot(T, d["e_data"], "ko-", ms=4, label="Metropolis (data)")
axs[2].plot(T, d["e_1"], "C3s-", ms=4, label="VAE samples, $d_h=1$")
axs[2].plot(T, d["e_8"], "C0^-", ms=4, label="VAE samples, $d_h=8$")
axs[2].plot(T, d["e_mf"], color="0.5", ls="--", label="$-2m^2$")
axs[2].axvline(Tc, color="k", ls=":", lw=1)
axs[2].set_xlabel("temperature $T$")
axs[2].set_ylabel("energy per spin")
axs[2].set_title("(c) reconstruction energy")
axs[2].legend(fontsize=8)
save(fig, 16, "vae_ising")
