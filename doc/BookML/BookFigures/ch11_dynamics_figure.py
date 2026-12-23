"""Figure 11.7: memory, stability and learned dynamics (Section 11.9).

Reads rnn_dynamics.npz, written by
BookPrograms/chapter11_recurrent_networks/rnn_dynamics.py; no number is
placed by hand.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import plt, np, save, BASE

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
d = np.load(os.path.join(BASE, "..", "BookPrograms",
                         "chapter11_recurrent_networks", "rnn_dynamics.npz"))

fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.0))

# (a) fixed points of h <- tanh(w h)
ax = axs[0, 0]
w, h = d["bif_w"], d["bif_h"]
ax.plot(w[w <= 1], 0 * w[w <= 1], color=BLUE, lw=1.8, label="stable")
ax.plot(w[w > 1], h[w > 1], color=BLUE, lw=1.8)
ax.plot(w[w > 1], -h[w > 1], color=BLUE, lw=1.8)
ax.plot(w[w >= 1], 0 * w[w >= 1], color=RED, lw=1.5, ls="--", label="unstable")
ax.plot(w[w > 1], np.sqrt(3 * (w[w > 1] - 1) / w[w > 1] ** 3), color=GREY,
        lw=1.0, ls=":", label=r"$\sqrt{3(w-1)/w^{3}}$")
ax.set_xlabel(r"recurrent weight $w$"); ax.set_ylabel(r"fixed points $h^\star$")
ax.set_ylim(-1.05, 1.05)
ax.set_title(r"(a) fixed points of $h\leftarrow\tanh(wh)$"); ax.legend(fontsize=8)

# (b) forgetting an initial state
ax = axs[0, 1]
t = d["dist_t"]
for key, lab, col in (("dist_05", r"$\sigma_{\max}=0.5$", BLUE),
                      ("dist_09", r"$\sigma_{\max}=0.9$", GREEN),
                      ("dist_15", r"$\sigma_{\max}=1.5$", YEL),
                      ("dist_30", r"$\sigma_{\max}=3.0$", RED)):
    y = np.where(d[key] > 0, d[key], np.nan)
    ax.semilogy(t, y, color=col, lw=1.6, label=lab)
ax.semilogy(t, 0.9 ** t, color=GREEN, lw=1.0, ls=":", label=r"bound $0.9^{t}$")
ax.set_ylim(1e-23, 1e2)
ax.set_xlabel(r"step $t$")
ax.set_ylabel(r"$\|h^{(t)}-\tilde h^{(t)}\|/\|h^{(0)}-\tilde h^{(0)}\|$")
ax.set_title("(b) two initial states, the same inputs")
ax.legend(fontsize=8, ncol=3, loc="lower left")

# (c) three ways to predict the next position
ax = axs[1, 0]
labels = ["linear,\n2 delays", "random,\n16", "random,\n100",
          "BPTT,\n3000", "BPTT,\n20000"]
x = np.arange(len(labels))
ax.bar(x - 0.2, d["base"][:, 0], 0.4, color=BLUE, label="oscillator")
ax.bar(x + 0.2, d["base"][:, 1], 0.4, color=RED, label="pendulum")
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("rms error, one step ahead")
ax.set_title("(c) three ways to predict the next position"); ax.legend(fontsize=8)

# (d) rollouts with a step length the training never saw
ax = axs[1, 1]
ax.plot(d["roll_t"], d["roll_x"], color="k", lw=1.0, label="exact")
ax.plot(0.2 * np.arange(151), d["roll_Euler_020"], color=RED, lw=1.4,
        label=r"field trained in an Euler step")
ax.plot(0.2 * np.arange(151), d["roll_RK4_020"], color=BLUE, lw=1.4, ls="--",
        label=r"field trained in a Runge-Kutta step")
ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$x(t)$")
ax.set_title(r"(d) rollout with $\Delta t=0.2$, trained at $\Delta t=0.1$")
ax.legend(fontsize=8)

save(fig, 11, "rnn_dynamics")
