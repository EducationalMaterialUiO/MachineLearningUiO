"""Chapter 20: every number quoted in the chapter.

Five blocks: the identities behind the policy gradient, checked numerically;
the three ways of training the network; the diagnostics of one PPO run; the
comparison with the grid policy from dynamic programming; and the scan
over the parameter lambda of the generalized advantage estimate.  The
arrays behind the figures are written to ppo_results.npz for
BookFigures/ch20_figures.py.

Run:  python run_ppo.py > ppo.txt        (about nine minutes on one core)
"""
import sys
import time
import numpy as np
import torch
from torch.distributions import Categorical

from oscillator import (FORCES, TEST_BANK_SEED, initial_bank, evaluate,
                        rollout, zero_policy, feedback_policy)
from dp_oscillator import Grid, optimal_values, greedy_policy, action_values, lqr
from ppo import (Config, ActorCritic, VALIDATION_BANK_SEED, observe, collect,
                 gae, returns_from_rewards, train, evaluate_network)

SEEDS = (7, 19, 42)
OUT = {}


def header(number, title):
    print(f"\n=== {number}. {title} ===")


# ----------------------------------------------------------------------
def block_identities():
    header(1, "the identities behind the policy gradient")
    # (a) d log pi(a) / d z_j = 1[j = a] - pi(j) for the softmax policy
    z = torch.tensor([-0.2, 0.3, 0.8], dtype=torch.float64, requires_grad=True)
    pi = torch.softmax(z, 0)
    worst, score = 0.0, []
    for a in range(3):
        grad, = torch.autograd.grad(Categorical(logits=z).log_prob(torch.tensor(a)), z)
        formula = torch.eye(3, dtype=torch.float64)[a] - pi.detach()
        worst = max(worst, (grad - formula).abs().max().item())
        score.append(grad)
    score = torch.stack(score)                    # score[a, j]
    print("  logits (-0.2, 0.3, 0.8): pi =", pi.detach().numpy().round(4))
    print(f"  softmax score, autograd against the formula: {worst:.1e}")
    # (b) the expected score vanishes, so that a baseline costs nothing
    print(f"  |sum_a pi(a) grad log pi(a)| = "
          f"{(pi.detach() @ score).abs().max().item():.1e}")
    # (c) a three-armed bandit: exact gradient against the estimator
    rewards = torch.tensor([-10.0, -11.0, -9.0], dtype=torch.float64)
    p = pi.detach()
    J = (p * rewards).sum()
    exact = p * (rewards - J)
    rng = np.random.default_rng(0)
    actions = rng.choice(3, size=200_000, p=p.numpy())
    plain = rewards[actions, None] * score[actions]
    centered = (rewards[actions, None] - J) * score[actions]
    print("  bandit with rewards (-10, -11, -9): J =", round(J.item(), 4))
    print("    exact gradient          ", exact.numpy().round(4))
    print("    estimate, no baseline   ", plain.mean(0).numpy().round(4))
    print("    estimate, baseline b = J", centered.mean(0).numpy().round(4))
    print(f"    mean component SD:"
          f" {plain.std(0).mean().item():.3f} and {centered.std(0).mean().item():.3f}")
    # Exact trace of the gradient covariance, summing over the three arms.
    weights = p * score.square().sum(1)
    best = (weights @ rewards) / weights.sum()
    print(f"    minimum-trace baseline: {best:.6f}")
    for label, b in (("0", 0.), ("J", J), ("best", best)):
        trace = weights @ (rewards - b).square() - exact.square().sum()
        print(f"    covariance trace, b = {label}: {trace:.6f}")
    # (d) the gradient of the surrogate at the old parameters
    torch.manual_seed(0)
    model = ActorCritic()
    batch = collect(model, np.random.default_rng(0), Config())
    dist, _ = model(batch["obs"])
    logp = dist.log_prob(batch["act"])
    actor = list(model.features.parameters()) + list(model.actor.parameters())
    g_pg = torch.autograd.grad((batch["adv"] * logp).mean(), actor,
                               retain_graph=True)
    ratio = (logp - batch["old_logp"]).exp()
    g_sur = torch.autograd.grad((ratio * batch["adv"]).mean(), actor)
    diff = max((a - b).abs().max().item() for a, b in zip(g_pg, g_sur))
    size = max(a.abs().max().item() for a in g_pg)
    print(f"  surrogate against policy gradient at the old parameters:")
    print(f"    largest component {size:.4f}, largest difference {diff:.1e}")
    # (e) the two ends of the generalized advantage estimate
    rewards = torch.randn(80, 5, dtype=torch.float64)
    values = torch.randn(80, 5, dtype=torch.float64)
    full = returns_from_rewards(rewards) - values
    next_values = torch.cat((values[1:], torch.zeros_like(values[:1])))
    delta = rewards + next_values - values
    print(f"  GAE(1) against G - V:  "
          f"{(gae(rewards, values, 1.0) - full).abs().max():.1e}")
    print(f"  GAE(0) against delta:  "
          f"{(gae(rewards, values, 0.0) - delta).abs().max():.1e}")


# ----------------------------------------------------------------------
def validation_curve(history):
    rows = [row for row in history if "validation_return" in row]
    return (np.array([row["transitions"] for row in rows]),
            -np.array([row["validation_return"] for row in rows]))


def references(bank, grid, V):
    gains, P0 = lqr()
    return {"no force": evaluate(zero_policy, bank)["mean_return"],
            "feedback": evaluate(feedback_policy, bank)["mean_return"],
            "grid DP": evaluate(greedy_policy(grid, V), bank)["mean_return"],
            "LQR bound": -np.einsum("ni,ij,nj->n", bank, P0, bank).mean()}


def block_methods(grid, V):
    header(2, "three ways to use the same episode budget")
    settings = {"REINFORCE": ("reinforce", Config(alpha=3e-3)),
                "with baseline": ("baseline", Config(alpha=3e-3)),
                "PPO, 120 batches": ("ppo", Config()),
                "PPO, 600 batches": ("ppo", Config(updates=600))}
    bank = initial_bank(256, TEST_BANK_SEED)
    runs = {}
    print("  mean return on the 256 test starts, three seeds: mean,")
    print("  standard deviation over the seeds, and final radius")
    print("                      sampled actions       greedy actions")
    for name, (method, config) in settings.items():
        runs[name] = [train(method, seed, config, verbose=False) for seed in SEEDS]
        cells = []
        for greedy in (False, True):
            scores = [evaluate_network(model, bank, greedy) for model, _ in runs[name]]
            means = np.array([s["mean_return"] for s in scores])
            radius = np.mean([s["final_radius"] for s in scores])
            cells.append(f"{means.mean():6.3f} ({means.std(ddof=1):.3f}) {radius:.3f}")
        print(f"  {name:17s} " + "  ".join(cells), flush=True)
        curves = [validation_curve(history) for _, history in runs[name]]
        key = name.split(",")[0].replace(" ", "_").lower() + \
            ("_600" if "600" in name else "")
        OUT[f"curve_{key}"] = np.array([c[1] for c in curves])
        OUT[f"transitions_{key}"] = curves[0][0]
    test = references(bank, grid, V)
    OUT["test_refs"] = np.array(list(test.values()))
    for name, value in test.items():
        print(f"  {name:17s} {value:6.3f}")
    slow = [evaluate_network(train(m, 7, Config(), verbose=False)[0], bank)["mean_return"]
            for m in ("reinforce", "baseline")]
    print("  one-step methods with alpha = 3e-4 (seed 7):")
    print(f"    REINFORCE {slow[0]:.2f}, with baseline {slow[1]:.2f}")
    val = references(initial_bank(128, VALIDATION_BANK_SEED), grid, V)
    print("  references on the 128 validation starts")
    for name, value in val.items():
        print(f"  {name:17s} {value:6.3f}")
    OUT["validation_refs"] = np.array(list(val.values()))
    return runs


def block_diagnostics(runs):
    header(3, "inside one PPO run (seed 7, 600 batches)")
    history = runs["PPO, 600 batches"][0][1][1:]
    for key in ("entropy", "kl", "clip_fraction", "value_mse"):
        OUT[f"diag_{key}"] = np.array([row[key] for row in history])
    print("    batch   entropy      KL    outside   critic MSE")
    for k in (1, 20, 120, 300, 600):
        row = history[k - 1]
        print(f"    {k:5d}    {row['entropy']:.3f}   {row['kl']:.4f}"
              f"    {100 * row['clip_fraction']:4.1f}%    {row['value_mse']:.2e}")
    kl = OUT["diag_kl"]
    clip = OUT["diag_clip_fraction"]
    print(f"  entropy of the uniform policy: log 3 = {np.log(3):.3f}")
    print(f"  largest KL divergence {kl.max():.4f} (threshold 0.02);")
    print(f"  ratios outside: mean {100 * clip.mean():.1f}%, largest {100 * clip.max():.1f}%;")
    print("  epochs used per batch:",
          sorted({row["epochs_used"] for row in history}))


@torch.no_grad()
def policy_on_grid(model, t, axis):
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    dist, _ = model(observe(X.ravel().astype(np.float32),
                            Y.ravel().astype(np.float32), t))
    return X, Y, dist.probs.numpy().reshape(X.shape + (3,))


def block_policy(runs, grid, V):
    header(4, "the network against the grid policy")
    short, long = runs["PPO, 120 batches"][0][0], runs["PPO, 600 batches"][0][0]
    axis = np.linspace(-2.5, 2.5, 251)
    X, Y, p_short = policy_on_grid(short, 0, axis)
    X, Y, p_long = policy_on_grid(long, 0, axis)
    best = action_values(grid, V[1], X, Y).argmax(axis=-1)
    inside = (np.abs(X) <= 1.5) & (np.abs(Y) <= 1.0)
    print("  same force as dynamic programming at t = 0, in % of the")
    print("  starting region and of the square [-2.5, 2.5]^2")
    for name, probs in (("PPO, 120 batches", p_short), ("PPO, 600 batches", p_long)):
        agree = probs.argmax(-1) == best
        print(f"    {name}   {100 * agree[inside].mean():3.0f}   {100 * agree.mean():3.0f}")
    start = np.array([[1.2, 0.6]])
    optimal = rollout(greedy_policy(grid, V), 1.2, 0.6)
    traces = [evaluate_network(short, start, seed=73, trace=True),
              evaluate_network(long, start, seed=73, trace=True)]
    print("  one episode from (1.2, 0.6), sampled actions")
    for name, tr in zip(("PPO, 120 batches", "PPO, 600 batches"), traces):
        print(f"    {name}      G_0 = {tr['mean_return']:.3f}")
    print(f"    dynamic programming   G_0 = {optimal['r'].sum():.3f}")
    with torch.no_grad():
        dist, value = long(observe(np.array([1.0], np.float32),
                                   np.array([0.0], np.float32), 0))
    print("  PPO (600) at (x, v, t) = (1, 0, 0): pi =",
          dist.probs.numpy().round(3)[0], f"critic {value.item():.3f}")
    OUT.update(map_axis=axis, map_short=p_short.argmax(-1).astype(np.int8),
               map_long=p_long.argmax(-1).astype(np.int8),
               map_long_max=p_long.max(-1).astype(np.float32),
               map_dp=best.astype(np.int8),
               trace_x=np.array([t["x"][:, 0] for t in traces] + [optimal["x"][:, 0]]),
               trace_v=np.array([t["v"][:, 0] for t in traces] + [optimal["v"][:, 0]]),
               trace_f=np.array([t["f"][:, 0] for t in traces] + [optimal["f"][:, 0]]))


def block_gae(lams=(0.0, 0.5, 0.8, 0.9, 0.95, 1.0)):
    header(5, "generalized advantage estimates in PPO, 120 batches")
    bank = initial_bank(256, TEST_BANK_SEED)
    print("    lambda    mean      seed 7   seed 19   seed 42")
    scores_all, curves_all = [], []
    for lam in lams:
        scores, curves = [], []
        for seed in SEEDS:
            model, history = train("ppo", seed, Config(lam=lam), verbose=False)
            scores.append(evaluate_network(model, bank)["mean_return"])
            curves.append(validation_curve(history)[1])
        scores_all.append(scores)
        curves_all.append(np.mean(curves, axis=0))
        print(f"     {lam:4.2f}   {np.mean(scores):8.3f}   "
              + "  ".join(f"{s:8.3f}" for s in scores), flush=True)
    OUT.update(gae_lams=np.array(lams), gae_scores=np.array(scores_all),
               gae_curves=np.array(curves_all))


if __name__ == "__main__":
    start = time.time()
    torch.set_num_threads(1)
    print("Chapter 20, run_ppo.py: policy gradient methods")
    print("PyTorch", torch.__version__.split("+")[0])
    block_identities()
    grid = Grid(321)
    V = optimal_values(grid)
    runs = block_methods(grid, V)
    block_diagnostics(runs)
    block_policy(runs, grid, V)
    block_gae()
    np.savez_compressed("ppo_results.npz", **OUT)
    print(f"total time {time.time() - start:.0f} s", file=sys.stderr)
