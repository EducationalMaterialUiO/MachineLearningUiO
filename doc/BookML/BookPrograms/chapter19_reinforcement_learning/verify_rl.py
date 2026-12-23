"""Chapter 19: every number quoted in the chapter.

Ten blocks, in the order of the chapter.  Each prints the lines which are
quoted in the text, and the arrays behind the figures are written to
verify_results.npz for BookFigures/ch19_figures.py.

Run:  python verify_rl.py > verify.txt        (about four minutes)
"""
import time
import numpy as np

import gridworld as gw
from oscillator import (FORCES, TEST_BANK_SEED, POLICIES, step, initial_bank,
                        rollout, evaluate, random_policy)
from frozenlake import ARROWS, Lake, lake_model, backward_recursion
from dp_oscillator import (Grid, action_values, optimal_values, policy_values,
                           greedy_policy, uniform_probabilities,
                           random_policy_value, prefix_bound, lqr, quantized_lqr_policy)
from td_prediction import (mc_update, td_update, td_error_identity,
                           learning_curve, nstep_scan)
from td_control import CliffWalk, td_control, greedy_path, show_policy
from td_oscillator import q_learning, table_policy
from tabular import train_table, evaluate_rule
from qubit import QubitPulseEnv

OUT = {}                                  # arrays for the figures


def header(number, title):
    print(f"\n=== {number}. {title} ===")


# ----------------------------------------------------------------------
def block_oscillator():
    header(1, "the oscillator: one step, three policies by hand")
    print("  one step from (x, v) = (1, 0)")
    print("      f   v_next   x_next          R")
    for f in FORCES:
        x1, v1, r = step(1.0, 0.0, f)
        print(f"    {f:+3.0f}   {v1:+6.2f}   {x1:6.2f}   {r:9.5f}")
    bank = initial_bank(256, TEST_BANK_SEED)
    print("  mean return on the 256 test starts, final radius")
    for name, policy in POLICIES.items():
        e = evaluate(policy, bank)
        print(f"    {name.lower():20s} {e['mean_return']:7.3f} +/- {e['stderr']:.3f}"
              f"   {e['final_radius']:.3f}")


# ----------------------------------------------------------------------
def grid_lines(v, pi=None):
    names, lines = list(gw.ACTIONS), []
    for row in range(gw.N_ROWS):
        cells = []
        for col in range(gw.N_COLS):
            s = row * gw.N_COLS + col
            if (row, col) == gw.GOAL:
                cells.append("    G  ")
            elif gw.GRID[row, col] == -1:
                cells.append("   xx  ")
            else:
                arrow = gw.ARROWS[names[pi[s].argmax()]] if pi is not None else " "
                cells.append(f"{v[s]:5.2f} {arrow}")
        lines.append("   " + " ".join(cells))
    return "\n".join(lines)


def block_bellman():
    header(2, "the Bellman expectation equation on the grid world")
    P, R = gw.build_model()
    uniform = np.full(R.shape, 0.25)
    v = gw.evaluate_policy_exact(P, R, uniform)
    r_pi = (uniform * R).sum(axis=1)
    P_pi = np.einsum("sa,sat->st", uniform, P)
    print("  v_pi of the uniform random policy, gamma = 0.95")
    print(grid_lines(v))
    print(f"  residual max|v - r_pi - gamma P_pi v| = "
          f"{np.abs(v - r_pi - gw.GAMMA * P_pi @ v).max():.1e}")
    iterates = gw.evaluate_policy_iteratively(P, R, uniform)
    errors = np.abs(iterates - v).max(axis=1)
    print(f"  iterative evaluation: {len(iterates) - 1} sweeps to 1e-10")
    print("    sweep   max error   error(k)/error(k-1)")
    for k in (10, 50, 100, 200):
        print(f"    {k:5d}    {errors[k]:.2e}       {errors[k] / errors[k - 1]:.4f}")
    rho = np.abs(np.linalg.eigvals(gw.GAMMA * P_pi)).max()
    print(f"  spectral radius of gamma P_pi: {rho:.4f}")
    OUT.update(grid_v_random=v, grid_errors=errors)
    return P, R, v


def block_improvement(P, R):
    header(3, "policy iteration, value iteration, contraction")
    pi, v_star, history = gw.policy_iteration(P, R)
    free = (gw.GRID.ravel() == 0)
    print("  policy iteration: value of the start cell (4, 0)")
    for k, v in enumerate(history):
        gain = "" if k == 0 else (f"   min over states of the gain: "
                                  f"{(v - history[k - 1])[free].min():+.2f}")
        print(f"    evaluation {k + 1}:  {v[20]:6.3f}{gain}")
    print("  optimal values and an optimal policy")
    print(grid_lines(v_star, pi))
    v_vi, sweeps = gw.value_iteration(P, R)
    print(f"  value iteration: {len(sweeps) - 1} sweeps,"
          f" max difference {np.abs(v_vi - v_star).max():.1e}")
    q_star = R + gw.GAMMA * P @ v_star
    print(f"  residual of the optimality equation: "
          f"{np.abs(v_star - q_star.max(axis=1)).max():.1e}")
    rng = np.random.default_rng(0)
    T = lambda v: (R + gw.GAMMA * P @ v).max(axis=1)
    ratios = []
    for _ in range(10_000):
        u, w = rng.normal(size=(2, len(v_star)))
        ratios.append(np.abs(T(u) - T(w)).max() / np.abs(u - w).max())
    print(f"  ||Tu - Tw|| / ||u - w|| over 10000 random pairs:"
          f" max {max(ratios):.4f}")
    path, g = gw.grid_rollout(pi)
    print(f"  greedy rollout from (4, 0): {len(path) - 1} moves,"
          f" return {g:.3f}")
    OUT.update(grid_v_star=v_star, grid_pi=pi.argmax(axis=1),
               grid_vi=np.array(sweeps), grid_path=np.array(path))


# ----------------------------------------------------------------------
def block_lake():
    header(4, "the frozen lake: a finite horizon")
    P, R, terminal = lake_model()
    print("  p(. | s = 14, a = right):",
          {int(s2): round(float(p), 3) for s2, p in enumerate(P[14, 2]) if p})
    print("  best probability of reaching the goal from the start")
    for H in (10, 20, 50, 100, 200, 1000):
        print(f"    H = {H:4d}:  {backward_recursion(P, R, H)[0][0, 0]:.4f}")
    V, policy = backward_recursion(P, R, 100)
    for left in (100, 8):
        print(f"  optimal action in every cell, {left} steps left")
        print("\n".join("    " + " ".join(row)
                        for row in ARROWS[policy[100 - left]].reshape(4, 4)))
    v = Lake().exact_values()
    print(f"  uniform random policy: v_pi(start) = {v[0]:.4f}")


# ----------------------------------------------------------------------
def block_dp_oscillator():
    header(5, "the oscillator by dynamic programming")
    bank = initial_bank(256, TEST_BANK_SEED)
    print("  grid refinement: mean of V_0 on the test starts and the")
    print("  simulated return of the greedy policy")
    print("      n        h     <V_0>   simulated")
    for n in (81, 161, 321, 641):
        grid = Grid(n)
        V = optimal_values(grid)
        v0 = grid.interpolate(V[0], bank[:, 0], bank[:, 1]).mean()
        e = evaluate(greedy_policy(grid, V), bank)
        print(f"    {n:3d}   {grid.h:.4f}   {v0:.4f}     {e['mean_return']:.4f}")
    grid = Grid(321)
    V = optimal_values(grid)
    q = action_values(grid, V[1], np.array([1.0]), np.array([0.0]))[0]
    q_last = action_values(grid, V[80], np.array([1.0]), np.array([0.0]))[0]
    print("  action values at (x, v) = (1, 0)")
    print("      f     t = 0    t = 79")
    for f, a, b in zip(FORCES, q, q_last):
        print(f"    {f:+3.0f}   {a:.4f}  {b:.5f}")
    Vr = policy_values(grid, uniform_probabilities)
    P, c = random_policy_value()
    exact = -(np.einsum("ni,ij,nj->n", bank, P, bank).mean() + c)
    on_grid = grid.interpolate(Vr[0], bank[:, 0], bank[:, 1]).mean()
    axis = np.linspace(-2.5, 2.5, 251)
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    box = (np.abs(X) <= 1.5) & (np.abs(Y) <= 1.0)
    best = {t: action_values(grid, V[t + 1], X, Y).argmax(-1)
            for t in (0, 40, 70, 75, 77, 78, 79)}
    print("  grid policy in the region where episodes start:")
    print("  fraction with f = 0, and fraction which differs from t = 0")
    print("    decisions left   f = 0   differs")
    for t, actions in best.items():
        print(f"          {80 - t:2d}         {np.mean(actions[box] == 1):.3f}"
              f"    {np.mean(actions[box] != best[0][box]):.3f}")
    print("  uniform random policy, mean of v_pi on the test starts")
    print(f"    on the grid {on_grid:.4f}   quadratic form {exact:.4f}")
    gains, P0 = lqr()
    bound = -np.einsum("ni,ij,nj->n", bank, P0, bank).mean()
    print(f"  LQR gains: t = 0 {np.round(gains[0], 3)},"
          f" t = 79 {np.round(gains[-1], 3)}")
    dp = evaluate(greedy_policy(grid, V), bank)
    quantized = evaluate(quantized_lqr_policy(gains), bank)
    print("  the ladder: mean return on the 256 test starts")
    rows = [(name.lower(), evaluate(policy, bank)["mean_return"])
            for name, policy in POLICIES.items()]
    rows += [("quantized LQR", quantized["mean_return"]),
             ("dynamic programming", dp["mean_return"]),
             ("LQR, any real force", bound)]
    for name, value in rows:
        print(f"    {name:22s} {value:8.4f}")
    start = (np.array([1.2]), np.array([0.6]))
    print("  one episode from (1.2, 0.6)")
    traces = {}
    for name, policy in (("no force", POLICIES["No force"]),
                         ("quantized feedback", POLICIES["Quantized feedback"]),
                         ("dynamic programming", greedy_policy(grid, V))):
        ep = rollout(policy, *start)
        traces[name] = ep
        print(f"    {name:22s} G_0 = {ep['r'].sum():.3f}")
    OUT.update(osc_axis=axis,
               osc_policy_t0=best[0].astype(np.int8),
               osc_policy_t78=best[78].astype(np.int8),
               osc_trace_x=np.array([traces[k]["x"][:, 0] for k in traces]),
               osc_trace_v=np.array([traces[k]["v"][:, 0] for k in traces]),
               osc_trace_f=np.array([traces[k]["f"][:, 0] for k in traces]))

    print("  discrete decisions before LQR, upper bound on mean return")
    for depth in (0, 1, 4, 8):
        print(f"    {depth:2d}    {prefix_bound(bank, depth).mean():.5f}")



# ----------------------------------------------------------------------
def block_monte_carlo():
    header(6, "Monte Carlo prediction for the oscillator")
    P, c = random_policy_value()
    exact = -(P[0, 0] + c)
    ep = rollout(random_policy, np.full(100_000, 1.0), np.zeros(100_000), 0)
    g = ep["r"].sum(axis=0)
    print(f"  uniform random policy from (1, 0): exact {exact:.4f}")
    print(f"  standard deviation of one return: {g.std(ddof=1):.3f}")
    print("         N    estimate   standard error")
    for n in (10, 100, 1000, 10_000, 100_000):
        print(f"    {n:6d}    {g[:n].mean():8.4f}     {g[:n].std(ddof=1) / np.sqrt(n):.4f}")
    OUT.update(mc_returns=g[:10_000], mc_exact=exact)


# ----------------------------------------------------------------------
def block_td_prediction():
    header(7, "temporal-difference prediction on the lake")
    lake = Lake()
    print(f"  largest violation of the TD-error identity:"
          f" {td_error_identity(lake):.1e}")
    rng = np.random.default_rng(0)
    lengths = [len(lake.random_episode(rng)[0]) for _ in range(5000)]
    print(f"  mean length of an episode: {np.mean(lengths):.1f} steps")
    print("  RMS error of V after 50, 200, 500, 2000 episodes")
    curves = {}
    for name, update, alphas in (("Monte Carlo", mc_update, (0.01, 0.05)),
                                 ("TD(0)", td_update, (0.02, 0.1))):
        for alpha in alphas:
            curve = learning_curve(lake, update, alpha)
            curves[f"{name}, {alpha}"] = curve
            print(f"    {name:11s} alpha = {alpha:4.2f}  "
                  + "  ".join(f"{curve[k]:.4f}" for k in (49, 199, 499, 1999)))
    ns, alphas = (1, 2, 4, 8, 1000), (0.01, 0.02, 0.05, 0.1, 0.2)
    table = nstep_scan(lake, ns, alphas)
    print("  n-step TD: mean RMS error over the first 500 episodes")
    print("        n  " + " ".join(f"a={a:4.2f}" for a in alphas) + "    best")
    for n, row in zip(ns, table):
        label = "   MC" if n == 1000 else f"{n:5d}"
        print(f"    {label}  " + " ".join(f"{e:6.4f}" for e in row)
              + f"  {row.min():.4f}")
    OUT.update(td_curves=np.array(list(curves.values())),
               td_nstep=table, td_alphas=np.array(alphas))


# ----------------------------------------------------------------------
def block_cliff(runs=20):
    header(8, "SARSA, Q-learning and Expected SARSA on the cliff")
    env = CliffWalk()
    print("  mean reward per episode while learning (episodes 401-500,")
    print(f"  {runs} runs) and the return of the greedy path afterwards")
    curves, paths = [], []
    for method in ("sarsa", "q-learning", "expected sarsa"):
        rewards = np.array([td_control(env, method, seed=run)[1]
                            for run in range(runs)])
        Q, _ = td_control(env, method, seed=0)
        path, total = greedy_path(env, Q)
        curves.append(rewards.mean(axis=0))
        paths.append(np.array(path + [path[-1]] * (20 - len(path))))
        print(f"    {method:15s} {rewards[:, 400:].mean():7.1f}    {total:5.0f}")
        if method != "expected sarsa":
            print(show_policy(Q))
    OUT.update(cliff_curves=np.array(curves), cliff_paths=np.array(paths))


# ----------------------------------------------------------------------
def block_td_oscillator(sizes=(11, 21, 41, 81),
                        marks=(1024, 4096, 16384, 65536), seeds=(0, 1, 2)):
    header(9, "the oscillator with a table: Q-learning")
    bank = initial_bank(256, TEST_BANK_SEED)
    scores, tables = np.zeros((len(sizes), len(marks))), {}
    for k, n in enumerate(sizes):
        for seed in seeds:
            Q, saved = q_learning(n, marks[-1], seed=seed, checkpoints=marks)
            scores[k] += [evaluate(table_policy(Qc), bank)["mean_return"]
                          / len(seeds) for _, Qc in saved]
            tables.setdefault(n, Q)
    print("  mean return of the greedy policy on the test starts")
    print("    cells    values " + " ".join(f"{m:7d}" for m in marks))
    for n, row in zip(sizes, scores):
        print(f"    {n:2d} x {n:2d}  {3 * n * n:6d} "
              + " ".join(f"{s:7.3f}" for s in row))
    OUT.update(tdosc_sizes=np.array(sizes), tdosc_marks=np.array(marks),
               tdosc_scores=scores,
               tdosc_q21=tables[21].argmax(-1).astype(np.int8),
               tdosc_q81=tables[81].argmax(-1).astype(np.int8))


# ----------------------------------------------------------------------
def block_qubit(seeds=range(5)):
    header(10, "a qubit: the reward decides what can be learned")
    env = QubitPulseEnv(reward_mode="shaped", seed=0)
    rng, worst = np.random.default_rng(0), 0.0
    for _ in range(1000):                      # shaped rewards telescope
        env.reset()
        total, done = 0.0, False
        while not done:
            _, reward, done = env.step(int(rng.integers(env.n_actions)))
            total += reward
        worst = max(worst, abs(total - (env.fidelity() - env.total_cost)))
    print(f"  |sum of shaped rewards - terminal reward| <= {worst:.1e}")
    print("  fidelity of the greedy policy, 500 new episodes, 5 seeds")
    settings = (("Monte Carlo, terminal reward", "mc", "terminal"),
                ("Monte Carlo, shaped reward", "mc", "shaped"),
                ("SARSA, shaped reward", "sarsa", "shaped"),
                ("Q-learning, shaped reward", "q-learning", "shaped"),
                ("Q-learning, terminal reward", "q-learning", "terminal"))
    fidelities, curves = [], []
    for name, method, mode in settings:
        scores, during, returns = [], [], []
        for seed in seeds:
            env = QubitPulseEnv(reward_mode=mode, seed=seed)
            Q, score = train_table(env, method, seed=seed + 1)
            f, _, g = evaluate_rule(env, lambda s: int(np.argmax(Q[s])))
            scores.append(f)
            returns.append(g)
            during.append(score)
        fidelities.append(scores)
        curves.append(np.mean(during, axis=0))
        print(f"    {name:28s} {np.mean(scores):.4f} +/- "
              f"{np.std(scores, ddof=1):.4f}  return {np.mean(returns):.4f}")
    print("  fixed pulse sequences, no learning and no feedback")
    env, fixed = QubitPulseEnv(), []
    for k in (5, 6, 7):
        f, sd, g = evaluate_rule(env, lambda s, k=k: 1 if s[0] < k else 0)
        fixed.append(f)
        print(f"    {k} pulses +x, then wait    {f:.4f}   return {g:.4f}")
    OUT.update(qubit_fidelities=np.array(fidelities),
               qubit_curves=np.array(curves), qubit_fixed=np.array(fixed))


if __name__ == "__main__":
    start = time.time()
    print("Chapter 19, verify_rl.py: foundations of reinforcement learning")
    block_oscillator()
    P, R, v = block_bellman()
    block_improvement(P, R)
    block_lake()
    block_dp_oscillator()
    block_monte_carlo()
    block_td_prediction()
    block_cliff()
    block_td_oscillator()
    block_qubit()
    np.savez_compressed("verify_results.npz", **OUT)
    import sys
    print(f"total time {time.time() - start:.0f} s", file=sys.stderr)
