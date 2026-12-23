"""Chapter 21: the eight experiments of the chapter.

Run in a separate directory as described in README.md to keep the archive.

The output is a sequence of numbered blocks, and the chapter quotes lines
of them.  The arrays behind the figures are written to
chapter21_results.pkl, which BookFigures/ch21_figures.py plots.  The
training runs use PyTorch, and their numbers depend on its version; those
quoted in the chapter are for version 2.15.
"""
import argparse
import pickle

import numpy as np

from divergence import baird, baird_features, baird_sampled, two_state
from linear_fa import exact_value, signed_errors, test_states
from qubit_network import (evaluate_pulses, myopic_policy, no_pulse_policy,
                           random_pulse_policy)
import exp_approximation as fa
import exp_deep as deep

NAMES = {"Monte Carlo targets": "Monte Carlo",
         "TD targets": "TD",
         "TD, copy every batch": "TD, copy every batch",
         "TD, copy every 5 batches": "TD, copy every 5",
         "Monte Carlo, 3 x step size": "Monte Carlo, 3 alpha",
         "TD, 3 x step size": "TD, 3 alpha"}


def header(number, title):
    print(f"=== {number}. {title}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2,
                        help="parallel training processes, or 1 to run serially")
    workers = parser.parse_args().workers
    out = {}

    header(1, "References and the action gap")
    refs = out["refs"] = deep.references()
    print("  controller   validation     test")
    for name, (a, b) in refs.items():
        print(f"  {deep.LABELS.get(name, name):10s}   {a:10.3f}  {b:7.3f}")
    grid = deep.Grid()
    values = deep.optimal_values(grid)
    bank = deep.initial_bank(256, deep.TEST_BANK_SEED).astype(float)
    q = np.sort(deep.action_values(grid, values[1], bank[:, 0],
                                   bank[:, 1]), axis=-1)
    gap = q[:, -1] - q[:, -2]
    print(f"  mean of |max_a q_grid(S_0, a)|   {np.abs(q[:, -1]).mean():.3f}")
    print(f"  mean gap to the second best  {gap.mean():.4f}")
    print(f"  median gap                   {np.median(gap):.4f}")

    header(2, "A value network for the random policy")
    errors = out["value"] = deep.experiment_value(workers=workers)
    print("  RMS error on the test states after")
    print("  batches of 2560 transitions      10     50    100    300")
    for name, e in errors.items():
        m = e.mean(axis=0)
        print(f"  {NAMES[name]:26s} {m[10]:6.2f} {m[50]:6.2f} {m[100]:6.2f}"
              f" {m[-1]:6.2f}")

    header(3, "Deep Q-networks")
    results = out["dqn"] = deep.experiment_dqn(workers=workers)
    print("  return of the greedy policy on the 256 test starts")
    print("  variant               mean   three seeds")
    for name, runs in results.items():
        test = np.array([r["test"]["mean_return"] for r in runs])
        print(f"  {deep.LABELS.get(name, name):18s} {test.mean():7.3f}   "
              + " ".join(f"{x:.3f}" for x in test))

    header(4, "What the Q-network believes")
    print("  mean of max_a q(S_0, a) on the test starts, the return,")
    print("  and the share of starts with a positive estimate")
    for name in ("DQN", "Double DQN", "DQN, 600 batches"):
        runs = results[name]
        belief = np.mean([r["test"]["belief"] for r in runs])
        got = np.mean([r["test"]["mean_return"] for r in runs])
        share = [deep.positive_share(r["weights"]) for r in runs]
        print(f"  {name:18s} {belief:7.3f} {got:7.3f}   "
              + " ".join(f"{100 * x:3.0f}%" for x in share))
    for name in ("DQN", "DQN, 600 batches"):
        said = np.mean([deep.curve(r, "validation_belief")[1]
                        for r in results[name]], axis=0)
        print(f"  {name}: largest belief in training {said.max():.3f}")

    header(5, "Linear function approximation: three reference fits")
    states = test_states()
    exact = exact_value(*states)
    print(f"  v_pi on the test states: mean {exact.mean():.3f},"
          f" std {exact.std():.3f}")
    table = out["limits"] = fa.experiment_limits()
    print("  RMS error    d  episodes   best  Monte Carlo     TD")
    for name, rows in table.items():
        for n, e in zip((100, 1000, 4000), rows):
            print(f"  {name:10s} {e['d']:3d}  {n:8d}  {e['best']:5.3f}"
                  f"  {e['mc']:11.3f}  {e['td']:5.3f}")
    print("  table, 4000 episodes: mean error in a time bin")
    print("                    all   first   fifth    last")
    for key, row in signed_errors().items():
        label = dict(mc="Monte Carlo", td="TD fixed point")[key]
        print(f"  {label:15s}" + "".join(f" {x:7.3f}" for x in row))

    header(6, "Divergence")
    print("  two states, one weight, alpha = 0.1, w_0 = 1")
    for gamma in (0.4, 0.5, 0.9):
        w = two_state(gamma)
        print(f"  gamma = {gamma}: w after 10, 50 cycles"
              f" {w[10]:7.3f} {w[50]:8.3f}")
    w = two_state(0.9, on_policy=True)
    print(f"  gamma = 0.9, both states:        {w[10]:7.4f} {w[50]:8.1e}")
    print("  Baird, largest |w| after      0    100    500   1000 steps")
    for name, h in (("expected, behavior", baird()),
                    ("expected, target", baird(distribution="target")),
                    ("sampled", baird_sampled()),
                    ("sampled, a table", baird_sampled(tabular=True))):
        print(f"  {name:22s}" + "".join(f" {np.abs(h[k]).max():6.2f}"
                                        for k in (0, 100, 500, 1000)))
    h = baird()
    print("  value of the seventh state after 1000 steps:"
          f" {baird_features()[6] @ h[-1]:.1f}")

    header(7, "A continuous force")
    crefs = out["continuous_refs"] = fa.continuous_references()
    print("  reference                  test  validation")
    for key, (a, b) in crefs.items():
        name = key if isinstance(key, str) else f"grid DP, {key:2d} forces"
        print(f"  {name:22s} {a:8.3f}  {b:10.3f}")
    cruns = out["continuous"] = fa.experiment_continuous(workers=workers)
    for name, label in (("greedy", "mean force"), ("sampled", "sampled")):
        r = np.array([run[name] for run in cruns])
        print(f"  Gaussian PPO, {label:10s} {r.mean():.3f}   "
              + " ".join(f"{x:.3f}" for x in r))
    for k in (20, 120, 600):
        r = [run["history"][k]["validation_return"] for run in cruns]
        s = [run["history"][k]["sigma"] for run in cruns]
        print(f"  after {k:3d} batches: validation {np.mean(r):.3f},"
              f" sigma {np.mean(s):.3f}")

    header(8, "A qubit and any target state")
    qruns = out["qubit"] = fa.experiment_qubit(workers=workers)
    print("  mean fidelity over 4096 random targets, pulses used")
    for name, policy in (("no pulse", no_pulse_policy),
                         ("random pulses", random_pulse_policy),
                         ("one step ahead", myopic_policy)):
        e = evaluate_pulses(policy)
        print(f"  {name:28s} {e['fidelity']:.4f}  {e['pulses']:4.1f}")
    for mode, updates in sorted({(r["mode"], r["updates"]) for r in qruns}):
        group = [r for r in qruns
                 if (r["mode"], r["updates"]) == (mode, updates)]
        f = np.mean([r["fidelity"] for r in group])
        p = np.mean([r["pulses"] for r in group])
        print(f"  PPO, {mode:8s} {updates:4d} batches   {f:.4f}  {p:4.1f}")

    with open("chapter21_results.pkl", "wb") as handle:
        pickle.dump(out, handle)
