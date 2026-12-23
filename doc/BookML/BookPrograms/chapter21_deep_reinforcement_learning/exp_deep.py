"""Experiments of Chapter 21 (deep): the functions which
run_chapter21.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch21_figures.py.
"""
from experiment_pool import run_many
import numpy as np
import torch
from oscillator import HORIZON, TEST_BANK_SEED, initial_bank, evaluate
from oscillator import zero_policy, feedback_policy
from dp_oscillator import Grid, optimal_values, action_values, greedy_policy
from value_network import train_value
from dqn import Config, QNetwork, train, evaluate_q, observe
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
VALUE_RUNS = {"Monte Carlo targets": dict(target="mc"),
              "TD targets": dict(target="td"),
              "TD, copy every batch": dict(target="td-target", refresh=1),
              "TD, copy every 5 batches": dict(target="td-target", refresh=5),
              "Monte Carlo, 3 x step size": dict(target="mc", alpha=3e-3),
              "TD, 3 x step size": dict(target="td", alpha=3e-3)}
DQN_RUNS = {"DQN": dict(),
            "no target network": dict(refresh=1),
            "no replay buffer": dict(capacity=256),
            "neither": dict(refresh=1, capacity=256),
            "Double DQN": dict(double=True),
            "DQN, 600 batches": dict(batches=600)}


# Keep the original keys for the archived weights and learning curves.
LABELS = {"optimum": "grid DP", "no target network": "online target",
          "no replay buffer": "short replay", "neither": "online + short"}


def value_job(job):
    name, seed, batches = job
    torch.set_num_threads(1)
    return train_value(seed=seed, batches=batches, **VALUE_RUNS[name])[1]


def experiment_value(names=tuple(VALUE_RUNS), seeds=(0, 1, 2), batches=300, workers=2):
    """RMS error of the value network after every batch: {name: [seed, batch]}."""
    jobs = [(name, seed, batches) for name in names for seed in seeds]
    errors = run_many(value_job, jobs, workers)
    return {name: np.array(errors[k * len(seeds):(k + 1) * len(seeds)])
            for k, name in enumerate(names)}


def dqn_job(job):
    name, seed = job
    model, history = train(seed, Config(**DQN_RUNS[name]), verbose=False)
    test = evaluate_q(model, initial_bank(256, TEST_BANK_SEED))
    return dict(history=history, test=test, weights=model.state_dict())


def experiment_dqn(names=tuple(DQN_RUNS), seeds=(7, 19, 42), workers=2):
    """Train every variant with every seed: {name: [result of each seed]}."""
    jobs = [(name, seed) for name in names for seed in seeds]
    results = run_many(dqn_job, jobs, workers)
    return {name: results[k * len(seeds):(k + 1) * len(seeds)]
            for k, name in enumerate(names)}


def curve(result, key="validation_return"):
    """(transitions, values) of the rows of a history which have `key`."""
    rows = [row for row in result["history"] if key in row]
    return (np.array([row["transitions"] for row in rows]),
            np.array([row[key] for row in rows]))


def references():
    """Returns of the controllers of weeks 1 and 2 on the validation starts
    and on the test starts."""
    grid = Grid()
    optimum = greedy_policy(grid, optimal_values(grid))
    out = {}
    for name, policy in (("no force", zero_policy), ("feedback", feedback_policy),
                         ("optimum", optimum)):
        out[name] = (evaluate(policy, initial_bank(128, 12001))["mean_return"],
                     evaluate(policy, initial_bank(256, TEST_BANK_SEED))["mean_return"])
    return out


def print_value(errors):
    print("RMS error of the value network on the test states, mean of the seeds")
    print("(smallest and largest at the end)")
    print(f"  {'batches of 2560 transitions':28s}    10     25     50    100    300")
    for name, e in errors.items():
        m = e.mean(axis=0)
        print(f"  {name:28s} {m[10]:6.3f} {m[25]:6.3f} {m[50]:6.3f} {m[100]:6.3f}"
              f" {m[-1]:6.3f}   ({e[:, -1].min():.3f}, {e[:, -1].max():.3f})")


def print_dqn(results):
    print("Return of the greedy policy on the 256 test starts, mean (each seed);")
    print("belief: mean of max_a q(S_0, a) on the same starts; worst: the lowest")
    print("validation return in the second half of the training")
    for name, runs in results.items():
        test = np.array([r["test"]["mean_return"] for r in runs])
        belief = np.mean([r["test"]["belief"] for r in runs])
        worst = min(curve(r)[1][len(curve(r)[1]) // 2:].min() for r in runs)
        print(f"  {LABELS.get(name, name):18s} {test.mean():7.3f}  (" + ", ".join(f"{x:.3f}" for x in test)
              + f")   belief {belief:6.3f}   worst {worst:6.3f}")


def positive_share(weights):
    """Share of the test starts where the network claims max_a q(S_0, a) > 0.
    Every reward is nonpositive, so that no true action value is positive."""
    model = QNetwork()
    model.load_state_dict(weights)
    bank = initial_bank(256, TEST_BANK_SEED)
    with torch.no_grad():
        q = model(observe(bank[:, 0], bank[:, 1], 0)).max(dim=1).values
    return float((q > 0).float().mean())


def print_gap():
    """The action gap: how much the choice of one force matters."""
    grid = Grid()
    values = optimal_values(grid)
    bank = initial_bank(256, TEST_BANK_SEED).astype(float)
    q = np.sort(action_values(grid, values[1], bank[:, 0], bank[:, 1]), axis=-1)
    gap = q[:, -1] - q[:, -2]
    print("Grid DP action values at t = 0 on the test starts:")
    print(f"  mean of |max_a q_grid|: {np.abs(q[:, -1]).mean():.3f};  mean gap between the best"
          f" and the second best force: {gap.mean():.4f};  median {np.median(gap):.4f}")
