"""Experiments of Chapter 22 (beliefs): the functions which
run_chapter22.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch22_figures.py.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from oscillator import TEST_BANK_SEED, initial_bank
from dp_oscillator import Grid, optimal_values
from dqn import Config
from belief import solve_belief, sensing_region, bayes_optimal, greedy_value, simulated_regret
from corridor import GOAL, WALK_COST, run_method, known_return, threshold
from ensemble_dqn import EnsembleQ, train, evaluate_ensemble, calibration, outside_states
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"


def run_many(function, jobs, workers):
    """function(job) for all jobs, in `workers` processes (1: in this one)."""
    if workers == 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, jobs))


def experiment_bayes(horizons=(10, 20, 50, 100, 200, 300)):
    """Bayesian regret against the horizon: exact for the optimal rule and
    for greedy, simulated (20 000 bandits from the prior) for the others."""
    table = {"optimal": [], "greedy": [], "thompson": [], "bayes-ucb": [], "ucb1": []}
    for T in horizons:
        table["optimal"].append(2 * T / 3 - bayes_optimal(T, keep=False)[0][0, 0][0, 0])
        table["greedy"].append(2 * T / 3 - greedy_value(T))
        for method in ("thompson", "bayes-ucb", "ucb1"):
            table[method].append(simulated_regret(method, T)[0])
    return horizons, {k: np.array(v) for k, v in table.items()}


def experiment_corridor(worlds=(0.85, 0.45), seeds=range(200)):
    return {p: {m: [run_method(m, p, seed=s) for s in seeds]
                for m in ("mean", "sampling", "optimism")} for p in worlds}


def print_corridor(results):
    print(f"Walking only: return {1 - GOAL * WALK_COST:.3f}; the optimal policy jumps if"
          f" p > {threshold():.3f}")
    for p_true, runs in results.items():
        print(f"  p = {p_true}: return with p known {known_return(p_true):.3f}")
        for method, data in runs.items():
            returns = np.array([r[0] for r in data])
            failed = np.array([r[2] for r in data]).sum(axis=1)
            never = np.mean([r[1].sum() == 0 for r in data])
            print(f"    {method:9s} return, episodes 1-20: {returns[:, :20].mean():.3f},"
                  f" 21-200: {returns[:, 20:].mean():.3f}; failed jumps {failed.mean():.1f}"
                  f" (largest {failed.max():.0f}); never jumped {100 * never:.0f}%")


def ensemble_job(job):
    explore, seed, batches = job
    model, history = train(seed, explore, config=Config(batches=batches), verbose=False)
    bank = initial_bank(256, TEST_BANK_SEED)
    grid = Grid()
    exact = optimal_values(grid)
    return dict(explore=explore, seed=seed, batches=batches, history=history,
                test=evaluate_ensemble(model, bank),
                weights={k: v.cpu().numpy().copy() for k, v in model.state_dict().items()},
                inside=calibration(model, bank[:, 0], bank[:, 1], grid, exact),
                outside=calibration(model, *outside_states(), grid, exact))


def experiment_ensemble(seeds=(7, 19, 42), long_run=600, workers=2):
    jobs = [(explore, seed, 120) for explore in ("sample", "ucb") for seed in seeds]
    jobs += [("sample", seed, long_run) for seed in seeds] if long_run else []
    return run_many(ensemble_job, jobs, workers)


def print_ensemble(runs):
    print("Ensembles of 5 Q-networks: return of the greedy policy of the mean on the")
    print("test starts; then, against the interpolated grid values at t = 0: RMS error,")
    print("bias, spread of the members, and how often |error| < 2 spreads")
    for explore, batches in sorted({(r["explore"], r["batches"]) for r in runs}):
        group = [r for r in runs if (r["explore"], r["batches"]) == (explore, batches)]
        test = np.array([r["test"] for r in group])
        print(f"  {explore:6s} {batches:4d} batches: {test.mean():.3f}  ("
              + ", ".join(f"{x:.3f}" for x in test) + ")")
        for where in ("inside", "outside"):
            c = {k: np.mean([r[where][k] for r in group])
                 for k in ("rms_error", "bias", "spread", "coverage")}
            seeds = ", ".join(f"{100 * r[where]['coverage']:.0f}%" for r in group)
            print(f"      {where:8s} RMS error {c['rms_error']:.3f}, bias {c['bias']:+.3f},"
                  f" spread {c['spread']:.3f}, covered {100 * c['coverage']:.0f}% ({seeds})")
