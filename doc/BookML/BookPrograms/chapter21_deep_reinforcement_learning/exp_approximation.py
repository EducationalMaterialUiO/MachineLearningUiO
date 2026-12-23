"""Experiments of Chapter 21 (approximation): the functions which
run_chapter21.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch21_figures.py.
"""
from experiment_pool import run_many
import numpy as np
import torch
from oscillator import HORIZON, FORCES, TEST_BANK_SEED, step, initial_bank
from dp_oscillator import Grid, optimal_values, action_values, lqr
from linear_fa import FEATURES, limits, sgd_prediction, update_footprint
from divergence import two_state, baird, baird_sampled
from ppo import Config
from continuous_ppo import GaussianActorCritic, train_gaussian, evaluate_gaussian
from continuous_ppo import lqr_return, optimum_with_forces
from qubit_network import train_qubit, evaluate_pulses, pulse_network_policy
from qubit_network import no_pulse_policy, random_pulse_policy, myopic_policy
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"


def experiment_limits(episodes=(100, 1000, 4000)):
    """The three limits for every feature map and several sizes of the data."""
    return {name: [limits(name, n) for n in episodes] for name in FEATURES}


def print_limits(table, episodes=(100, 1000, 4000)):
    print("RMS error on the test states of the three limits (no step size):")
    print(f"  {'features':10s} {'d':>4s} {'episodes':>9s} {'best fit':>9s}"
          f" {'Monte Carlo':>12s} {'TD fixed point':>15s}")
    for name, rows in table.items():
        for n, e in zip(episodes, rows):
            print(f"  {name:10s} {e['d']:4d} {n:9d} {e['best']:9.3f} {e['mc']:12.3f}"
                  f" {e['td']:15.3f}")


def continuous_job(job):
    seed, updates = job
    model, history = train_gaussian(seed, Config(updates=updates), verbose=False)
    bank = initial_bank(256, TEST_BANK_SEED)
    return dict(history=history, weights=model.state_dict(),
                greedy=evaluate_gaussian(model, bank, True)["mean_return"],
                sampled=evaluate_gaussian(model, bank, False)["mean_return"])


def experiment_continuous(seeds=(7, 19, 42), updates=600, workers=2):
    return run_many(continuous_job, [(seed, updates) for seed in seeds], workers)


def continuous_references(numbers=(3, 5, 9, 17, 33)):
    """Returns on the test starts and on the validation starts."""
    test, validation = initial_bank(256, TEST_BANK_SEED), initial_bank(128, 12001)
    refs = {"LQR, any force": (lqr_return(test), lqr_return(validation)),
            "LQR, clipped": (lqr_return(test, 2.0), lqr_return(validation, 2.0))}
    grid = Grid()
    for n in numbers:
        refs[n] = (optimum_with_forces(n, test, grid),
                   optimum_with_forces(n, validation, grid))
    return refs


def qubit_job(job):
    mode, seed, updates = job
    config = Config(n_episodes=256, updates=updates, hidden=64, lr=1e-3)
    model, history = train_qubit(seed, mode, config, verbose=False)
    e = evaluate_pulses(pulse_network_policy(model))
    down = np.tile([0.0, 0.0, -1.0], (4096, 1))
    return dict(mode=mode, seed=seed, updates=updates, weights=model.state_dict(),
                training=np.array([row["fidelity"] for row in history]),
                fidelity=e["fidelity"], pulses=e["pulses"], all=e["all"],
                targets=e["targets"],
                inversion=evaluate_pulses(pulse_network_policy(model), targets=down)["fidelity"])


def experiment_qubit(seeds=(0, 1, 2), updates=300, long_run=1000, workers=2):
    jobs = [(mode, seed, updates) for mode in ("shaped", "terminal") for seed in seeds]
    if long_run:
        jobs.append(("shaped", seeds[0], long_run))
    return run_many(qubit_job, jobs, workers)


def print_qubit(runs):
    print("Mean fidelity over 4096 random targets, and pulses used:")
    for name, policy in (("no pulse", no_pulse_policy), ("random pulses", random_pulse_policy),
                         ("one step ahead", myopic_policy)):
        e = evaluate_pulses(policy)
        print(f"  {name:28s} {e['fidelity']:.4f} ({e['stderr']:.4f})   {e['pulses']:.1f}")
    for mode, updates in sorted({(r["mode"], r["updates"]) for r in runs}):
        group = [r for r in runs if (r["mode"], r["updates"]) == (mode, updates)]
        f = np.array([r["fidelity"] for r in group])
        print(f"  PPO, {mode:8s} {updates:4d} batches  {f.mean():.4f}  ("
              + ", ".join(f"{x:.4f}" for x in f) + f")   {np.mean([r['pulses'] for r in group]):.1f}"
              f"   target |1>: {np.mean([r['inversion'] for r in group]):.4f}")
    down = np.tile([0.0, 0.0, -1.0], (4096, 1))
    print(f"  one step ahead, target |1>: {evaluate_pulses(myopic_policy, targets=down)['fidelity']:.4f}")
