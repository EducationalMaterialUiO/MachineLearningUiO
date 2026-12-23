"""Experiments of Chapter 22 (quantum): the functions which
run_chapter22.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch22_figures.py.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from circuits import breadth_first, q_learning, key
from pulses import (PLAIN, CORPSE, DELTA_MAX, gate_fidelity, infidelity, train_pulse, random_start,
                    direct_optimum, describe)
from qec import NOISE_LEVELS, run_decoder, train_decoder, table_row
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"


def run_many(function, jobs, workers):
    """function(job) for all jobs, in `workers` processes (1: in this one)."""
    if workers == 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, jobs))


def circuit_job(job):
    """Q-learning for one target state: (distance, length of the greedy circuit)."""
    target, distance, episodes, seed = job
    return distance, int(q_learning(target, episodes=episodes, seed=seed)[1][-1])


def experiment_circuits(per_distance=8, episodes=4000, workers=2, seed=0):
    """Q-learning for random targets at every distance from |000>.  Returns
    the breadth-first table and, per distance, the greedy circuit lengths."""
    table, states = breadth_first()
    rng = np.random.default_rng(seed)
    jobs = []
    for distance in range(1, 11):
        keys = [k for k in table if table[k][0] == distance]
        for i in rng.choice(len(keys), min(per_distance, len(keys)), replace=False):
            jobs.append((states[keys[i]], distance, episodes, len(jobs)))
    lengths = {d: [] for d in range(1, 11)}
    for distance, length in run_many(circuit_job, jobs, workers):
        lengths[distance].append(length)
    return table, lengths


def print_circuits(lengths):
    print("Q-learning by distance of the target: targets, optimal circuit found, a longer")
    print("circuit found, target not reached by the greedy policy")
    for d, found in lengths.items():
        found = np.array(found)
        print(f"  distance {d:2d}: {len(found):2d} {np.sum(found == d):2d} "
              f"{np.sum(found > d):2d} {np.sum(found == 0):2d}")


def experiment_pulses(starts=12, updates=600):
    """Policy gradient with randomized detuning from random starting pulses.
    Returns the final pulses and the infidelity of mu during training."""
    pulses, curves = [], []
    for s in range(starts):
        mu, history = train_pulse("randomized", updates, start=random_start(s), seed=s)
        pulses.append(mu)
        curves.append([infidelity(random_start(s))] +
                      [infidelity(m) for m in history[9::10]])
    return np.array(pulses), np.array(curves)


def experiment_gap(learned, eps=0.05, updates=100, seeds=range(5), shots=10):
    """Fine-tuning on a device whose pulses are too strong by eps.  Returns
    the shots spent and the infidelity on the device, per seed, for a start
    from the simulator's pulse and for a start from the plain pulse."""
    out = {}
    for name, start, sigma in (("fine-tuned", learned, (0.05, 0.01)), ("from the plain pulse", PLAIN, (0.3, 0.03))):
        curves = []
        for s in seeds:
            history = train_pulse("device", updates, shots=shots, eps=eps, start=start, sigma=sigma, seed=s)[1]
            curves.append([infidelity(start, eps)] + [infidelity(m, eps) for m in history[4::5]])
        out[name] = np.array(curves)
    spent = np.r_[0, np.arange(5, updates + 1, 5)] * 16 * 6 * shots
    return spent, out


def experiment_qec(rounds=(5, 10, 20, 30, 50, 80), q=0.05, runs=100_000):
    """Failure rates (percent) against the syndrome error and against the
    number of rounds, for the five decoders."""
    decoders = ("none", "lookup", "repeat", "filter", "learned")
    by_noise = {d: table_row(d, runs=runs) for d in decoders}
    table = train_decoder(2, q=q)
    by_rounds = {d: [100 * run_decoder(d, q=q, rounds=r, runs=runs, table=table)[0] for r in rounds]
                 for d in decoders}
    return rounds, by_noise, by_rounds
