"""Chapter 22: every number quoted in the chapter.

Run:  python run_chapter22.py > chapter22.txt      (about 20 minutes)

Blocks 1 to 11 are the reports which the modules of this directory print
when they are run on their own.  Blocks 12 to 18 are short tables which
the chapter quotes.  The results behind the figures are written to
chapter22_results.pkl, which BookFigures/ch22_figures.py plots; results
which are large and quick to compute are left out of the file and are
recomputed by the figure script with the same seeds.  Only the ensemble of
Q-networks (block 16) needs PyTorch, and its numbers depend on the version;
those quoted in the chapter are for version 2.15.
"""
import pickle
import runpy

import numpy as np

from bandits import PROBS, lai_robbins
from frozenlake import backward_recursion
from pulses import infidelity
from psrl import HORIZON, P_TRUE, R_TRUE
import exp_applications as applications
import exp_bandits as bandit_experiments
import exp_beliefs as beliefs
import exp_quantum as quantum

REPORTS = (("bandits", "Beliefs and bandits"),
           ("calibration", "Calibrating a pulse"),
           ("psrl", "Posterior sampling on the frozen lake"),
           ("belief", "Beliefs as states"),
           ("corridor", "A corridor with an uncertain jump"),
           ("circuits", "Circuits for three qubits"),
           ("pulses", "A robust pulse"),
           ("qec", "Decoding a repetition code"),
           ("rod", "A heated rod"),
           ("sampling", "Sampling a free-energy landscape"),
           ("offline", "Learning from records"))
LIMIT = 2_000_000                 # bytes of one result in the file


def header(number, title):
    print(f"=== {number}. {title}", flush=True)


def keep(out, name, result):
    """Store a result unless it is large (the figure script recomputes it)."""
    out[name] = result if len(pickle.dumps(result)) < LIMIT else None


if __name__ == "__main__":
    out = {}
    for number, (module, title) in enumerate(REPORTS, start=1):
        header(number, title)
        runpy.run_module(module, run_name="__main__")

    header(12, "Five arms: regret after 5000 rounds")
    bandit = bandit_experiments.experiment_bandit()
    keep(out, "bandit", bandit)
    print("  rule         mean regret   largest   on the best arm")
    for method, (regret, counts, _) in bandit.items():
        print(f"  {method:11s} {regret[:, -1].mean():11.1f} "
              f"{regret[:, -1].max():9.1f} "
              f"{100 * counts[:, -1].mean() / regret.shape[1]:11.1f}%")
    print(f"  Lai-Robbins constant {lai_robbins():.2f},"
          f" c ln T = {lai_robbins() * np.log(5000):.1f}")

    header(13, "Calibration: regret after 1000 shots")
    calibration = bandit_experiments.experiment_calibration()
    keep(out, "calibration", calibration)
    for name, (regret, spread) in calibration.items():
        extra = f"   std of Omega {spread[-1]:.3f}" if spread.any() else ""
        print(f"  {name:28s} {regret[:, -1].mean():6.1f}{extra}")

    header(14, "Frozen lake with unknown transitions")
    lake = bandit_experiments.experiment_lake()
    keep(out, "lake", lake)
    best = backward_recursion(P_TRUE, R_TRUE, HORIZON)[0][0, 0]
    print(f"  best probability of success {best:.3f}")
    print("  method               success, 301-1000   regret")
    for name, success in lake.items():
        regret = (best - success).sum(axis=1)
        print(f"  {name:19s} {success[:, 300:].mean():18.3f} {regret.mean():8.1f}")

    header(15, "Decoders: failures in percent after 30 rounds")
    qec = quantum.experiment_qec()
    keep(out, "qec", qec)
    rounds, by_noise, by_rounds = qec
    print("  syndrome error" + "".join(f"{q:>7}" for q in quantum.NOISE_LEVELS))
    for decoder, row in by_noise.items():
        print(f"  {decoder:14s}" + "".join(f"{f:7.1f}" for f in row))

    header(16, "An ensemble of Q-networks")
    ensemble = beliefs.experiment_ensemble()
    keep(out, "ensemble", ensemble)
    beliefs.print_ensemble(ensemble)

    header(17, "Circuits, pulses, the rod, the records")
    table, lengths = quantum.experiment_circuits()
    keep(out, "circuits", (table, lengths))
    quantum.print_circuits(lengths)
    pulses, curves = quantum.experiment_pulses()
    keep(out, "pulses", (pulses, curves))
    final = np.array([infidelity(p) for p in pulses])
    print("  pulses from 12 random starts, infidelity: "
          + " ".join(f"{x:.4f}" for x in np.sort(final)))
    surrogate, runs = applications.experiment_rod()
    print("  the rod: cost, highest temperature, largest power")
    for name, r in runs.items():
        print(f"    {name:20s} {r['cost']:.4f}  {r['peak']:.3f}"
              f"  {r['power'].max():.2f}")
    search = applications.experiment_search(surrogate)
    keep(out, "rod", (runs, search))
    for name, (curve, unsafe) in search.items():
        print(f"    search, {name:14s}: cost after 80, 160, 640 episodes "
              + " ".join(f"{curve[:, i, 0].mean():.4f}" for i in (4, 9, 39))
              + f"; peak {curve[:, -1, 1].mean():.3f};"
              f" unsafe episodes {unsafe.mean():.0f}")
    evaluation = applications.experiment_evaluation()
    offline = applications.experiment_offline()
    keep(out, "offline", (evaluation, offline))
    outside = np.mean((evaluation[:, 0] > 1) | (evaluation[:, 0] < 0))
    print(f"  importance sampling: {100 * outside:.0f}% of 200 estimates"
          f" outside [0, 1], median {np.median(evaluation[:, 0]):.3f}")

    header(18, "The Bayes-adaptive bandit: Bayesian regret")
    horizons, regret = beliefs.experiment_bayes()
    keep(out, "bayes", (horizons, regret))
    print("  rounds T  " + "".join(f"{T:7d}" for T in horizons))
    for name, row in regret.items():
        print(f"  {name:10s}" + "".join(f"{x:7.3f}" for x in row))

    with open("chapter22_results.pkl", "wb") as handle:
        pickle.dump(out, handle)
