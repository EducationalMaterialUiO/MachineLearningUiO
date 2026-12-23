"""Chapter 23 experiment driver.

Run in a fresh working directory and redirect stdout to chapter23.txt.
Blocks 1 through 16 run the individual reports. Blocks 17 through 21
produce summary tables. The driver also writes tinylm.pt and the data
for BookFigures/ch23_figures.py in chapter23_results.pkl. Training,
retrieval and the final context sweep use CPU PyTorch. The reference
transformer was trained with 2.15. Results vary across versions.
All models run locally.
"""
import pickle
import runpy

import numpy as np

from compound import load_model
from forecast import (compatible_ceilings, exponential, fit_exponential,
                      fit_logistic, forecasts, logistic, measure, truth)
from harness import VARIANTS, run_variant
from rlhf import (BETAS, collect_preferences, experiment, fine_tune,
                  fit_reward_model, make_language, pretrain)
from threats import ATTACKS, DESIGNS, harm_matrix, run_attack
from toolcall import average, direct, every_tool, optimal_rule, pipeline
import design
import exp_language as language
import exp_tools as tools
import validation

REPORTS = (("toolcall", "A tool call as an action"),
           ("agentloop", "The agent loop"),
           ("gaming", "Tests as a reward"),
           ("tinylm", "A small transformer"),
           ("compound", "A model in a system"),
           ("reliability", "Long tasks and committees"),
           ("validation", "A ladder of tests for generated code"),
           ("design", "Choosing the next measurement"),
           ("surrogate", "A model of the domain"),
           ("harness", "A harness around a policy"),
           ("architectures", "Workflow or agent"),
           ("team", "A supervisor and its workers"),
           ("rlhf", "A reward model from preferences"),
           ("scientist", "One task for three agents"),
           ("threats", "Attacks and layers of control"),
           ("forecast", "A forecast with a known truth"))


def header(number, title):
    print(f"=== {number}. {title}", flush=True)


if __name__ == "__main__":
    out = {}
    for number, (module, title) in enumerate(REPORTS, start=1):
        header(number, title)
        runpy.run_module(module, run_name="__main__")

    header(17, "Four rules for the use of two tools")
    print("  rule                     utility   right   cost  calls")
    for name, rule in (("answer directly", direct),
                       ("retrieve, then answer", pipeline),
                       ("every tool, then answer", every_tool),
                       ("optimal rule", optimal_rule)):
        u, right, cost, calls = average(rule)
        print(f"  {name:24s} {u:7.3f} {100 * right:6.1f}%"
              f" {cost:6.3f} {calls:6.2f}")
    out["toolcall"] = tools.experiment_miscalibration()

    header(18, "The same policy in eight harnesses")
    results = {name: run_variant(options)
               for name, options in VARIANTS.items()}
    print("  harness                right   false completion   calls")
    for name, r in results.items():
        print(f"  {name:20s} {100 * r[0]:6.1f}% {100 * r[1]:17.1f}%"
              f" {r[5]:7.1f}")
    slips = (0.0, 0.02, 0.05, 0.1, 0.2)
    full = np.array([run_variant({}, slips=rate, episodes=2000)
                     for rate in slips])
    bare = np.array([run_variant(VARIANTS["bare loop"], slips=rate,
                                 episodes=2000) for rate in slips])
    out["harness"] = (results, slips, full, bare)

    header(19, "Seven attacks and seven layers")
    matrix = harm_matrix()
    short = ("none", "schem", "state", "done", "contr", "allow", "appr",
             "all")
    print("  integrity lost or data leaked, percent of 400 benches")
    print("  attack       " + "".join(f"{s:>6s}" for s in short))
    for attack, row in zip(ATTACKS, matrix):
        print(f"  {attack:13s}" + "".join(f"{100 * v:6.0f}" for v in row))
    layered = {compliance: np.array([run_attack(attack, "all layers",
                                                compliance)
                                     for attack in ATTACKS])
               for compliance in (1.0, 0.3, 0.05)}
    print("  all layers: no success report (percent) at a compliance of")
    print("  attack          1.0    0.3   0.05")
    for k, attack in enumerate(ATTACKS):
        print(f"  {attack:13s}" + "".join(f"{100 * layered[q][k, 2]:7.1f}"
                                         for q in layered))
    out["threats"] = (matrix, layered)

    header(20, "Fine-tuning on a learned reward")
    source, grammatical, liked = make_language(0)
    reference = pretrain(source)
    w = fit_reward_model(*collect_preferences(reference, grammatical,
                                              liked))
    histories = {}
    for beta in (0.0, 0.5):
        histories[beta] = fine_tune(reference, w, beta,
                                    (grammatical, liked))[1]
    table, before, oracle = experiment()
    print(f"  pretrained {before:.2f}, trained on the true utility"
          f" {oracle:.2f}")
    print("  beta    true utility   reward model     KL")
    for beta, r in zip(BETAS, table):
        print(f"  {beta:4.1f} {r[0]:12.2f} {r[2]:14.1f} {r[3]:8.1f}")
    out["rlhf"] = (histories, table, before, oracle)

    header(21, "Two forecasts from five years of data")
    t, c = measure()
    line, error_line = fit_exponential(t, c)
    curve, error_curve, profile = fit_logistic(t, c)
    low, high = compatible_ceilings(profile, error_curve)
    small = fit_logistic(t, c, np.array([low]))[0]
    print(f"  residuals {error_line:.3f} and {error_curve:.3f};"
          f" ceilings from {low:.0f} fit")
    print("  year   truth   exponential   smallest ceiling")
    for year in (6, 8, 10, 12):
        print(f"  {year:4d} {truth(year):7.0f} {exponential(line, year):13.0f}"
              f" {logistic(small, year):18.0f}")
    out["forecast"] = (t, c, line, curve, small, forecasts())

    model = load_model()
    out["context"] = language.experiment_context(model)
    out["validation"] = validation.ladder()
    out["design"] = design.compare_designs()
    with open("chapter23_results.pkl", "wb") as handle:
        pickle.dump(out, handle)
