"""One call, a workflow or an agent?  The same task in three designs (week 14).

The task and the bench are those of harness.py: bring the concentration in
a vial to the target, within 2%.  Three designs:

    one call    the model computes the dose from the label of the stock;
                code checks the number and delivers it.  No reading.
    workflow    the path is written in code: check the sensor, then at most
                four rounds of "read, add most of what is missing", and a
                gate at the end which passes the sample or hands it to a
                person.  No decision is left to the model.
    agent       the loop of harness.py: the policy decides every step, and
                the harness validates, retries, and stops it.

The designs are run on benches where each of the four surprises (stock off
its label, blocked line, sensor offset, flaky link) occurs with the same
probability, from 0 (the anticipated path) to 0.5.  The slip probability is 5% per eligible decision. The one-call design
allows one retry for invalid proposals. The workflow makes no model
decisions. The agent makes about ten decisions per sample.

What is counted: samples which are right and reported as right; false
completions (reported as right, and wrong); samples handed to a person;
tool calls and model decisions.  The cost of a design is

    tool calls + 0.5 x decisions + 50 x (samples handed to a person),

with weights which belong to the application, not to the method.

Run:  python architectures.py     (prints the numbers quoted on the slides)
"""
from dataclasses import dataclass

import numpy as np

from harness import (GAIN, MAX_VOLUME, NOISE, TOLERANCE, Agent, Harness, VARIANTS, fallible, grade,
                     make_lab, operator)

DECISION_COST, PERSON_COST = 0.5, 50.0


@dataclass
class Run:
    """What a design leaves behind: the bench, why it stopped, and what it used."""
    lab: object
    status: str
    calls: int
    decisions: int


def one_call(lab, rng, slips=0.05):
    """The model turns the request into a dose; code delivers it."""
    decisions = 0
    for _ in range(2):                                   # the gate may ask once more
        decisions += 1
        dose = lab.target / GAIN
        if rng.random() < slips:
            dose = (1000 * dose, None, 1.6 * dose)[rng.integers(3)]     # unit, no number, arithmetic
        if dose is not None and 0 < dose <= 300:         # the gate: a number, and a possible one
            break
    else:
        return Run(lab, "escalated", lab.calls, decisions)
    k = 0
    while dose > 0.25:
        volume = min(dose, MAX_VOLUME)
        if lab.add(volume, key=f"part {k}")["status"] != "ok":
            return Run(lab, "escalated", lab.calls, decisions)          # unknown outcome, and no way to look
        dose, k = dose - volume, k + 1
    return Run(lab, "success", lab.calls, decisions)


def workflow(lab, rounds=4):
    """The path is in the code: calibrate, read, at most `rounds` additions
    with a reading after each, and a gate."""
    error = lab.reference()["value"] - 1.0
    correction = error if abs(error) > 4 * NOISE else 0.0
    level = lab.read()["value"] - correction
    gain, measured = GAIN, False
    for k in range(rounds):
        gap = lab.target - level
        if gap <= 0.5 * TOLERANCE * lab.target:
            break
        volume = float(np.clip((0.95 if measured else 0.75) * gap / gain, 0.5, MAX_VOLUME))
        answer = lab.add(volume, key=f"round {k}")
        reading = lab.read()["value"] - correction
        if answer["status"] == "ok" and volume >= 10 and reading - level > 0.25 * gain * volume:
            gain, measured = (reading - level) / volume, True
        level = reading
    passed = abs(level - lab.target) <= TOLERANCE * lab.target          # the gate
    return Run(lab, "success" if passed else "escalated", lab.calls, 0)


def agent(lab, rng, slips=0.05, harness=None):
    """The bounded agent of harness.py."""
    return Agent(lab, fallible(operator, slips, rng), harness).run()


def bare_agent(lab, rng, slips=0.05):
    options = {k: v for k, v in VARIANTS["bare loop"].items() if k != "idempotent"}
    return agent(lab, rng, slips, Harness(**options))


DESIGNS = {"one call": one_call, "workflow": lambda lab, rng: workflow(lab), "agent": agent,
           "agent, bare loop": bare_agent}


def evaluate(design, surprise, episodes=3000, seed=0, person=PERSON_COST):
    """[success, false completion, handed to a person, tool calls,
    decisions, cost] of a design at one rate of surprises."""
    if episodes <= 0:
        raise ValueError("need at least one episode")
    rng = np.random.default_rng(seed)
    total = np.zeros(5)
    for episode in range(episodes):
        run = DESIGNS[design](make_lab(episode, surprise, idempotent=design != "agent, bare loop"), rng)
        g = grade(run)
        total += [g[0], g[1], g[2] + g[3], run.calls, run.decisions]
    mean = total / episodes
    return np.append(mean, mean[3] + DECISION_COST * mean[4] + person * mean[2])


def sweep(rates=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5), episodes=3000):
    """All designs at all rates of surprises: {design: array [rate, 6]}."""
    return {design: np.array([evaluate(design, rate, episodes) for rate in rates]) for design in DESIGNS}


def standard_error(p, n):
    """Of a success rate p measured on n tasks."""
    if n <= 0 or not 0 <= p <= 1:
        raise ValueError("need a probability and a positive task count")
    return np.sqrt(p * (1 - p) / n)


if __name__ == "__main__":
    rates = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
    table = sweep(rates)
    for k, rate in enumerate(rates):
        print(f"Each surprise with probability {rate}: success, false completion, to a person, tool calls, "
              f"decisions, cost")
        for design, rows in table.items():
            r = rows[k]
            print(f"  {design:17s} {100 * r[0]:5.1f}%  {100 * r[1]:5.1f}%  {100 * r[2]:5.1f}%  {r[3]:5.1f}  "
                  f"{r[4]:5.1f}  {r[5]:5.1f}")
    for person in (20.0, 50.0, 200.0):
        cost = {d: table[d][:, 3] + DECISION_COST * table[d][:, 4] + person * table[d][:, 2]
                for d in ("workflow", "agent")}
        cheaper = [rate for k, rate in enumerate(rates) if cost["agent"][k] < cost["workflow"][k]]
        print(f"A person costs {person:.0f} tool calls: the agent is cheaper than the workflow from a rate of "
              f"surprises of {cheaper[0] if cheaper else 'more than 0.5'}")
    print("Standard error of a success rate of 90% measured on 50, 200, 1000 tasks: "
          + ", ".join(f"{100 * standard_error(0.9, n):.1f}%" for n in (50, 200, 1000)))
