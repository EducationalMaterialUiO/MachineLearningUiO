"""Learning from logged data: off-policy evaluation and offline RL (week 10).

A small model of a treatment problem.  A patient is in one of five states,

    0 recovered (final)   1 mild   2 moderate   3 severe   4 dead (final),

and in each of 8 steps receives no treatment, a low dose or a high dose.
The return is 1 if the patient has recovered at the end.  These are synthetic transition probabilities
for a lesson about confounding, with no clinical interpretation.

There is no simulator to explore.  There are records of patients treated by
clinicians (the behavior policy).  Three questions:

  1. What would a different policy have achieved?  Importance sampling and
     a fitted model, against the exact answer.
  2. Which policy should replace the clinicians'?  Greedy with respect to
     the fitted model, and a pessimistic variant which distrusts
     state-action pairs with little data.
  3. What if the clinicians saw something which is not in the records?
     Some patients are frail; frail patients do worse and are given higher
     doses.  No amount of data repairs this.

Run:  python offline.py     (prints the numbers quoted on the slides)
"""
import numpy as np

HORIZON = 8
START_STATE = np.array([0.0, 0.3, 0.4, 0.3, 0.0])              # distribution of the first state
#                 no    low   high        (probability to improve by one state)
IMPROVE = np.array([[0.30, 0.40, 0.30],    # mild
                    [0.10, 0.25, 0.35],    # moderate
                    [0.05, 0.15, 0.35]])   # severe
WORSEN = np.array([[0.05, 0.06, 0.25],
                   [0.15, 0.12, 0.15],
                   [0.30, 0.22, 0.15]])
CLINICIAN = np.array([[0.55, 0.42, 0.03],  # P(action | state), states 1, 2, 3
                      [0.30, 0.50, 0.20],
                      [0.05, 0.45, 0.50]])
CLINICIAN_FRAIL = np.array([[0.30, 0.50, 0.20],
                            [0.05, 0.25, 0.70],
                            [0.02, 0.08, 0.90]])
FRAIL_SHARE = 0.3


def dynamics(frail=False):
    """P[s, a, s'] for the five states and three actions."""
    improve, worsen = (0.5 * IMPROVE, WORSEN + 0.15) if frail else (IMPROVE, WORSEN)
    P = np.zeros((5, 3, 5))
    P[0, :, 0] = P[4, :, 4] = 1.0
    for s in (1, 2, 3):
        P[s, :, s - 1], P[s, :, s + 1] = improve[s - 1], worsen[s - 1]
        P[s, :, s] = 1 - improve[s - 1] - worsen[s - 1]
    return P


def as_table(policy):
    """Stationary [3, 3] probabilities, [H, 5] actions or [H, 5, 3] probabilities.
    The two terminal states always use the dummy action 0.
    """
    policy = np.asarray(policy)
    if policy.shape == (3, 3):
        full = np.zeros((HORIZON, 5, 3))
        full[:, 1:4] = policy
    elif policy.shape == (HORIZON, 5):
        if not np.issubdtype(policy.dtype, np.integer) or np.any((policy < 0) | (policy > 2)):
            raise ValueError("deterministic action indices must be 0, 1 or 2")
        full = np.eye(3)[policy]
    elif policy.shape == (HORIZON, 5, 3):
        full = policy.astype(float, copy=True)
    else:
        raise ValueError("invalid policy shape")
    full[:, [0, 4], :] = (1.0, 0.0, 0.0)
    if np.any(full < 0) or not np.allclose(full.sum(axis=2), 1.0, rtol=0, atol=1e-12):
        raise ValueError("each policy row must be a probability distribution")
    return full


def policy_value(P, policy):
    """The exact probability of recovery under the model P."""
    pi, v = as_table(policy), np.array([1.0, 0, 0, 0, 0])
    for t in reversed(range(HORIZON)):
        v = np.einsum("sa,sap,p->s", pi[t], P, v)
    return float(START_STATE @ v)


def plan(P, bonus=None):
    """Backward recursion: the best action for every (t, s) under P.  A
    `bonus` [s, a] is added to the action values (negative: pessimism).
    Returns the actions [t, s] and the value the model predicts."""
    v, actions = np.array([1.0, 0, 0, 0, 0]), np.zeros((HORIZON, 5), int)
    for t in reversed(range(HORIZON)):
        q = P @ v + (0.0 if bonus is None else bonus)
        actions[t] = q.argmax(axis=1)
        v = np.clip(q.max(axis=1), 0.0, 1.0)
        v[0], v[4] = 1.0, 0.0
    return actions, float(START_STATE @ v)


def true_value(policy, frail_share=0.0):
    """Exact value when a share of the patients is frail."""
    return (1 - frail_share) * policy_value(dynamics(), policy) + frail_share * policy_value(dynamics(True), policy)


def collect(n, rng, frail_share=0.0, behavior=None):
    """Synthetic states [n, H+1] and actions [n, H]. Frailty is hidden
    and constant within each trajectory. An explicit behavior policy
    overrides both default rules at every step."""
    frail = rng.random(n) < frail_share
    P = np.stack([dynamics(), dynamics(True)])
    rules = np.stack([as_table(CLINICIAN if behavior is None else behavior),
                      as_table(CLINICIAN_FRAIL if behavior is None else behavior)])
    states = np.zeros((n, HORIZON + 1), int)
    actions = np.zeros((n, HORIZON), int)
    states[:, 0] = rng.choice(5, n, p=START_STATE)
    for t in range(HORIZON):
        p_action = rules[frail.astype(int), t, states[:, t]]
        actions[:, t] = (rng.random(n)[:, None] >= p_action.cumsum(axis=1)[:, :-1]).sum(axis=1)
        p_next = P[frail.astype(int), states[:, t], actions[:, t]]
        states[:, t + 1] = (rng.random(n)[:, None] >= p_next.cumsum(axis=1)[:, :-1]).sum(axis=1)
    return states, actions


def fit(states, actions, prior=0.0):
    """Transition counts [s, a, s'] and the model fitted to them.  Pairs
    without data are given a uniform guess over the possible next states."""
    counts = np.zeros((5, 3, 5))
    alive = (states[:, :-1] > 0) & (states[:, :-1] < 4)
    np.add.at(counts, (states[:, :-1][alive], actions[alive], states[:, 1:][alive]), 1.0)
    P = np.zeros_like(counts)
    P[0, :, 0] = P[4, :, 4] = 1.0
    for s in (1, 2, 3):
        for a in range(3):
            c = counts[s, a, s - 1:s + 2] + prior
            P[s, a, s - 1:s + 2] = c / c.sum() if c.sum() > 0 else 1 / 3
    return counts, P


def behavior_estimate(states, actions):
    """The clinicians' rule as it appears in the records: P(a | s)."""
    counts = np.zeros((5, 3))
    np.add.at(counts, (states[:, :-1], actions), 1.0)
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)


def importance_sampling(states, actions, policy, behavior=None):
    """Estimate the value of a fixed policy and report the fraction of
    nonzero weights. Default behavior probabilities are fitted to the
    same records. Pass the generating policy to use known probabilities.
    The self-normalized estimate is undefined if all weights vanish.
    """
    pi = as_table(policy)
    if behavior is None:
        mu = np.broadcast_to(behavior_estimate(states, actions), pi.shape)
    else:
        mu = as_table(behavior)
        if np.any((pi[:, 1:4] > 0) & (mu[:, 1:4] == 0)):
            raise ValueError("target actions lack support under the behavior policy")
    weight = np.ones(len(states))
    for t in range(HORIZON):
        s, a = states[:, t], actions[:, t]
        alive = (s > 0) & (s < 4)
        logging = mu[t, s[alive], a[alive]]
        if np.any(logging <= 0):
            raise ValueError("logged action has zero probability under behavior")
        weight[alive] *= pi[t, s[alive], a[alive]] / logging
    outcome = states[:, -1] == 0
    weighted_sum = np.sum(weight * outcome)
    normalized = weighted_sum / weight.sum() if weight.sum() else np.nan
    return float(weighted_sum / len(states)), float(normalized), float(np.mean(weight > 0))


def experiment_evaluation(n=1000, repeats=200, seed=0, behavior=None):
    """Evaluate the optimal policy using either fitted or known logging
    probabilities. With an explicit behavior use it for sampling and weighting.
    """
    rng = np.random.default_rng(seed)
    target = plan(dynamics())[0]
    rows = []
    for _ in range(repeats):
        states, actions = collect(n, rng, behavior=behavior)
        ordinary, weighted, share = importance_sampling(states, actions, target, behavior)
        rows.append((ordinary, weighted, policy_value(fit(states, actions)[1], target), share))
    return np.array(rows)


def experiment_offline(sizes=(30, 100, 300, 1000, 3000), repeats=200, c=0.5, seed=0):
    """True value (and the value the model promised) of the greedy and of
    the pessimistic policy, for data sets of different size."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in sizes:
        rows = []
        for _ in range(repeats):
            states, actions = collect(n, rng)
            counts, P = fit(states, actions)
            greedy, promised = plan(P)
            careful, _ = plan(P, bonus=-c / np.sqrt(counts.sum(axis=2) + 1.0))
            rows.append((true_value(greedy), promised, true_value(careful),
                         np.mean(counts.sum(axis=2)[1:4] == 0)))
        out[n] = np.mean(rows, axis=0)
    return out


def experiment_confounding(n=200_000, seed=0):
    """With hidden frailty: what the records say about some policies, and
    what is true.  Also the policy learned from the records, and from a
    randomized trial of the same size."""
    rng = np.random.default_rng(seed)
    states, actions = collect(n, rng, FRAIL_SHARE)
    P = fit(states, actions)[1]
    learned = plan(P)[0]
    trial = collect(n, rng, FRAIL_SHARE, behavior=np.full((3, 3), 1 / 3))
    P_trial = fit(*trial)[1]
    from_trial = plan(P_trial)[0]
    rows = {}
    for name, policy in (("always no treatment", np.zeros((HORIZON, 5), int)),
                         ("always low dose", np.ones((HORIZON, 5), int)),
                         ("always high dose", np.full((HORIZON, 5), 2)),
                         ("learned from the records", learned),
                         ("learned from a trial", from_trial)):
        rows[name] = (policy_value(P, policy), policy_value(P_trial, policy), true_value(policy, FRAIL_SHARE))
    clinicians = float(np.mean(states[:, -1] == 0))
    return rows, clinicians, learned, from_trial


if __name__ == "__main__":
    best, value = plan(dynamics())
    print(f"Probability of recovery: clinicians {policy_value(dynamics(), CLINICIAN):.3f}, optimal {value:.3f},"
          f" never treat {policy_value(dynamics(), np.zeros((HORIZON, 5), int)):.3f},"
          f" always high dose {policy_value(dynamics(), np.full((HORIZON, 5), 2)):.3f}")
    print("  the optimal action for mild, moderate, severe at t = 0:", best[0, 1:4].tolist(),
          " at the last step:", best[-1, 1:4].tolist())
    rows = experiment_evaluation()
    print("1. Value of the optimal policy from 1000 records (200 data sets): mean and standard deviation")
    for name, column in (("importance sampling", 0), ("weighted importance sampling", 1), ("fitted model", 2)):
        print(f"   {name:30s} {rows[:, column].mean():.3f} +- {rows[:, column].std():.3f}")
    print(f"   patients whose record agrees with the policy in every step: {100 * rows[:, 3].mean():.1f}%")
    known = experiment_evaluation(behavior=CLINICIAN)
    print(f"   known behavior probabilities, ordinary IS {known[:, 0].mean():.3f} +- {known[:, 0].std():.3f}")
    print("2. Offline learning (200 data sets each): true value of the greedy policy, the value")
    print("   its model promised, true value of the pessimistic policy, pairs (s, a) without data")
    for n, r in experiment_offline().items():
        print(f"   n = {n:4d}: greedy {r[0]:.3f} (promised {r[1]:.3f})   pessimistic {r[2]:.3f}   "
              f"no data {100 * r[3]:2.0f}%")
    rows, clinicians, learned, from_trial = experiment_confounding()
    print(f"3. Hidden frailty ({100 * FRAIL_SHARE:.0f}% of the patients), 200 000 records. The clinicians achieve "
          f"{clinicians:.3f}.")
    print("   Value of a policy according to the records, fitted to randomized actions, and true:")
    for name, (records, trial, true) in rows.items():
        print(f"   {name:26s} {records:.3f}  {trial:.3f}  {true:.3f}")
    print("   learned from the records, t = 0:", learned[0, 1:4].tolist(), "  from the trial:", from_trial[0, 1:4].tolist())
