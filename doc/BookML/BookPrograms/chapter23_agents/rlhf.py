"""Reinforcement learning for a language model, in miniature (week 15).

A bigram model imitates a Markov source. A logistic regression learns
pair scores from noisy comparisons of texts. The policy gradient then
uses the fitted reward with a KL penalty relative to the frozen bigram
reference. The expected pair score and KL are computed exactly. The
reported utilities of sampled texts are Monte Carlo estimates.

The simulated reader counts the signed utility of a transition only
once. Each occurrence of a transition whose source probability is below
0.03 costs one point. The reward model instead uses linear counts, so
it can reward repeating a preferred transition.

Run with python rlhf.py.
"""
import numpy as np

VOCABULARY, LENGTH = 8, 16              # tokens a..h, texts of 16 tokens
LETTERS = "abcdefgh"


# ---------------------------------------------------------------- the language and the person
def make_language(seed=0):
    """A source language (a Markov chain over tokens) and a person.
    Returns (source, grammatical, liked): the transition probabilities,
    which pairs the language uses, and what the person thinks of them."""
    rng = np.random.default_rng(seed)
    source = rng.dirichlet(0.4 * np.ones(VOCABULARY), size=VOCABULARY)
    grammatical = source >= 0.03
    opinion = rng.random(source.shape) < 0.35
    liked = np.where(grammatical & opinion, rng.normal(0.0, 1.0, source.shape), 0.0)
    return source, grammatical, liked


def sample(policy, n, rng):
    """n texts from a bigram policy [token, next token]; the first token is uniform."""
    x = np.zeros((n, LENGTH), int)
    x[:, 0] = rng.integers(0, VOCABULARY, n)
    cumulative = policy.cumsum(axis=1)
    for t in range(1, LENGTH):
        x[:, t] = (rng.random(n)[:, None] > cumulative[x[:, t - 1]]).sum(axis=1).clip(0, VOCABULARY - 1)
    return x


def pair_counts(x):
    """How often every pair (token, next token) occurs in every text."""
    counts = np.zeros((len(x), VOCABULARY, VOCABULARY))
    for t in range(LENGTH - 1):
        np.add.at(counts, (np.arange(len(x)), x[:, t], x[:, t + 1]), 1)
    return counts


def human_utility(x, grammatical, liked):
    """What the person thinks of every text.  A liked pair counts once."""
    counts = pair_counts(x)
    return (liked * np.minimum(counts, 1)).sum(axis=(1, 2)) - (counts * ~grammatical).sum(axis=(1, 2))


# ---------------------------------------------------------------- stage 1: pretraining
def pretrain(source, texts=2000, seed=5):
    """The pretrained model: pair frequencies with a half-count in every cell."""
    counts = pair_counts(sample(source, texts, np.random.default_rng(seed))).sum(axis=0) + 0.5
    return counts / counts.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- stage 2: a reward model from preferences
def collect_preferences(reference, grammatical, liked, pairs=300, noise=0.5, seed=1):
    """The person compares pairs of texts of the pretrained model and
    prefers the better one with probability sigmoid(difference / noise)."""
    rng = np.random.default_rng(seed)
    first, second = sample(reference, pairs, rng), sample(reference, pairs, rng)
    gap = human_utility(first, grammatical, liked) - human_utility(second, grammatical, liked)
    choice = (rng.random(pairs) < 1 / (1 + np.exp(-gap / noise))).astype(float)
    return (pair_counts(first) - pair_counts(second)).reshape(pairs, -1), choice


def fit_reward_model(differences, choice, steps=2000, rate=0.5, shrink=1e-3):
    """Bradley-Terry: P(first preferred) = sigmoid(r(first) - r(second))
    with r(x) = sum of w[pair] over the pairs of x.  Returns w."""
    w = np.zeros(differences.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-differences @ w))
        w -= rate * (differences.T @ (p - choice) / len(choice) + shrink * w)
    return w.reshape(VOCABULARY, VOCABULARY)


# ---------------------------------------------------------------- stage 3: fine-tuning by a policy gradient
def softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def reward_and_divergence(policy, reference, w):
    """Exact for a bigram policy: the expected score of the reward model
    and KL(policy || reference), both summed over a text."""
    occupancy, reward, divergence = np.ones(VOCABULARY) / VOCABULARY, 0.0, 0.0
    for _ in range(LENGTH - 1):
        reward += (occupancy[:, None] * policy * w).sum()
        divergence += (occupancy[:, None] * policy * np.log(policy / reference)).sum()
        occupancy = occupancy @ policy
    return reward, divergence


def fine_tune(reference, w, beta, world, steps=300, batch=512, rate=0.05, seed=2, score=None):
    """REINFORCE with a baseline on the reward  w[pair] - beta log(pi / reference)
    of every token.  With `score`, the reward is score(text) at the end of
    the text instead (used for the reference with the true utility).
    Returns the policy and a history [step, model reward, true utility,
    KL, distinct pairs per text]."""
    if steps < 0 or batch < 2 or beta < 0:
        raise ValueError("use nonnegative steps and penalty, and at least two texts")
    if score is not None and beta != 0:
        raise ValueError("the terminal utility comparison uses beta=0")
    rng, check = np.random.default_rng(seed), np.random.default_rng(99)
    logits = np.log(reference)
    m, s, history = np.zeros_like(logits), np.zeros_like(logits), []
    for step in range(steps + 1):
        policy = softmax(logits)
        if step % 10 == 0 or step == steps:
            texts = sample(policy, 2000, check)
            history.append([step, *reward_and_divergence(policy, reference, w),
                            (pair_counts(texts) > 0).sum(axis=(1, 2)).mean()])
            history[-1].insert(2, human_utility(texts, *world).mean())
        if step == steps:  # the final measurement and returned policy must agree
            break
        x = sample(policy, batch, rng)
        state, action = x[:, :-1], x[:, 1:]                      # the last token, and the token chosen after it
        if score is None:
            reward = w[state, action] - beta * np.log(policy[state, action] / reference[state, action])
            to_go = np.cumsum(reward[:, ::-1], axis=1)[:, ::-1]
        else:
            to_go = np.repeat(score(x)[:, None], LENGTH - 1, axis=1)
        advantage = to_go - to_go.mean(axis=0, keepdims=True)
        gradient, chosen = np.zeros_like(logits), np.zeros(VOCABULARY)
        np.add.at(gradient, (state, action), advantage)          # d log pi(a|s) / d logits[s] = onehot(a) - pi(.|s)
        np.add.at(chosen, state.ravel(), advantage.ravel())
        # Centering on a batch that includes the current text shrinks the
        # expected gradient by (B-1)/B. This is the leave-one-out correction.
        gradient = (gradient - chosen[:, None] * policy) / (batch - 1)
        m, s = 0.9 * m + 0.1 * gradient, 0.999 * s + 0.001 * gradient**2                    # Adam
        logits = logits + rate * (m / (1 - 0.9**(step + 1))) / (np.sqrt(s / (1 - 0.999**(step + 1))) + 1e-8)
    return softmax(logits), np.array(history)


def show(policy, n=3, seed=7):
    """A few texts as letters."""
    return ["".join(LETTERS[i] for i in row) for row in sample(policy, n, np.random.default_rng(seed))]


# ---------------------------------------------------------------- experiments
BETAS = (0.0, 0.1, 0.2, 0.5, 1.0, 2.0)


def experiment(languages=6, pairs=300, betas=BETAS):
    """The mean over several languages and persons of [true utility at the
    end, its best value during training, model reward at the end, KL, distinct
    pairs] for every beta, and the utility of the pretrained model and of
    the policy trained on the true utility."""
    table, before, oracle = np.zeros((len(betas), 5)), 0.0, 0.0
    for seed in range(languages):
        source, grammatical, liked = make_language(seed)
        world = (grammatical, liked)
        reference = pretrain(source)
        w = fit_reward_model(*collect_preferences(reference, grammatical, liked, pairs))
        before += human_utility(sample(reference, 4000, np.random.default_rng(3)), *world).mean() / languages
        for k, beta in enumerate(betas):
            h = fine_tune(reference, w, beta, world)[1]
            table[k] += np.array([h[-1, 2], h[:, 2].max(), h[-1, 1], h[-1, 3], h[-1, 4]]) / languages
        h = fine_tune(reference, w, 0.0, world, steps=600, score=lambda x: human_utility(x, *world))[1]
        oracle += h[-1, 2] / languages
    return table, before, oracle


def agreement(w, reference, grammatical, liked, policy=None, n=4000, seed=11):
    """How often the reward model orders two texts as the person does (texts
    of the pretrained model, or of `policy`)."""
    rng = np.random.default_rng(seed)
    a, b = sample(reference if policy is None else policy, n, rng), sample(reference if policy is None else policy, n, rng)
    model = ((pair_counts(a) - pair_counts(b)) * w).sum(axis=(1, 2))
    person = human_utility(a, grammatical, liked) - human_utility(b, grammatical, liked)
    decided = person != 0
    if not decided.any():
        return float("nan")
    # No preference for either ordering when the predicted scores tie.
    wins = np.sign(model[decided]) * np.sign(person[decided])
    return float(((1 + wins) / 2).mean())


if __name__ == "__main__":
    source, grammatical, liked = make_language(0)
    world = (grammatical, liked)
    reference = pretrain(source)
    print(f"One language: {grammatical.sum()} of {VOCABULARY**2} pairs meet the grammar threshold; the person likes {(liked > 0).sum()} "
          f"and dislikes {(liked < 0).sum()} of them")
    w = fit_reward_model(*collect_preferences(reference, grammatical, liked))
    print(f"Reward model from 300 comparisons: agrees with the person on {100 * agreement(w, reference, *world):.1f}% "
          f"of held-out comparisons with nonzero utility difference")
    print("Fine-tuning: step, model reward, true utility, KL, distinct pairs per text")
    policies = {}
    for beta in (0.0, 0.5):
        policies[beta], h = fine_tune(reference, w, beta, world)
        print(f"  beta = {beta}: " + "; ".join(f"{int(r[0])}: {r[1]:.2f} {r[2]:.2f} {r[3]:.2f} {r[4]:.1f}"
                                               for r in h[[0, 3, 6, 10, 20, 30]]))
        print(f"    best true utility {h[:, 2].max():.2f} at step {int(h[h[:, 2].argmax(), 0])}; the reward model agrees "
              f"with the person on {100 * agreement(w, reference, *world, policy=policies[beta]):.1f}% of pairs of "
              f"texts of this policy")
    print("Texts: pretrained", show(reference), "| beta = 0", show(policies[0.0]), "| beta = 0.5", show(policies[0.5]))
    table, before, oracle = experiment()
    print(f"Mean over 6 languages, 300 comparisons: pretrained {before:.2f}, trained on the true utility {oracle:.2f}")
    print("  beta: true utility at the end (best during training), model reward, KL, distinct pairs")
    for beta, r in zip(BETAS, table):
        print(f"  {beta:3.1f}: {r[0]:5.2f} ({r[1]:.2f})  {r[2]:5.1f}  {r[3]:5.1f}  {r[4]:4.1f}")
    print("The number of comparisons (beta = 0 and 0.5): true utility at the end, model reward")
    for pairs in (100, 300, 1000, 3000):
        t = experiment(pairs=pairs, betas=(0.0, 0.5))[0]
        print(f"  {pairs:4d}: {t[0, 0]:5.2f} {t[0, 2]:5.1f}   {t[1, 0]:5.2f} {t[1, 2]:5.1f}")
