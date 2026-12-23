"""A model inside a system: context, retrieval, and a retry rule (week 12).

The small language model of tinylm.py can do one thing: look up the value
of a key in its context. It was trained on 12 pairs. Here it is placed in
a world with 32 facts (one value for every key), more than fit into our
chosen context of 11 pairs and one query. Four systems are built around
the same model:

    model alone        the fact is not in the context: the model must guess
    retrieval          a retriever fetches the fact from a store and puts it
                       into the context, among ten other facts
    imperfect          the retriever misses with some probability (it
                       returns an unrelated fact), or returns a fact which
                       is out of date (the right key with an old value)
    retry              a controller looks at the probability which the model
                       gives to its answer and calls the retriever again if
                       it is below 1/2, at most three calls in total

Run:  python compound.py     (prints the numbers quoted on the slides;
                              needs tinylm.py, trains the model if
                              tinylm.pt is not there)
"""
import os

import numpy as np
import torch

from tinylm import KEYS, VALUES, PAIRS, TinyLM, train

CONTEXT = PAIRS - 1                                      # pairs which fit before the question


def load_model(path="tinylm.pt"):
    """The trained model of tinylm.py (trained here if the file is missing)."""
    if os.path.exists(path):
        model = TinyLM()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model
    model = train()[0]
    torch.save(model.state_dict(), path)
    return model


def ask(model, context_keys, context_values, key):
    """One model call per question.  context_keys and context_values are
    [n, CONTEXT]; key is [n].  Returns the answers and their probabilities."""
    n = len(key)
    tokens = np.zeros((n, 2 * CONTEXT + 1), dtype=np.int64)
    tokens[:, 0:-1:2], tokens[:, 1::2], tokens[:, -1] = context_keys, KEYS + context_values, key
    with torch.no_grad():
        p = torch.softmax(model(torch.from_numpy(tokens))[:, -1], dim=-1).numpy()
    answer = p[:, KEYS:].argmax(axis=1)
    return answer, p[np.arange(n), KEYS + answer]


def build_context(facts, key, rng, hit, stale):
    """Ten unrelated facts and one retrieved item in a random slot.  If
    `hit`, the item is the fact asked for (with a wrong, old value if
    `stale`); otherwise it is one more unrelated fact."""
    n = len(key)
    others = np.array([rng.permutation(np.delete(np.arange(KEYS), k))[:CONTEXT] for k in key])
    keys, values = others.copy(), facts[np.arange(n)[:, None], others]
    slot = rng.integers(0, CONTEXT, n)
    rows = np.flatnonzero(hit)
    keys[rows, slot[rows]] = key[rows]
    old = (facts[rows, key[rows]] + rng.integers(1, VALUES, len(rows))) % VALUES
    values[rows, slot[rows]] = np.where(stale[rows], old, facts[rows, key[rows]])
    return keys, values


def run_system(model, recall=1.0, stale=0.0, retries=1, threshold=0.5, questions=4000, seed=0):
    """Returns the share of right answers, the mean number of retriever
    calls, and the mean confidence of the right and of the wrong answers.
    retries is the maximum total number of attempts, including the first.
    Each retry draws a fresh context. For compatibility recall=0 denotes
    the model alone (one prompt with unrelated facts and no paid calls)."""
    if not all(0 <= x <= 1 for x in (recall, stale, threshold)):
        raise ValueError("recall, stale and threshold must lie in [0, 1]")
    if retries < 1 or questions < 1:
        raise ValueError("require at least one attempt and one question")
    rng = np.random.default_rng(seed)
    facts = rng.integers(0, VALUES, (questions, KEYS))                   # a world per question
    key = rng.integers(0, KEYS, questions)
    answer = np.zeros(questions, dtype=np.int64)
    confidence, calls = np.zeros(questions), np.zeros(questions)
    todo = np.ones(questions, dtype=bool)
    for _ in range(retries if recall > 0 else 1):
        index = np.flatnonzero(todo)
        if len(index) == 0:
            break
        hit, old = rng.random(len(index)) < recall, rng.random(len(index)) < stale
        keys, values = build_context(facts[index], key[index], rng, hit, old)
        answer[index], confidence[index] = ask(model, keys, values, key[index])
        calls[index] += recall > 0
        todo[index] = confidence[index] < threshold
    right = answer == facts[np.arange(questions), key]
    return (right.mean(), calls.mean(), confidence[right].mean() if right.any() else np.nan,
            confidence[~right].mean() if (~right).any() else np.nan)


if __name__ == "__main__":
    model = load_model()
    print("32 facts, a context of 11 pairs, 4000 questions: right answers, retriever calls,")
    print("mean confidence of the right and of the wrong answers")
    for name, kwargs in (("model alone (fact not in the context)", dict(recall=0.0)),
                         ("retrieval, perfect", dict(recall=1.0)),
                         ("retrieval, misses 30%", dict(recall=0.7)),
                         ("  with up to 3 tries if unsure", dict(recall=0.7, retries=3)),
                         ("retrieval, 10% of the facts out of date", dict(recall=1.0, stale=0.1)),
                         ("  with up to 3 tries if unsure", dict(recall=1.0, stale=0.1, retries=3)),
                         ("misses 30% and 10% out of date, 3 tries", dict(recall=0.7, stale=0.1, retries=3))):
        right, calls, c_right, c_wrong = run_system(model, **kwargs)
        print(f"  {name:42s} {100 * right:5.1f}%   {calls:.2f}   {c_right:.3f}   {c_wrong:.3f}")
