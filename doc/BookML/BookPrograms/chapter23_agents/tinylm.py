"""A small language model, written out and trained (week 12).

A decoder-only transformer with two layers and one attention head per layer,
in about sixty lines of PyTorch, trained by next-token prediction.  The
"language" is synthetic, so that everything about it is known exactly:

    k1 v1 k2 v2 k3 v3 ...

A sequence consists of pairs of a key and a value.  Each key is either new
(then its value is random) or, with probability 1/2, a key which occurred
earlier in the same sequence (then its value is the one it had before).
The assignment of values to keys is drawn afresh for every sequence.  No
amount of training can store it in the weights: the value of a repeated key
can only be found by looking it up in the context.

Because the source is known, so is the best possible loss: the entropy of
the next token given everything before it.  The trained model is compared
with that bound, position by position.

Run python tinylm.py in a scratch directory to train from scratch.
It writes tinylm.pt and prints diagnostics. Results can differ from
the archived checkpoint used in the slides.
"""
import math

import numpy as np
import torch
from torch import nn

KEYS, VALUES, PAIRS = 32, 32, 12                 # keys are tokens 0..31, values 32..63
VOCAB, LENGTH = KEYS + VALUES, 2 * PAIRS
torch.set_num_threads(2)


def sample_batch(n, rng, pairs=PAIRS, repeat=0.5):
    """n sequences [n, 2 * pairs] and, for each pair, whether its key was
    seen before in the sequence [n, pairs]."""
    if n < 1 or pairs < 1 or not 0 <= repeat <= 1:
        raise ValueError("require positive sample and pair counts and a repeat probability")
    rows = np.arange(n)
    order = np.argsort(rng.random((n, KEYS)), axis=1)    # the new keys, in the order they will appear
    value = rng.integers(0, VALUES, (n, KEYS))           # this sequence's value of every key
    used = np.zeros(n, dtype=np.int64)
    tokens = np.zeros((n, 2 * pairs), dtype=np.int64)
    seen = np.zeros((n, pairs), dtype=bool)
    for p in range(pairs):
        again = (used > 0) & ((rng.random(n) < repeat) | (used == KEYS))
        index = np.where(again, (rng.random(n) * used).astype(np.int64), np.minimum(used, KEYS - 1))
        key = order[rows, index]
        used += ~again
        tokens[:, 2 * p], tokens[:, 2 * p + 1], seen[:, p] = key, KEYS + value[rows, key], again
    return torch.from_numpy(tokens), seen


def entropy_floor(pairs=PAIRS, repeat=0.5):
    """Exact expected conditional entropies in nats for each shifted target.

    Propagate the distribution of the number of distinct keys. The first
    key is given, so index 0 predicts the first value. If all keys are in
    use, the next key must repeat, regardless of the requested probability.
    """
    if pairs < 1 or not 0 <= repeat <= 1:
        raise ValueError("require positive pairs and a repeat probability")
    mass = np.zeros(KEYS + 1)
    mass[0] = 1.0
    floor = np.zeros(2 * pairs - 1)
    for t in range(pairs):
        following = np.zeros_like(mass)
        for u in np.flatnonzero(mass):
            r = 0.0 if u == 0 else (1.0 if u == KEYS else repeat)
            # Conditional on u, a key is uniform within its chosen group.
            if r > 0:
                floor[2 * t - 1] -= mass[u] * r * math.log(r / u)
                following[u] += mass[u] * r
            if r < 1:
                if t > 0:
                    floor[2 * t - 1] -= mass[u] * (1 - r) * math.log((1 - r) / (KEYS - u))
                following[u + 1] += mass[u] * (1 - r)
                floor[2 * t] += mass[u] * (1 - r) * math.log(VALUES)
        mass = following
    return floor


class Block(nn.Module):
    """One transformer block: causal self-attention and a feed-forward
    network, each with a residual connection and a layer norm before it."""

    def __init__(self, d, hidden):
        super().__init__()
        self.query, self.key, self.value, self.out = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, h):
        x = self.norm1(h)
        scores = self.query(x) @ self.key(x).transpose(1, 2) / math.sqrt(x.shape[-1])
        future = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device),
                            diagonal=1)
        self.weights = torch.softmax(scores.masked_fill(future, -torch.inf), dim=-1)   # kept for inspection
        h = h + self.out(self.weights @ self.value(x))
        return h + self.mlp(self.norm2(h))


class TinyLM(nn.Module):
    def __init__(self, d=64, layers=2, max_length=64):
        super().__init__()
        self.token, self.position = nn.Embedding(VOCAB, d), nn.Embedding(max_length, d)
        self.blocks = nn.ModuleList(Block(d, 4 * d) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, VOCAB)

    def forward(self, tokens):
        if tokens.shape[1] > self.position.num_embeddings:
            raise ValueError("input exceeds the position table")
        h = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))                   # logits for the next token, at every position


def losses(model, tokens):
    """Cross-entropy of the next token at every position [n, length - 1]."""
    logits = model(tokens[:, :-1])
    return nn.functional.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction="none")


def train(steps=2000, batch=128, lr=1e-3, seed=0, log_every=50):
    """Next-token training.  Returns the model and a log of (step, mean
    loss, loss on the values of repeated keys)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TinyLM()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    log = []
    for step in range(1, steps + 1):
        tokens, seen = sample_batch(batch, rng)
        loss = losses(model, tokens)
        optimizer.zero_grad()
        loss.mean().backward()
        optimizer.step()
        if step % log_every == 0 or step == 1:
            lookup = loss[:, 0::2][torch.from_numpy(seen)].mean().item()
            log.append((step, loss.mean().item(), lookup))
    return model, np.array(log)


def lookup_accuracy(model, pairs=PAIRS, n=4000, seed=5):
    """For the values of repeated keys in fresh sequences: the share which
    the model gets right, and the mean probability it gives to its answer."""
    tokens, seen = sample_batch(n, np.random.default_rng(seed), pairs)
    with torch.no_grad():
        p = torch.softmax(model(tokens[:, :-1]), dim=-1)[:, 0::2]        # predictions of the values
    confidence, answer = p.max(dim=-1)
    mask = torch.from_numpy(seen)
    if not mask.any():
        raise ValueError("no repeated keys in this sample")
    right = (answer == tokens[:, 1::2])[mask].float().mean().item()
    return right, confidence[mask].mean().item()


def loss_by_position(model, n=4000, seed=6):
    tokens, _ = sample_batch(n, np.random.default_rng(seed))
    with torch.no_grad():
        return losses(model, tokens).mean(dim=0).numpy()


def conflicting(model, n=2000, seed=7):
    """A key is given two different values, then asked for again.  Returns
    the mean probability of the first and of the second value."""
    rng = np.random.default_rng(seed)
    tokens, _ = sample_batch(n, rng, pairs=6, repeat=0.0)               # six distinct keys
    first = tokens[:, 1].clone()
    second = KEYS + (first - KEYS + 1 + torch.from_numpy(rng.integers(0, VALUES - 1, n))) % VALUES
    tokens[:, 6], tokens[:, 7] = tokens[:, 0], second                    # pair 4: key 1 again, new value
    query = torch.cat([tokens, tokens[:, :1]], dim=1)                   # ... and key 1 once more
    with torch.no_grad():
        p = torch.softmax(model(query)[:, -1], dim=-1)
    rows = torch.arange(n)
    return p[rows, first].mean().item(), p[rows, second].mean().item()


def sampled_accuracy(model, temperatures=(0.0, 0.5, 1.0, 2.0, 4.0), n=4000, seed=8):
    """Probability that a value sampled at temperature tau is the right one,
    for repeated keys (tau = 0 is the greedy choice)."""
    tokens, seen = sample_batch(n, np.random.default_rng(seed))
    mask = torch.from_numpy(seen)
    with torch.no_grad():
        logits = model(tokens[:, :-1])[:, 0::2][mask]
    target = tokens[:, 1::2][mask]
    out = []
    for tau in temperatures:
        if tau == 0:
            out.append((logits.argmax(dim=-1) == target).float().mean().item())
        else:
            p = torch.softmax(logits / tau, dim=-1)
            out.append(p[torch.arange(len(target)), target].mean().item())
    return out


if __name__ == "__main__":
    import time
    floor = entropy_floor()
    print(f"Best possible mean loss (entropy of the source): {floor.mean():.4f} nats;"
          f" uniform guessing: {math.log(VOCAB):.4f}")
    start = time.time()
    model, log = train()
    print(f"Training: {time.time() - start:.0f} s, {sum(p.numel() for p in model.parameters())} parameters")
    for step, loss, lookup in log[[0, 2, 4, 6, 8, 12, 20, 40]]:
        print(f"  step {int(step):5d}: loss {loss:.4f}   loss on values of repeated keys {lookup:.4f}")
    measured = loss_by_position(model)
    print(f"Loss on fresh sequences: {measured.mean():.4f} (floor {floor.mean():.4f}); values of pairs 1, 2, 6, 12: "
          + ", ".join(f"{measured[2 * p]:.3f} ({floor[2 * p]:.3f})" for p in (0, 1, 5, 11)))
    print("Values of repeated keys: right answers and mean confidence, by the length of the sequence")
    for pairs in (12, 16, 20, 24, 32):
        right, confidence = lookup_accuracy(model, pairs)
        print(f"  {pairs:2d} pairs ({2 * pairs} tokens; trained on {LENGTH}): right {100 * right:5.1f}%   "
              f"confidence {100 * confidence:5.1f}%")
    print("Sampling the value of a repeated key at temperature 0, 0.5, 1, 2, 4: right in "
          + ", ".join(f"{100 * x:.1f}%" for x in sampled_accuracy(model)))
    a, b = conflicting(model)
    print(f"A key with two different values: probability of the first value {a:.3f}, of the second {b:.3f}")
    torch.save(model.state_dict(), "tinylm.pt")
