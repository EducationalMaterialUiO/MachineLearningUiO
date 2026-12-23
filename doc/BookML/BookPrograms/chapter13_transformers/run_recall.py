"""Reproduce Table 13.1. Pass --extended to include L=8 and other depths."""
import argparse
import json
import numpy as np
import attention as at
import recall


def run(length, model, steps):
    d = 86 if model == 'rnn' else 32
    pe = None if model == 'rnn' else at.positional_encoding(2 * length + 1, d)
    scores = []
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        if model == 'rnn':
            params, logits = recall.init_rnn(d, rng), recall.rnn_logits
        elif model == 'tr':
            params = recall.init_transformer(d, 2, 64, rng)
            logits = recall.transformer_logits
        else:
            params = recall.init_transformer2(d, 2, 64, rng)
            logits = recall.transformer2_logits
        _, score = recall.train(params, logits, length, d, n_iter=steps,
                                batch=64, gamma=3e-3, seed=seed, PE=pe)
        scores.append(score)
    return recall.n_params(params), scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended', action='store_true')
    parser.add_argument('--steps', type=int, default=3000)
    args = parser.parse_args()
    result = {}
    with open('recall_res.txt', 'w', buffering=1) as out:
        print('L  T  model     params   accuracy (two seeds)', file=out)
        for L in ([2, 4, 8] if args.extended else [2, 4]):
            for name in ('tr', 'rnn', 'tr2'):
                if name == 'tr2' and L == 2 and not args.extended:
                    continue
                count, scores = run(L, name, args.steps)
                result[f'{name}_{L}'] = scores
                print(f'{L} {2*L+1:2}  {name:6} {count:8}  {np.mean(scores):.3f}'
                      f' ({min(scores):.3f}-{max(scores):.3f})', file=out)
    with open('recall.json', 'w') as f:
        json.dump(result, f)
