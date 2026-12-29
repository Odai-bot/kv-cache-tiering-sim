"""Why a KV cache exists, in one small attention layer.

To produce the next token, the model compares it with every earlier token, using a key (K) and a
value (V) per earlier token. K and V of old tokens never change, so they can be kept
instead of computed again at every step. The weights here are random: the point is the work, not
the text.
"""
import time

import numpy as np

DIM = 64
rng = np.random.default_rng(0)
WQ, WK, WV = (rng.normal(size=(DIM, DIM)) / DIM**0.5 for _ in range(3))


def attend(q, keys, values):
    """One token looks back at all tokens so far."""
    scores = keys @ q / DIM**0.5
    weights = np.exp(scores - scores.max())
    return (weights / weights.sum()) @ values


def generate(prompt, steps, use_cache):
    """Returns the outputs, and how many tokens had K and V computed."""
    tokens = list(prompt)
    keys, values = np.empty((0, DIM)), np.empty((0, DIM))
    computed, outputs = 0, []
    for _ in range(steps):
        if not use_cache:  # forget everything and start again
            keys, values = np.empty((0, DIM)), np.empty((0, DIM))
        new = np.array(tokens[len(keys):])
        keys = np.vstack([keys, new @ WK])
        values = np.vstack([values, new @ WV])
        computed += len(new)
        out = attend(tokens[-1] @ WQ, keys, values)
        outputs.append(out)
        tokens.append(np.tanh(out))  # stands in for "pick the next word"
    return np.array(outputs), computed


if __name__ == "__main__":
    prompt = rng.normal(size=(1000, DIM))
    results = {}
    for use_cache in (False, True):
        t0 = time.perf_counter()
        results[use_cache], work = generate(prompt, 200, use_cache)
        print(f"KV cache {'on ' if use_cache else 'off'}: K,V computed for {work:7,} tokens, "
              f"{time.perf_counter() - t0:.3f} s")
    print("Same output:", np.allclose(results[False], results[True]))
