"""A character bigram model with no external dependencies."""
from collections import Counter
from math import exp, log
from random import Random
from string import ascii_lowercase
from pathlib import Path
import sys


def pairs(word):
    return list(zip("." + word, word + "."))


def fit(words, vocab, alpha=1.0):
    if alpha < 0:
        raise ValueError("Smoothing must be nonnegative")
    counts = Counter(pair for word in words for pair in pairs(word))
    table = {}
    for x in vocab:
        row = [counts[x, y] + alpha for y in vocab]
        total = sum(row)
        if not total:
            raise ValueError("Empty row. Use positive smoothing.")
        table[x] = dict(zip(vocab, [v / total for v in row]))
        assert abs(sum(table[x].values()) - 1) < 1e-9
    return table


def nll(table, words):
    ps = [table[x][y] for w in words for x, y in pairs(w)]
    return -sum(log(p) for p in ps) / len(ps) if min(ps) else float("inf")


def sample(table, rng):
    x, out = ".", ""
    for _ in range(40):
        row = table[x]
        x = rng.choices(list(row), weights=list(row.values()))[0]
        if x == ".":
            return out
        out += x
    return out + "[cutoff]"


def dataset(path=None):
    if not path:
        return ["ana", "ada"], ["anna"], ".adn"
    words = [w.strip().lower() for w in Path(path).read_text(encoding="utf8").splitlines() if w.strip()]
    vocab = "." + ascii_lowercase
    if any(set(w) - set(ascii_lowercase) for w in words):
        raise ValueError("Use a-z names only, one per line")
    unique = sorted(set(words))
    if len(unique) < 2:
        raise ValueError("Need at least two distinct names")
    Random(42).shuffle(unique)
    held = set(unique[:max(1, len(unique)//10)])
    return [w for w in words if w not in held], [w for w in words if w in held], vocab


if __name__ == "__main__":
    train, valid, vocab = dataset(*sys.argv[1:])
    if len(sys.argv) == 1:
        raw = fit(train, vocab, 0)
        assert nll(raw, valid) == float("inf")
        assert abs(nll(raw, train) - .5198603854) < 1e-8
    table = fit(train, vocab)
    print("After a", table["a"])
    for label, words in [("train", train), ("validation", valid)]:
        loss = nll(table, words)
        print(label, "NLL", loss, "perplexity", exp(loss))
    rng = Random(42)
    print([sample(table, rng) for _ in range(10)])
