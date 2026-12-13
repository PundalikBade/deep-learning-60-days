"""CPU bigram classifier. Run beside counts.py."""
import sys
import torch
import torch.nn.functional as F
from counts import dataset, pairs, fit, nll, sample
from random import Random


def run(path=None):
    torch.set_num_threads(1)
    train, valid, vocab = dataset(path)
    V = len(vocab)
    ids = {c: i for i, c in enumerate(vocab)}

    def encode(words):
        data = [(ids[x], ids[y]) for w in words for x, y in pairs(w)]
        return torch.tensor(data, dtype=torch.long).T

    x, y = encode(train)
    xv, yv = encode(valid)
    W = torch.zeros(V, V, requires_grad=True)
    # Test both implementations on distinct rows, without a huge one-hot batch.
    probe = torch.arange(V*V, dtype=torch.float32).reshape(V, V)
    small = x[:16]
    assert torch.equal(F.one_hot(small, V).float() @ probe, probe[small])
    table = fit(train, vocab)
    P = torch.tensor([list(table[c].values()) for c in vocab])
    assert torch.allclose(P.log().softmax(1), P, atol=1e-6)
    assert abs(F.cross_entropy(P.log()[xv], yv).item() - nll(table, valid)) < 1e-5

    penalty = 0.01
    for step in range(201):
        W.grad = None
        logits = W[x]
        ce = F.cross_entropy(logits, y)
        objective = ce + penalty * W.square().mean()
        if step == 0:
            initial = ce.item()
            manual = -logits.log_softmax(1)[torch.arange(len(y)), y].mean()
            assert torch.allclose(ce, manual)
        if step % 50 == 0:
            with torch.no_grad():
                print(step, "train NLL", ce.item(), "validation NLL",
                      F.cross_entropy(W[xv], yv).item())
        if step == 200:
            break
        objective.backward()
        with torch.no_grad():
            W -= 5.0 * W.grad

    if not path:
        assert ce.item() < initial
    rows = W.detach().softmax(1).tolist()
    model = {c: dict(zip(vocab, row)) for c, row in zip(vocab, rows)}
    rng = Random(42)
    print([sample(model, rng) for _ in range(10)])


if __name__ == "__main__":
    run(*sys.argv[1:])
