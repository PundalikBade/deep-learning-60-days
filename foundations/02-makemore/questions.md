# Chapter 2 · Practice and interview preparation

[Study chapter](README.md) · [Counting lab](counts.py) · [Neural lab](neural.py)

## Five problems to solve on paper or in Python

### 1. Build a table

Use the names **bob** and **bo** with vocabulary [. , b, o]. Draw the count matrix and compute the probability of generating exactly bo.

<details><summary>Worked solution</summary>

The pairs are .b, bo, ob, b. and .b, bo, o. The rows are [0,2,0], [1,0,2], [1,1,0]. They sum to seven. Multiply start → b, b → o and o → stop to get 1 × 2/3 × 1/2 = 1/3.

</details>

### 2. Rescue an unseen pair

With the same data, score **boo** before and after add-one smoothing. Include the final stop.

<details><summary>Worked solution</summary>

The raw oo count is zero, giving infinite NLL. The smoothed probabilities are 3/5, 3/6, 1/5 and 2/5. Their product is 0.024. Mean NLL is −ln(0.024)/4 ≈ 0.9324.

</details>

### 3. Diagnose a silent bug

A colleague writes P = C / C.sum(1) on a square tensor. Explain why the code runs and write a failing check with the Chapter 2 matrix.

<details><summary>Worked solution</summary>

The denominator is a vector aligned with columns. For the chapter matrix the first row sums to 0.5. Preserve the second axis.

```python
import torch
C = torch.tensor([[0,2,0,0], [2,0,1,1], [0,1,0,0], [0,1,0,0]])
assert not torch.allclose((C / C.sum(1)).sum(1), torch.ones(4))
P = C / C.sum(1, keepdim=True)
assert torch.allclose(P.sum(1), torch.ones(4))
```

</details>

### 4. Derive a gradient

Two examples have the same input and targets 0 and 2. For three zero logits, find the mean gradient for the shared row. Verify with autograd.

<details><summary>Worked solution</summary>

Subtract the observed fractions [1/2, 0, 1/2] from the predicted fractions [1/3, 1/3, 1/3]. The gradient is [−1/6, 1/3, −1/6].

```python
import torch
import torch.nn.functional as F
z = torch.zeros(3, requires_grad=True)
F.cross_entropy(z.expand(2, -1), torch.tensor([0, 2])).backward()
assert torch.allclose(z.grad, torch.tensor([-1/6, 1/3, -1/6]))
```

</details>

### 5. Choose a checkpoint

Using the chapter results, select a neural checkpoint. Then choose among all listed models. Explain the limitation.

<details><summary>Worked solution</summary>

Among the reported neural checkpoints, step 50 has the lowest validation NLL at 1.2829. Add-one counts lead overall at 1.1172. Both decisions depend on a single held-out name. Repeat with more validation data and use a separate test split for final reporting.

</details>

## 25 interview questions

Try explaining each answer in 30 seconds, then expand the group.

### Data and probability

1. What does a language model predict?
2. What assumption defines a bigram model?
3. Why does emma produce five examples?
4. Why can one boundary token serve two roles?
5. Why split names before extracting pairs?

<details><summary>Answers 1–5</summary>

1. A distribution over the next token given context. Multiplying conditionals scores a sequence.
2. The latest token contains all the context used for the next prediction.
3. Four letters plus one stop prediction.
4. As input it starts a sequence. Sampling it ends generation immediately.
5. Otherwise transitions from the same name can leak into validation.

</details>

### Counting and sampling

6. How large is a 27-symbol bigram table?
7. Why normalize each row separately?
8. How do you handle a row of zeros?
9. How does sampling differ from greedy decoding?
10. Why might a generator return an empty name?

<details><summary>Answers 6–10</summary>

6. 729 cells. Each normalized row has 26 independent probabilities.
7. Each row represents a separate condition on the previous token.
8. Use positive pseudocounts or a documented fallback distribution.
9. Sampling draws according to weights. Greedy always takes a maximum.
10. Smoothing can give the boundary-to-boundary transition positive probability.

</details>

### Evaluation

11. Why take logs?
12. Why average loss per token?
13. What loss does a uniform 27-way predictor achieve?
14. How does perplexity relate to NLL?
15. What happens as alpha gets very large?

<details><summary>Answers 11–15</summary>

11. Products become sums, reducing numerical underflow when computed from log probabilities.
12. To compare average surprise across different numbers of predictions using the same vocabulary and tokenization.
13. ln(27) ≈ 3.296 nats.
14. Exponentiate the mean NLL measured in nats.
15. Pseudocounts dominate the data and rows approach uniform.

</details>

### Neural implementation

16. Why avoid treating token IDs as scalar features?
17. Why does one-hot multiplication equal indexing?
18. What happens if we add 100 to every logit?
19. Why use cross_entropy on raw logits?
20. What gradient does one target contribute?

<details><summary>Answers 16–20</summary>

16. The arbitrary numbering implies meaningless numerical distances.
17. Only one row has coefficient 1. All others have coefficient 0.
18. The common exponential factor cancels. Use stable softmax to avoid overflow.
19. It combines log-softmax and target loss for class IDs. Passing probabilities changes the objective.
20. Predicted probabilities minus the one-hot target, divided by batch size for a batch mean.

</details>

### Engineering judgment

21. Can a single bigram weight matrix remember two previous tokens?
22. Why can two different weight matrices give identical predictions?
23. How are L2 and additive smoothing related?
24. How would you test a new implementation?
25. What experiment would justify adding context?

<details><summary>Answers 21–25</summary>

21. With one current-token ID as input it always selects the same row for identical final tokens.
22. Adding any constant separately to each row preserves its softmax.
23. Both can reduce extreme confidence. One penalizes weights and the other changes counts.
24. Check pair totals, row sums, fixed-seed sampling, one-hot versus lookup, manual versus built-in loss and finite-difference gradients.
25. Compare bigram and trigram validation NLL with identical splits, vocabulary and boundary rules. Measure memory and unseen contexts too.

</details>

## Seven-day coding plan

| Day | Deliverable |
|---|---|
| 1 | Draw the bob and bo table from memory. |
| 2 | Rebuild pair extraction and row normalization without copying. |
| 3 | Write a seeded sampler and test its stopping rule. |
| 4 | Compare alpha values 0.1, 0.5 and 1 on validation data. |
| 5 | Implement one-hot multiplication and replace it with indexing. |
| 6 | Derive the gradient, verify it and train the neural model. |
| 7 | Explain the validation results and write a short experiment report. |

**Finish line.** Starting with a blank file, train both models and explain why lower training loss can coincide with worse predictions on new names.
