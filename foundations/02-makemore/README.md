# Chapter 2 · Building a character language model

[Previous chapter](../01-micrograd/) · [Watch Karpathy’s lecture](https://youtu.be/PaCmpygFfXo) · [Transcript](https://lawwu.github.io/transcripts/transcript_PaCmpygFfXo.html) · [Original Makemore repository](https://github.com/karpathy/makemore) · [Exercises and interview guide](questions.md)

**If you have only seen Ana and Ada, how surprised should you be by Anna?** By the end of this chapter you will calculate an answer by hand, train a neural network to answer the same question and explain why two models disagree.

Chapter 1 showed how a scalar loss sends gradients back to weights. Here we decide what the inputs, weights and loss should mean when our data is text.

## Study route

| Video | Question to answer before moving on |
|---|---|
| [03:03](https://youtu.be/PaCmpygFfXo?t=183) | How many training pairs come from one name? |
| [12:45](https://youtu.be/PaCmpygFfXo?t=765) | What does each matrix cell count? |
| [24:02](https://youtu.be/PaCmpygFfXo?t=1442) | How does a row become a generated name? |
| [36:17](https://youtu.be/PaCmpygFfXo?t=2177) | Which axis should sum to one? |
| [50:14](https://youtu.be/PaCmpygFfXo?t=3014) | How do we score a model? |
| [1:00:50](https://youtu.be/PaCmpygFfXo?t=3650) | What if a pair never appeared? |
| [1:02:57](https://youtu.be/PaCmpygFfXo?t=3777) | Can a neural network learn the table? |
| [1:18:46](https://youtu.be/PaCmpygFfXo?t=4726) | Why softmax? |
| [1:35:49](https://youtu.be/PaCmpygFfXo?t=5749) | How do we train a batch? |
| [1:47:49](https://youtu.be/PaCmpygFfXo?t=6469) | Why does matrix multiplication select a row? |
| [1:50:18](https://youtu.be/PaCmpygFfXo?t=6618) | How does regularization affect confidence? |

## Part I · Learn by counting

### 1. Turn a name into supervised examples

A language model assigns probabilities to sequences. We generate text one token at a time by repeatedly predicting the next token. Here a token is one character. A bigram is an ordered pair of adjacent tokens. A bigram model remembers exactly one previous token.

Consider the lecture example **emma**. Add a dot at each end. A dot as input asks how to begin. A dot as output means stop.

| Position | Input | Correct next character |
|---:|:---:|:---:|
| 0 | . | e |
| 1 | e | m |
| 2 | m | m |
| 3 | m | a |
| 4 | a | . |

The same input m has two targets. A deterministic rule cannot get both right. A probability distribution can give both outcomes a chance.

```python
word = "emma"
pairs = list(zip("." + word, word + "."))
print(pairs)
```

A name of length L gives L + 1 examples. Build pairs separately for each name so the last letter of one never predicts the first letter of another.

### 2. Draw the entire model on paper

For our lab use only **ana** and **ada** for training. Reserve **anna** for validation. Fix the vocabulary in advance to dot, a, d, n. Use rows for the current token and columns for its successor.

```mermaid
flowchart LR
    S["Start"] -->|2| A["a"]
    A -->|1| N["n"]
    N -->|1| A
    A -->|1| D["d"]
    D -->|1| A
    A -->|2| E["Stop"]
```

Start and stop are drawn separately for readability. Both use ID 0.

| Current ↓ / next → | . | a | d | n | Total |
|---|---:|---:|---:|---:|---:|
| . | 0 | 2 | 0 | 0 | 2 |
| a | 2 | 0 | 1 | 1 | 4 |
| d | 0 | 1 | 0 | 0 | 1 |
| n | 0 | 1 | 0 | 0 | 1 |

Check the totals. Two names of length three give eight pairs. The a row contains four observations because a occurs twice in each name. In the lecture’s lowercase English setting, 26 letters plus the boundary give 27 × 27 = 729 cells.

### 3. Convert counts into probabilities

To answer “what comes after a?” restrict attention to the four times a was the input. Two ended a name, one led to d and one to n.

$$
P(j\mid i)=\frac{C_{ij}}{\sum_k C_{ik}}
$$

Thus $P(n\mid a)=1/4$. Dividing by all eight pairs would give the joint frequency of the pair, 1/8. These answer different questions.

```python
import torch
C = torch.tensor([[0,2,0,0], [2,0,1,1], [0,1,0,0], [0,1,0,0]])
P = C.float() / C.sum(dim=1, keepdim=True)
assert torch.allclose(P.sum(1), torch.ones(4))
```

**Broadcasting trap.** A [4, 1] denominator gives each row one divisor. Dropping keepdim produces [4], which aligns with the last axis. The code runs because the table is square, but the first row becomes [0, 0.5, 0, 0]. Always test row sums. If an entire row is empty, smooth before dividing.

### 4. Generate a name

```mermaid
flowchart TD
    A["Set current token to dot"] --> B["Read its probability row"]
    B --> C["Draw one next token"]
    C --> D{"Is it a dot?"}
    D -->|Yes| E["Return the name"]
    D -->|No| F["Append it and make it current"]
    F --> B
```

One possible walk is dot → a → n → a → d → a → dot. It produces **anada**, even though that name never appeared. Each transition was observed. This illustrates both the ability to recombine patterns and the limit of one-character memory.

Sampling respects probabilities. Greedy decoding always picks the largest value, yielding just **a** here. A fixed seed makes experiments repeatable within the same implementation. A length cap protects against long loops.

```python
g = torch.Generator().manual_seed(42)
idx = torch.multinomial(P[1], num_samples=1, generator=g).item()
print(".adn"[idx])
```

## Part II · Measure surprise

### 5. From sequence probability to loss

The exact chain rule conditions each token on its entire prefix. The bigram approximation replaces that prefix with its last token. Include the stop decision when scoring a complete name.

$$
P(\text{ana and stop})=1\times\tfrac14\times1\times\tfrac12=\tfrac18
$$

Products of many small probabilities can underflow. Taking logs turns products into sums. Negating makes an unlikely target expensive. Dividing by the number of predictions lets us compare datasets of different lengths using the same tokenization.

$$
\mathrm{NLL}=-\frac1M\sum_{t=1}^M\ln P(y_t\mid x_t)
$$

For ana the mean is $-\ln(1/8)/4=0.51986$ nats per token. Ada gives the same value. A uniform four-way guess costs $\ln 4=1.38629$. For 27 choices the baseline is about 3.296.

**Perplexity** is $\exp(\mathrm{NLL})$ with natural logs. A perplexity of 4 means the geometric mean probability assigned to correct targets is 1/4. It does not guarantee 25% classification accuracy.

### 6. What breaks on Anna?

The validation pairs are .a, an, nn, na and a. (where the final dot means stop). Training never showed n followed by n. One zero makes the product zero and the loss infinite.

Add a pseudocount $\alpha$ to every cell before normalizing. For vocabulary size V,

$$
P_\alpha(j\mid i)=\frac{C_{ij}+\alpha}{\sum_k C_{ik}+\alpha V}
$$

With $\alpha=1$, the n row becomes [1, 2, 1, 1] divided by 5. The a row becomes [3, 1, 2, 2] divided by 8.

| Pair in anna | Smoothed probability |
|---|---:|
| . → a | 3/6 |
| a → n | 2/8 |
| n → n | 1/5 |
| n → a | 2/5 |
| a → . | 3/8 |

Multiply to get **0.00375**. The mean loss is $-\ln(0.00375)/5=1.11720$. Smoothing has a cost. It takes some mass from observed outcomes and even allows an empty name. As alpha grows large, every row approaches uniform.

**Pause and run** [counts.py](counts.py). Match its a row and validation loss to the calculations above.

## Part III · Learn the same table with gradients

### 7. From token IDs to logits

Assign IDs in vocabulary order. For ana, inputs are [0, 1, 3, 1] and targets are [1, 3, 1, 0]. IDs are labels. An ID of 3 does not mean three times as much as 1.

A one-hot vector puts a single 1 in the chosen position. Multiplication by the weight matrix forms a weighted sum of rows. Every coefficient except one is zero.

$$
[0,1,0,0]W=0W_0+1W_1+0W_2+0W_3=W_1
$$

| Quantity | Shape for B examples | Meaning |
|---|---|---|
| x, y | [B] each | Current and next token IDs |
| X | [B, V] | One-hot inputs |
| W | [V, V] | Trainable scores |
| X @ W or W[x] | [B, V] | One score per candidate |
| Mean loss | scalar | Backpropagation starts here |

Direct indexing avoids allocating a large one-hot matrix. Repeated IDs select the same row and their gradients accumulate, just like shared nodes in Chapter 1.

### 8. Softmax and cross-entropy

A logit is an unrestricted score. Softmax exponentiates scores to make them positive and divides by their sum.

$$
p_j=\frac{\exp(z_j)}{\sum_k\exp(z_k)}
$$

Take logits $[\ln 3,0,\ln 2,\ln 2]$. Exponentiation gives [3, 1, 2, 2]. Normalization reproduces the smoothed a row exactly. More generally, setting W to the elementwise log of a strictly positive probability table reproduces that table under row-wise softmax.

Adding a constant to every score in one row leaves its probabilities unchanged. Subtracting the maximum before exponentiating improves numerical stability. Use the built-in loss for training.

```python
import torch.nn.functional as F
logits = W[x]
manual = -logits.log_softmax(dim=1)[torch.arange(len(y)), y].mean()
loss = F.cross_entropy(logits, y)
```

Each row contributes the negative log probability at its target column. Pass raw logits to cross_entropy. Applying softmax first would cause a second normalization inside the loss.

### 9. One backward pass by hand

For a single target y, expand the loss into a log-sum-exp term and a target score. Differentiate each term.

$$
\ell=\ln\sum_k e^{z_k}-z_y
\qquad
\frac{\partial\ell}{\partial z_j}=p_j-\mathbf{1}[j=y]
$$

For a → n at zero initialization, all probabilities are 0.25. The gradient is [0.25, 0.25, 0.25, −0.75]. A learning rate of 1 gives scores [−0.25, −0.25, −0.25, 0.75]. The probability of n rises to $e/(3+e)$, about 0.475. Other rows stay unchanged for this single example without regularization.

For a batch, average contributions over all examples. The two a → stop examples compete with a → d and a → n. At an unconstrained optimum the row gradient is zero when predicted proportions match empirical frequencies. Exact zeros require limiting logits approaching negative infinity relative to observed outcomes.

### 10. Train and regularize

[neural.py](neural.py) starts W at zero. Each row is a separate classifier, so zero initialization is adequate here. Hidden layers with interchangeable neurons require more care.

```python
W.grad = None
ce = F.cross_entropy(W[x], y)
objective = ce + 0.01 * W.square().mean()
objective.backward()
with torch.no_grad():
    W -= 5.0 * W.grad
```

The penalty discourages large scores. Pulling all scores toward zero pushes predictions toward uniform. Additive smoothing changes counts directly. L2 regularization changes the training objective and generally gives different probabilities. Report predictive loss separately from the penalty.

## Part IV · Read the experiment like an engineer

### 11. Reproduce the results

Run from the repository root. The small example needs no dataset download.

```bash
cd foundations/02-makemore
python counts.py
python -m pip install torch
python neural.py
```

CPU results on the included miniature example. Lower mean NLL is better.

| Model | Training | Validation |
|---|---:|---:|
| Uniform | 1.3863 | 1.3863 |
| Raw counts | 0.5199 | Infinite |
| Add-one counts | 0.9941 | **1.1172** |
| Neural, step 50 | 0.5412 | 1.2829 |
| Neural, step 100 | 0.5374 | 1.3207 |
| Neural, step 200 | **0.5367** among neural runs | 1.3283 |

From step 50 to 200 training improves while validation worsens. The model is becoming more confident in the training patterns, including the absence of nn. This is a useful overfitting demonstration. A single validation name cannot establish which method wins in general.

### 12. Move to a real dataset

Download [names.txt from Makemore](https://github.com/karpathy/makemore/blob/master/names.txt) as plain text into this directory, or use your own file with one a–z name per line.

```bash
python counts.py names.txt
python neural.py names.txt
```

Both scripts use the same deterministic split by distinct name with seed 42. Repeated names stay together. This validation split is an extension to the lecture. The reported toy results above use only ana, ada and anna.

**Portfolio experiment.** Reserve a separate test set before tuning. Compare a uniform predictor, counts at several alpha values, and the neural model with different penalties. Record the split, seed, validation loss and samples. Evaluate the selected model once on the untouched test set.

**Next question.** After seeing an and en, the bigram model sees only n. To distinguish those prefixes, store two characters of context. A dense trigram table needs $V^3$ cells. For V = 27 that is 19,683 entries. As context grows, learning shared representations becomes increasingly useful.

[Continue to the five exercises, 25 interview questions and seven-day plan →](questions.md)
