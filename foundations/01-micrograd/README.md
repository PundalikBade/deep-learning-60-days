# Lecture 1 · How neural networks learn

[Video](https://youtu.be/VMj-3S1tku0) · [Timestamped transcript](https://idvorkin-ai-tools.github.io/micrograd-field-map/transcript.html) · [Karpathy’s Micrograd](https://github.com/karpathy/micrograd) · [Lecture notebooks](https://github.com/karpathy/nn-zero-to-hero) · [Practice and solutions](questions.md)

Study notes for Andrej Karpathy’s first Zero to Hero lecture. Start with a prediction, derive the update by hand, then check it against code.

From the repository root run these commands in your Python environment.

```bash
cd foundations/01-micrograd
python lab.py
python -m pip install torch
python xor.py
```

[lab.py](lab.py) needs only Python. [xor.py](xor.py) uses PyTorch on CPU. Tested with Python 3.12 and PyTorch 2.15.0+cpu.

## 1 · What changes when a model learns?

Suppose 1, 2, 3 and 4 thousand square feet cost 20, 40, 60 and 80 lakh respectively in a toy dataset. A model $\hat y=wx+b$ starts with $w=5$ and $b=0$. For $x=2$ it predicts 10 instead of 40. Keep b fixed at zero for this experiment. Squared error is $(10-40)^2=900$. Which direction should w move?

```mermaid
flowchart TD
    X[Training inputs] --> P[Predict]
    W[Weights] --> P
    P --> L[Compute loss]
    Y[Targets] --> L
    L --> B[Backpropagate gradients]
    B --> U[Optimizer updates parameters]
    U --> W
```

## 2 · Derivative as local sensitivity

For $f(x)=x^2$, the slope is $2x$. At 3, adding 0.01 changes the output by about 0.06. The exact change is 0.0601. The extra 0.0001 comes from squaring the small step.

```mermaid
xychart-beta
    title "Square function and its minimum"
    x-axis "x" [-3, -2, -1, 0, 1, 2, 3]
    y-axis "x squared" 0 --> 9
    line [9, 4, 1, 0, 1, 4, 9]
```

Negative slope means the function falls as x increases locally. Positive slope means it rises. Magnitude tells you sensitivity. Zero slope alone cannot distinguish a minimum, maximum or stationary inflection point.

$$
f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}h
$$

Try the lecture polynomial. Its derivative is $6x-4$, giving 14 at 3.

```python
def f(x):
    return 3*x**2 - 4*x + 5

h = 0.0001
print(f(3))                     # 20
print((f(3+h)-f(3))/h)          # about 14.0003
print((f(3+h)-f(3-h))/(2*h))    # about 14
```

The last expression uses both sides. Very small h can cause rounding errors when nearly equal values are subtracted.

## 3 · Partial derivatives and gradients

For $d=ab+c$, hold two inputs fixed and vary the third. At $(2,-3,10)$ the value is 4. Increasing a by 0.01 decreases d by 0.03. Increasing b by 0.01 raises d by 0.02. Increasing c by 0.01 raises d by 0.01.

$$
\nabla d=(b,a,1)=(-3,2,1)
$$

In lab.py, check() changes one coordinate at a time to validate the gradient of a longer expression.

## 4 · Read a computational graph

Follow the arrows for the forward pass. Read the gradient labels in reverse, starting at L.

```mermaid
flowchart TD
    A["a = 2 | grad 6"] --> E["e = a × b = −6 | grad −2"]
    B["b = −3 | grad −4"] --> E
    E --> D["d = e + c = 4 | grad −2"]
    C["c = 10 | grad −2"] --> D
    D --> L["L = d × f = −8 | grad 1"]
    F["f = −2 | grad 4"] --> L
```

Here L is a scalar example, separate from the nonnegative squared error used for training.

## 5 · Build a Value object

Open [lab.py](lab.py). Each number carries data, a gradient, its parents, an operation label and a function for sending gradients to its parents.

| Python feature | Role |
|---|---|
| __init__ and __repr__ | Construct and inspect a node |
| __add__ and __mul__ | Turn arithmetic into graph construction |
| Reflected operators | Support 2 * x when x is a Value |
| Closure | Remember the operands and result for backward |
| Recursion and set | Traverse each node once |

```python
from lab import Value
a, b, c, f = map(Value, [2, -3, 10, -2])
L = (a*b + c)*f
L.backward()
print(a, b, c, f)
```

## 6 · Backpropagation by hand

If $L$ depends on $u$ and $u$ depends on $x$, multiply the incoming gradient by the local derivative.

$$
\frac{\partial L}{\partial x}=\frac{\partial L}{\partial u}\frac{\partial u}{\partial x}
$$

1. Seed L with 1 because its derivative with respect to itself is 1.
2. At $L=df$, send $f=-2$ to d and $d=4$ to f.
3. At $d=e+c$, both local slopes are 1. Send −2 to e and c.
4. At $e=ab$, send $(-2)(-3)=6$ to a and $(-2)(2)=-4$ to b.

| Operation | Local derivative in x |
|---|---|
| $x+y$ or $x-y$ | 1 |
| $xy$ | y |
| $x^n$ | $nx^{n-1}$ where defined |
| $e^x$ | $e^x$ |
| $\ln x$ | $1/x$ for positive x |
| $\tanh x$ | $1-\tanh^2 x$ |
| ReLU | 0 below zero, 1 above zero, undefined at zero |

## 7 · Build a neuron

```mermaid
flowchart LR
    A["2 × 0.5"] --> S["Sum = 1"]
    B["1 × −0.5"] --> S
    C["Bias = 0.5"] --> S
    S --> T["tanh = 0.76159"]
```

For $z=w_1x_1+w_2x_2+b$ and $o=\tanh z$, the local slope is $1-o^2=0.41997$. Multiply by each input to get weight gradients 0.83995 and 0.41997. Bias has gradient 0.41997. When tanh approaches either limit, its slope approaches zero.

Two affine layers alone collapse into one, as $4(2x+3)+5=8x+17$ illustrates. Nonlinear activations let the network learn curved boundaries.

| Activation | Expression | Typical use |
|---|---|---|
| ReLU | $\max(0,x)$ | Hidden layers |
| Sigmoid | $1/(1+e^{-x})$ | Binary probabilities |
| Tanh | $(e^{2x}-1)/(e^{2x}+1)$ | Bounded hidden units |
| GELU | $x\Phi(x)$ | Transformer blocks |
| SiLU | $x\sigma(x)$ | Gated networks |

## 8 · Automate the backward pass

For each operation, compute the output immediately and save a local backward rule. Multiplication saves both input values. During backward, multiply each by the output gradient and add to the opposite input. A single reverse sweep computes gradients for all reachable weights. Central differences would need two evaluations per weight.

## 9 · Shared nodes and topological order

```mermaid
flowchart TD
    X["x = 3"] -->|left input| M["x² = 9"]
    X -->|right input| M
    M --> Y["x² + x = 12"]
    X -->|direct| Y
```

The contributions are 3, 3 and 1. Using assignment would erase earlier paths. Use += to get 7. Visit parents before appending each node, then reverse that list for backward. A shared intermediate must receive all contributions before it propagates. The lab tests $u=x^2$ and $u^2+u$ at 3, giving 114.

## 10 · PyTorch autograd

```python
import torch
x = torch.tensor(3., requires_grad=True)
(x*x + x).backward()
print(x.grad)  # tensor(7.)
```

PyTorch accumulates leaf gradients across calls. The teaching engine clears reachable gradients at the start of each backward call. Both sum paths within one pass.

## 11 · From one neuron to an MLP

A layer computes many neurons together. A multilayer perceptron stacks layers. In [xor.py](xor.py) each row contains two bits. The target is 1 when they differ. Opposite corners share a class, so one straight line cannot separate them.

| Stage | Batch shape | Parameters |
|---|---|---:|
| Four input pairs | 4 × 2 | 0 |
| Linear 2 → 8 | 4 × 8 | 16 weights + 8 biases |
| Tanh | 4 × 8 | 0 |
| Linear 8 → 1 | 4 × 1 | 8 weights + 1 bias |

The optimizer receives 33 trainable scalars through model.parameters(). BCEWithLogitsLoss takes raw scores. Apply sigmoid for inference. Fitting all four examples checks implementation only. It gives no estimate of generalization.

## 12 · Loss, gradient descent and debugging

Return to the house example. For $L=(wx-y)^2$, the gradient is $2(wx-y)x=-120$. With learning rate 0.1 the update gives $w=5-0.1(-120)=17$. The prediction rises to 34 and loss falls to 36.

| Step | Weight | Loss |
|---:|---:|---:|
| 0 | 5 | 900 |
| 1 | 17 | 36 |
| 2 | 19.4 | 1.44 |
| 3 | 19.88 | 0.0576 |
| 4 | 19.976 | 0.002304 |
| 5 | 19.9952 | 0.00009216 |

```python
optimizer.zero_grad()       # clear old gradients
logits = model(X)           # forward pass
loss = criterion(logits, y) # scalar objective
loss.backward()             # compute gradients
optimizer.step()            # update weights and biases
```

Try changing the regression learning rate to 0.3. Each step multiplies the weight error by $1-8\eta=-1.4$, so the sign alternates and the error grows. Restore 0.1 to pass the convergence check.

## Seven days of practice

Spend 45 minutes on theory, 90 on coding, 30 on problems and 15 on recall each day.

1. Check slopes numerically for three functions.
2. Draw and solve ten small graphs by hand.
3. Rebuild Value with addition and multiplication.
4. Implement reverse traversal and test repeated inputs.
5. Combine scalar neurons into a layer and an MLP.
6. Train regression and XOR models. Compare gradients against PyTorch.
7. Complete the [five exercises and 25 interview questions](questions.md) and document your experiments.

## Portfolio extension · TinyGradLab

Extend the engine with powers, division and ReLU. Draw the graph automatically, implement SGD, and test against PyTorch on randomized inputs. Train on a nonlinear dataset with a held-out split. Report seed, baseline, training curves, test performance, failure cases and reproduction commands. Keep the scalar implementation small enough to explain in an interview.
