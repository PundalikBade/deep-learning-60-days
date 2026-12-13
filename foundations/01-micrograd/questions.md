# Lecture 1 · Practice and interview guide

[Back to lesson](README.md) · Try each problem on paper before expanding the key.

## Five exercises

1. Differentiate $5x^2+3x-7$ at $x=4$.
2. For $L=(ab+c)d$ and $(a,b,c,d)=(3,4,2,-2)$, compute the output and all four gradients. Draw both passes.
3. Differentiate $x^2+x+x$ at 5. How many paths lead to x?
4. Update a weight of 10 using gradient 4 and learning rate 0.1.
5. Implement `numerical_derivative(function, x)` in plain Python. Test a constant, a quadratic and sine at zero.

<details><summary>Worked answers</summary>

1. $10x+3=43$.
2. $ab=12$, $ab+c=14$, $L=-28$. Multiplication by d sends −2 to the sum. The gradients in input order are $(-8,-6,-2,14)$.
3. $2x+1+1=12$. Four contributions, two through the product and two direct.
4. $10-0.1(4)=9.6$.
5. See [lab.py](lab.py). With a small positive h, average the slopes on either side. Expect 0 for a constant, 6 for the square at 3 and 1 for sine at zero, within floating-point tolerance.

</details>

## 25 interview questions

### Fundamentals

1. What does a derivative measure?
2. What is a gradient?
3. What does a computational graph represent?
4. How do weight and bias differ?
5. Why add nonlinear activations?
6. What does a loss function measure?
7. What does the learning rate control?

<details><summary>Answer checkpoints · 1–7</summary>

1. Local output change per unit input change.
2. The vector of partial derivatives of a scalar with respect to inputs.
3. Operations and their data dependencies.
4. A weight scales an input. Bias shifts the response even when inputs are zero.
5. Composed affine maps remain affine. Nonlinearities let a network bend its decision boundary.
6. A scalar cost representing how poorly predictions satisfy the objective.
7. The scale of a parameter update for a given optimizer direction.

</details>

### Implementation

8. Derive backpropagation for a multiplication gate.
9. Why does the chain rule appear?
10. Why use += for gradients?
11. Why call optimizer.zero_grad()?
12. What happens when the learning rate is too high?
13. Why traverse in reverse topological order?
14. Compare automatic and numerical differentiation.
15. Why does a linear classifier fail on XOR?

<details><summary>Answer checkpoints · 8–15</summary>

8. For $z=xy$ and incoming gradient g, add $gy$ to x's gradient and $gx$ to y's.
9. Each intermediate change affects downstream outputs through composed functions.
10. Shared inputs contribute along multiple paths. Sum them.
11. PyTorch accumulates leaf gradients across backward calls. Clear them before a fresh update unless deliberately accumulating batches.
12. The update can overshoot, oscillate or diverge. Try 0.3 in the regression lab.
13. A node must receive every downstream contribution before propagating.
14. Autodiff applies local derivative rules. Finite differences perturb values and incur rounding and truncation errors.
15. Opposite corners share a class. No straight line separates both pairs.

</details>

### Engineering

16. Explain reverse-mode automatic differentiation.
17. Why is reverse mode efficient for many weights and one loss?
18. What causes vanishing or exploding gradients?
19. How would you perform gradient checking?
20. Compare detach() and torch.no_grad().
21. Why does backpropagation use memory?
22. Implement scalar autograd from an empty file.
23. Derive the mean squared error gradient.
24. Implement a two-layer network using only NumPy.
25. How would you debug a loss that stays flat?

<details><summary>Answer checkpoints · 16–25</summary>

16. Record operations forward, seed the scalar output with 1, then propagate sensitivity backward.
17. One reverse sweep obtains every reachable input gradient. Central differences need two forward evaluations per parameter.
18. Products of layer derivatives may shrink or grow rapidly. Check layer gradient norms, initialization and activation saturation.
19. Use float64, fix random inputs, turn off stochastic layers and compare central differences with analytic gradients away from kinks. Check absolute and relative error.
20. detach() returns a tensor disconnected from the graph that shares storage. no_grad() disables recording for operations in a block.
21. Backward rules often need saved forward activations. Larger batches increase storage.
22. Support addition, multiplication and tanh. Test repeated inputs and shared intermediates against [lab.py](lab.py).
23. For $L=\frac1n\sum_i(\hat y_i-y_i)^2$, each prediction gradient is $2(\hat y_i-y_i)/n$. For linear regression multiply the residual vector by $2X^T/n$ to get the weight gradient.
24. Use H = tanh(X @ W1 + b1), P = H @ W2 + b2. For scalar output use G = 2*(P-y)/len(X), dW2 = H.T @ G, D = (G @ W2.T)*(1-H**2), dW1 = X.T @ D. Sum G and D over rows for the corresponding biases. Compute all gradients before updating.
25. Overfit one batch. Check target shapes, loss and output pairing, finite data, gradients, parameter changes and learning rate. Compare to a constant predictor.

</details>
