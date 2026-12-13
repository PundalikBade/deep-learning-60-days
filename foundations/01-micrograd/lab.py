"""Run with python lab.py. Only the standard library is required."""
import math


def numerical_derivative(function, x, h=1e-5):
    return (function(x + h) - function(x - h)) / (2 * h)


class Value:
    def __init__(self, data, parents=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents
        self.op = op
        self.propagate = lambda: None

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def propagate():
            self.grad += out.grad
            other.grad += out.grad
        out.propagate = propagate
        return out

    __radd__ = __add__

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        a, b = self.data, other.data
        out = Value(a * b, (self, other), "*")
        def propagate():
            self.grad += b * out.grad
            other.grad += a * out.grad
        out.propagate = propagate
        return out

    __rmul__ = __mul__

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def propagate():
            self.grad += (1 - t*t) * out.grad
        out.propagate = propagate
        return out

    def backward(self):
        order, seen = [], set()
        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for parent in node.parents:
                visit(parent)
            order.append(node)
        visit(self)
        # This teaching engine clears all reachable gradients on each call.
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            node.propagate()


def check():
    def f(x):
        return 3*x*x - 4*x + 5
    assert abs(numerical_derivative(f, 3) - 14) < 1e-7

    def expression(a, b, c, d):
        return (a*b + c)*d
    values = [2, -3, 10, -2]
    nodes = list(map(Value, values))
    loss = expression(*nodes)
    loss.backward()
    assert loss.data == -8
    assert [n.grad for n in nodes] == [6, -4, -2, 4]
    for i, node in enumerate(nodes):
        def vary(x):
            return expression(*values[:i], x, *values[i+1:])
        assert abs(numerical_derivative(vary, values[i]) - node.grad) < 1e-7
    print("Expression gradients", nodes)

    x = Value(3)
    (x*x + x).backward()
    assert x.grad == 7
    u = x*x
    (u*u + u).backward()
    assert x.grad == 114

    w1, w2, bias = Value(0.5), Value(-0.5), Value(0.5)
    y = (2*w1 + w2 + bias).tanh()
    y.backward()
    assert abs(w1.grad - numerical_derivative(lambda w: math.tanh(2*w), .5)) < 1e-7
    print("Neuron", y.data, w1.grad, w2.grad, bias.grad)


def train():
    w = Value(5)
    for epoch in range(10):
        error = 2*w + (-40)
        loss = error*error
        loss.backward()
        print(f"{epoch=} weight={w.data:.6f} loss={loss.data:.9f}")
        w.data -= 0.1*w.grad
    assert abs(w.data - 20) < 1e-5


if __name__ == "__main__":
    check()
    train()
