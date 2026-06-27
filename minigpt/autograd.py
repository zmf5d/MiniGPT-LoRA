"""基于计算图的自动微分引擎。

实现对标量张量的自动求导，支持常见的运算操作（加减乘除、指数、
对数、ReLU、tanh等），自动构建计算图并通过拓扑排序进行反向传播。

参考：https://github.com/karpathy/micrograd
"""

import math


class Value:
    """计算图节点，存储一个标量值及其梯度。

    每个操作都会创建新的Value节点，并通过 _prev 和 _op 维护
    与前驱节点的连接，从而构成有向无环图（DAG）。
    """

    def __init__(self, data, _children=(), _op='', label=''):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # ── 基本运算 ─────────────────────────────────────────────────

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only int/float powers"
        out = Value(self.data ** other, (self,), f'**{other}')

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad
        out._backward = _backward
        return out

    # ── 激活函数 ─────────────────────────────────────────────────

    def exp(self):
        x = self.data
        out = Value(math.exp(x), (self,), 'exp')

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def log(self):
        x = self.data
        out = Value(math.log(x), (self,), 'log')

        def _backward():
            self.grad += (1.0 / x) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, (self,), 'tanh')

        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0 else 0, (self,), 'ReLU')

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out

    def sigmoid(self):
        x = self.data
        s = 1.0 / (1.0 + math.exp(-x))
        out = Value(s, (self,), 'sigmoid')

        def _backward():
            self.grad += s * (1 - s) * out.grad
        out._backward = _backward
        return out

    # ── 反向传播 ────────────────────────────────────────────────

    def backward(self):
        """对整个计算图执行反向传播，填充所有节点的 grad。

        通过拓扑排序确定计算顺序，从当前节点开始，
        梯度为1.0，沿计算图逆向传播。
        """
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


# ── 辅助工具 ─────────────────────────────────────────────────────

class Tensor:
    """将多个Value组合成矩阵，支持矩阵乘法和基本操作。

    这是一个教学用的简单实现：矩阵是Value的嵌套列表。
    仅用于理解自动微分在矩阵层面的工作原理。
    """

    def __init__(self, data):
        if isinstance(data, (list, tuple)):
            self.data = [[Value(v) if not isinstance(v, Value) else v
                          for v in row] for row in data]
        self.shape = (len(self.data), len(self.data[0]) if self.data else 0)

    @classmethod
    def zeros(cls, rows, cols):
        return cls([[0.0] * cols for _ in range(rows)])

    @classmethod
    def randn(cls, rows, cols):
        import random
        return cls([[random.gauss(0, 1) for _ in range(cols)]
                     for _ in range(rows)])

    def __matmul__(self, other):
        """矩阵乘法 A @ B, A: (m,n), B: (n,p) -> (m,p)"""
        m, n = self.shape
        n2, p = other.shape
        assert n == n2, f"shape mismatch: ({m},{n}) @ ({n2},{p})"
        result = [[Value(0.0) for _ in range(p)] for _ in range(m)]
        for i in range(m):
            for j in range(p):
                s = Value(0.0)
                for k in range(n):
                    s = s + self.data[i][k] * other.data[k][j]
                result[i][j] = s
        return Tensor(result)

    def __repr__(self):
        return f"Tensor(shape={self.shape})"

    def backward(self):
        for row in self.data:
            for v in row:
                v.grad = 0.0
        for row in self.data:
            for v in row:
                v.backward()
