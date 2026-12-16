
import numpy as np


class Tensor:
    def __init__(self, data, requires_grad=False):
        self.data = np.array(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None

        # The Function that created this Tensor
        self.creator = None

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    def __repr__(self):
        return (
            f"Tensor(data={self.data}, "
            f"requires_grad={self.requires_grad})"
        )

    # Arithmetic operations are delegated to ops.py

    def __add__(self, other):
        from .ops import Add
        return Add()(self, other)

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        from .ops import Sub
        return Sub()(self, other)

    def __rsub__(self, other):
        from .ops import Sub
        return Sub()(other, self)

    def __mul__(self, other):
        from .ops import Mul
        return Mul()(self, other)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        from .ops import Div
        return Div()(self, other)

    def __rtruediv__(self, other):
        from .ops import Div
        return Div()(other, self)

    def __pow__(self, power):
        from .ops import Pow
        return Pow()(self, power)

    def __neg__(self):
        from .ops import Neg
        return Neg()(self)

    def backward(
        self,
        grad=None,
        retain_graph=False,
        create_graph=False
    ):
        from .backward import backward

        backward(
            self,
            grad=grad,
            retain_graph=retain_graph,
            create_graph=create_graph
        )
