
import numpy as np

from .function import Function


def unbroadcast(grad, original_shape):
    """Reduce a broadcasted gradient to the original shape."""

    while grad.ndim > len(original_shape):
        grad = grad.sum(axis=0)

    for axis in reversed(range(len(original_shape))):
        if original_shape[axis] == 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad


class Add(Function):

    def forward(self, a, b):
        return a + b

    def backward(self, grad_output):
        a, b = self.inputs

        grad_a = unbroadcast(grad_output, a.shape)
        grad_b = unbroadcast(grad_output, b.shape)

        return grad_a, grad_b


class Sub(Function):

    def forward(self, a, b):
        return a - b

    def backward(self, grad_output):
        a, b = self.inputs

        grad_a = unbroadcast(grad_output, a.shape)
        grad_b = unbroadcast(-grad_output, b.shape)

        return grad_a, grad_b


class Mul(Function):

    def forward(self, a, b):
        return a * b

    def backward(self, grad_output):
        a, b = self.inputs

        grad_a = unbroadcast(
            grad_output * b.data,
            a.shape
        )

        grad_b = unbroadcast(
            grad_output * a.data,
            b.shape
        )

        return grad_a, grad_b


class Div(Function):

    def forward(self, a, b):
        return a / b

    def backward(self, grad_output):
        a, b = self.inputs

        grad_a = unbroadcast(
            grad_output / b.data,
            a.shape
        )

        grad_b = unbroadcast(
            -grad_output * a.data / (b.data ** 2),
            b.shape
        )

        return grad_a, grad_b


class Pow(Function):

    def forward(self, a, b):
        return a ** b

    def backward(self, grad_output):
        a, b = self.inputs

        grad_a = grad_b = None

        if a.requires_grad:
            grad_a = unbroadcast(
                grad_output * b.data * (a.data ** (b.data - 1)),
                a.shape
            )

        if b.requires_grad:
            grad_b = unbroadcast(
                grad_output * self.output_ref().data * np.log(a.data),
                b.shape
            )

        return grad_a, grad_b


class Neg(Function):

    def forward(self, a):
        return -a

    def backward(self, grad_output):
        return (-grad_output,)
