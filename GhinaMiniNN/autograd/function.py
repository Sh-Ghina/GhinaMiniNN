
import weakref
import numpy as np

from .tensor import Tensor


class Function:

    def __init__(self):
        self.inputs = ()
        self.output_ref = None

    def forward(self, *inputs):
        raise NotImplementedError

    def backward(self, grad_output):
        raise NotImplementedError

    def __call__(self, *inputs):

        # Convert regular numbers into Tensors
        inputs = tuple(
            x if isinstance(x, Tensor) else Tensor(x)
            for x in inputs
        )

        # Extract NumPy arrays
        input_data = tuple(x.data for x in inputs)

        # Perform forward computation
        output_data = self.forward(*input_data)

        requires_grad = any(
            x.requires_grad for x in inputs
        )

        output = Tensor(
            output_data,
            requires_grad=requires_grad
        )

        # Connect output to its creator
        if requires_grad:
            self.inputs = inputs
            self.output_ref = weakref.ref(output)
            output.creator = self

        return output
