
from ..autograd.tensor import Tensor


class Parameter(Tensor):
    """
    A Tensor that represents a trainable parameter
    such as weights or biases.
    """

    def __init__(self, data, requires_grad=True):
        if isinstance(data, Tensor):
            data = data.data

        super().__init__(
            data=data,
            requires_grad=requires_grad
        )

    def __repr__(self):
        return (
            f"Parameter(data={self.data}, "
            f"requires_grad={self.requires_grad})"
        )


class Module:
    """
    Base class for all neural network layers and models.
    """

    def __init__(self):
        # Registered trainable parameters
        object.__setattr__(self, "_params", {})

        # Registered child modules
        object.__setattr__(self, "_modules", {})

        # Training mode
        object.__setattr__(self, "training", True)

    def __setattr__(self, name, value):
        """
        Automatically register Parameters and child Modules.
        """

        if name in ("_params", "_modules", "training"):
            object.__setattr__(self, name, value)
            return

        if hasattr(self, "_params"):
            # Remove an old registration if the attribute is replaced
            self._params.pop(name, None)
            self._modules.pop(name, None)

            if isinstance(value, Parameter):
                self._params[name] = value

            elif isinstance(value, Module):
                self._modules[name] = value

        object.__setattr__(self, name, value)

    def forward(self, *inputs):
        """
        Must be implemented by subclasses.
        """
        raise NotImplementedError(
            "Each Module subclass must implement forward()."
        )

    def __call__(self, *inputs):
        """
        Calling a Module executes its forward method.
        """
        return self.forward(*inputs)

    def parameters(self, recurse=True):
        """
        Return all registered Parameters.

        If recurse=True, include parameters from child modules.
        """

        for parameter in self._params.values():
            yield parameter

        if recurse:
            for module in self._modules.values():
                yield from module.parameters(recurse=True)

    def named_parameters(self, prefix="", recurse=True):
        """
        Return parameter names and values.
        """

        for name, parameter in self._params.items():
            full_name = (
                f"{prefix}.{name}" if prefix else name
            )
            yield full_name, parameter

        if recurse:
            for name, module in self._modules.items():
                child_prefix = (
                    f"{prefix}.{name}" if prefix else name
                )

                yield from module.named_parameters(
                    prefix=child_prefix,
                    recurse=True
                )

    def train(self, mode=True):
        """
        Set this module and all child modules to training mode.
        """

        if not isinstance(mode, bool):
            raise ValueError("mode must be a boolean.")

        self.training = mode

        for module in self._modules.values():
            module.train(mode)

        return self

    def eval(self):
        """
        Set this module and all child modules to evaluation mode.
        """
        return self.train(False)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"parameters={len(list(self.parameters()))}, "
            f"training={self.training})"
        )
