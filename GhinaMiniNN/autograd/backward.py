
import numpy as np


def backward(
    output,
    grad=None,
    retain_graph=False,
    create_graph=False
):
    if not output.requires_grad:
        raise RuntimeError(
            "This Tensor does not require gradients."
        )

    if create_graph:
        raise NotImplementedError(
            "create_graph=True is not supported yet."
        )

    # Initialize the output gradient
    if grad is None:
        if output.data.size != 1:
            raise RuntimeError(
                "backward() requires an explicit gradient "
                "for non-scalar Tensors."
            )

        grad = np.ones_like(output.data)

    else:
        grad = np.asarray(grad, dtype=np.float64)

        if grad.shape != output.shape:
            raise ValueError(
                "Gradient shape must match Tensor shape."
            )

    # Build the computational graph in topological order
    topo = []
    visited = set()

    def build_topology(tensor):
        if tensor in visited:
            return

        visited.add(tensor)

        if tensor.creator is not None:
            for input_tensor in tensor.creator.inputs:
                build_topology(input_tensor)

        topo.append(tensor)

    build_topology(output)

    # Local gradients for this backward pass.
    # This avoids using old intermediate gradients
    # when calculating the current backward pass.
    gradients = {output: grad}

    for tensor in reversed(topo):

        current_grad = gradients.get(tensor)

        if current_grad is None:
            continue

        # Accumulate gradients on Tensors
        if tensor.requires_grad:
            if tensor.grad is None:
                tensor.grad = current_grad.copy()
            else:
                tensor.grad += current_grad

        # Leaf Tensor: no creator, nothing to propagate through
        if tensor.creator is None:
            continue

        creator = tensor.creator

        input_grads = creator.backward(current_grad)

        for input_tensor, input_grad in zip(
            creator.inputs,
            input_grads
        ):

            if not input_tensor.requires_grad:
                continue

            if input_grad is None:
                continue

            if input_tensor in gradients:
                gradients[input_tensor] += input_grad
            else:
                gradients[input_tensor] = input_grad.copy()

    # Release the graph when it is no longer needed
    if not retain_graph:
        for tensor in topo:
            if tensor.creator is not None:
                tensor.creator.inputs = ()
                tensor.creator.output_ref = None
                tensor.creator = None
