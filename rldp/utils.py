from collections import deque

import torch
from torch import nn


def get_output_shape(module: nn.Module, input_shape: tuple) -> tuple:
    """
    Calculates the output shape of a PyTorch module given an input shape.

    Args:
        module (nn.Module): a PyTorch module
        input_shape (tuple): A tuple representing the input shape, e.g., (batch_size, channels, height, width)

    Returns:
        tuple: The output shape of the module.
    """
    dummy_input = torch.zeros(size=input_shape)
    with torch.inference_mode():
        output = module(dummy_input)
    return tuple(output.shape)


def get_device_from_parameters(module: nn.Module) -> torch.device:
    """Get a module's device by checking one of its parameters.

    Note: assumes that all parameters have the same device
    """
    return next(iter(module.parameters())).device


def get_dtype_from_parameters(module: nn.Module) -> torch.dtype:
    """Get a module's parameter dtype by checking one of its parameters.

    Note: assumes that all parameters have the same dtype.
    """
    return next(iter(module.parameters())).dtype


def populate_queues(
    queues: dict[str, deque],
    batch: dict[str, torch.Tensor],
    exclude_keys: list[str] | None = None,
):
    if exclude_keys is None:
        exclude_keys = []
    for key in batch:
        # Ignore keys not in the queues already (leaving the responsibility to the caller to make sure the
        # queues have the keys they want).
        if key not in queues or key in exclude_keys:
            continue
        if len(queues[key]) != queues[key].maxlen:
            # initialize by copying the first observation several times until the queue is full
            while len(queues[key]) != queues[key].maxlen:
                queues[key].append(batch[key])
        else:
            # add latest observation to the queue
            queues[key].append(batch[key])
    return queues


def make_delta_timestamps(
    delta_indices_map: dict[str, list],
    fps: int,
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' map.

    Args:
        delta_indices_map (dict[str, list]): A dictionary of delta_indices, e.g.:
            {
                "observation.state": [-1, 0]
                "action": [0, 1, 2]
            }
        fps (int): The fps of the dataset.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    delta_timestamps = {}
    for key, delta_indices in delta_indices_map.items():
        delta_timestamps[key] = [i / fps for i in delta_indices]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps
