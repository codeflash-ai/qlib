# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""
This module is not a necessary part of Qlib.
They are just some tools for convenience
It is should not imported into the core part of qlib
"""
import torch
import numpy as np
import pandas as pd


def data_to_tensor(data, device="cpu", raise_error=False):
    # Fast path for torch.Tensor: avoid unnecessary to/cpu() calls if already on correct device
    if isinstance(data, torch.Tensor):
        if data.device.type == device or (
            device == "cpu" and data.device.type == "cpu"
        ):  # Already on device
            return data
        return data.to(device)
    # Fast path for ndarray/DataFrame/Series, avoid recursive/redundant calls
    if isinstance(data, pd.DataFrame) or isinstance(data, pd.Series):
        tensor = torch.from_numpy(data.values).float()
        if device != "cpu":
            return tensor.to(device)
        return tensor
    elif isinstance(data, np.ndarray):
        tensor = torch.from_numpy(data).float()
        if device != "cpu":
            return tensor.to(device)
        return tensor
    elif isinstance(data, (tuple, list)):
        # Use list comprehension (as in original), but avoid recursion for empty containers
        if not data:
            return []
        # Preallocate list to avoid repeated allocations
        return [data_to_tensor(i, device) for i in data]
    elif isinstance(data, dict):
        if not data:
            return {}
        # Use dictionary comprehension as in original
        return {k: data_to_tensor(v, device) for k, v in data.items()}
    else:
        if raise_error:
            raise ValueError(f"Unsupported data type: {type(data)}.")
        return data
