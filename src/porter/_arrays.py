from __future__ import annotations

from typing import Any

import numpy as np


def as_numpy(value: Any) -> np.ndarray:
    """Convert NumPy-compatible or Torch-like arrays without importing Torch.

    CUDA and ``requires_grad`` tensors cannot be passed directly to
    ``np.asarray``.  Duck-typing keeps Torch optional while making the Adapter
    boundary practical for common mapper outputs.
    """

    detached = getattr(value, "detach", None)
    if callable(detached):
        value = detached()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy_method = getattr(value, "numpy", None)
    if callable(numpy_method):
        value = numpy_method()
    return np.asarray(value)


__all__ = ["as_numpy"]
