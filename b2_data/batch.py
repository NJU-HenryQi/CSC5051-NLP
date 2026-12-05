"""CPU batch construction for next-token prediction."""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import numpy as np
import torch

Tokens = Union[np.ndarray, torch.Tensor, Sequence[int]]
Starts = Union[np.ndarray, torch.Tensor, Sequence[int]]


def get_batch(
    tokens: Tokens,
    starts: Starts,
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a next-token batch from a flat token array.

    For every start ``s``, the result contains::

        x[i] = tokens[s : s + seq_len]
        y[i] = tokens[s + 1 : s + 1 + seq_len]

    Parameters
    ----------
    tokens:
        1-D token ids, typically loaded from ``train.npy`` / ``val.npy``.
    starts:
        1-D sequence of zero-based sample start offsets.
    seq_len:
        Number of tokens per sample.

    Returns
    -------
    (x, y):
        Two CPU ``torch.long`` tensors of shape ``(len(starts), seq_len)``.

    Raises
    ------
    ValueError
        If inputs are not one-dimensional, ``seq_len`` is not positive, a
        start is negative, or a window would run past the end of ``tokens``.
    TypeError
        If ``tokens``/``starts`` do not contain integers.
    """
    if isinstance(seq_len, bool):
        raise TypeError("seq_len must be an integer, not bool")
    try:
        seq_len = int(seq_len.__index__())
    except (AttributeError, TypeError):
        raise TypeError("seq_len must be an integer") from None
    if seq_len <= 0:
        raise ValueError("seq_len must be a positive integer")

    if isinstance(tokens, torch.Tensor):
        token_array = tokens.detach().cpu().numpy()
    else:
        token_array = np.asarray(tokens)
    if token_array.ndim != 1:
        raise ValueError(f"tokens must be 1-D, got shape {token_array.shape}")
    if not np.issubdtype(token_array.dtype, np.integer):
        raise TypeError(f"tokens must have an integer dtype, got {token_array.dtype}")

    if isinstance(starts, torch.Tensor):
        starts_array = starts.detach().cpu().numpy()
    else:
        starts_array = np.asarray(starts)
    if starts_array.ndim != 1:
        raise ValueError(f"starts must be 1-D, got shape {starts_array.shape}")

    batch_size = starts_array.size
    if batch_size == 0:
        return (
            torch.empty((0, seq_len), dtype=torch.long),
            torch.empty((0, seq_len), dtype=torch.long),
        )

    if not np.issubdtype(starts_array.dtype, np.integer):
        raise TypeError(
            f"starts must have an integer dtype, got {starts_array.dtype}"
        )
    starts_array = starts_array.astype(np.int64, copy=False)

    if int(starts_array.min()) < 0:
        raise ValueError("starts must be non-negative")
    last_start = int(starts_array.max())
    max_start = len(token_array) - seq_len - 1
    if last_start > max_start:
        raise ValueError(
            f"start {last_start} is out of range for tokens of length "
            f"{len(token_array)} and seq_len={seq_len} "
            f"(maximum start is {max_start})"
        )

    offsets = np.arange(seq_len + 1, dtype=np.int64)
    indices = starts_array[:, None] + offsets[None, :]
    windows = token_array[indices]  # (batch, seq_len + 1)

    x = torch.from_numpy(np.ascontiguousarray(windows[:, :-1])).to(torch.long)
    y = torch.from_numpy(np.ascontiguousarray(windows[:, 1:])).to(torch.long)
    return x, y
