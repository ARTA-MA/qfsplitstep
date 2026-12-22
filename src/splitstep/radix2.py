"""Radix-2 Cooley-Tukey FFT, written to be read.

The solvers use :mod:`scipy.fft`, which is much faster and takes any length.
These two functions show how the algorithm works, and the tests use them as an
independent check of the transform.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["fft_iterative", "fft_recursive"]


def _check(x: ArrayLike) -> NDArray[np.complex128]:
    signal = np.array(x, dtype=np.complex128)
    if signal.ndim != 1:
        raise ValueError(f"the signal must have one dimension, got {signal.ndim}")
    n = len(signal)
    if n == 0 or n & (n - 1):
        raise ValueError(f"the length must be a power of 2, got {n}")
    return signal


def _twiddles(n: int, inverse: bool) -> NDArray[np.complex128]:
    # One exponential per factor. Multiplying by the first root again and again
    # is the textbook form, but its rounding error grows with n.
    sign = 1 if inverse else -1
    return np.exp(sign * 2j * np.pi * np.arange(n // 2) / n)


def fft_recursive(x: ArrayLike, inverse: bool = False) -> NDArray[np.complex128]:
    """Transform by splitting the signal into even and odd samples.

    Follows the conventions of :func:`numpy.fft.fft` and, with
    ``inverse=True``, of :func:`numpy.fft.ifft`.
    """
    signal = _check(x)

    def transform(signal: NDArray[np.complex128]) -> NDArray[np.complex128]:
        n = len(signal)
        if n == 1:
            return signal
        even = transform(signal[::2])
        odd = _twiddles(n, inverse) * transform(signal[1::2])
        return np.concatenate([even + odd, even - odd])

    result = transform(signal)
    return result / len(signal) if inverse else result


def fft_iterative(x: ArrayLike, inverse: bool = False) -> NDArray[np.complex128]:
    """Transform with a bit-reversal permutation followed by butterflies.

    Follows the conventions of :func:`numpy.fft.fft` and, with
    ``inverse=True``, of :func:`numpy.fft.ifft`.
    """
    signal = _check(x)
    n = len(signal)

    reversed_index = np.zeros(1, dtype=np.intp)
    while len(reversed_index) < n:
        reversed_index = np.concatenate([2 * reversed_index, 2 * reversed_index + 1])
    signal = signal[reversed_index]

    size = 2
    while size <= n:
        blocks = signal.reshape(-1, size)
        even = blocks[:, : size // 2].copy()
        odd = _twiddles(size, inverse) * blocks[:, size // 2 :]
        blocks[:, : size // 2] = even + odd
        blocks[:, size // 2 :] = even - odd
        size *= 2
    return signal / n if inverse else signal
