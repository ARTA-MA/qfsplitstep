"""Periodic Cartesian grids and their Fourier space."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["Grid"]


class Grid:
    """Uniform periodic grid in one, two or three dimensions.

    Along each axis the points run from ``-length / 2`` to
    ``length / 2 - spacing``, so the origin is a grid point when the number of
    points is even.

    Parameters
    ----------
    points
        Number of points. One integer per axis, or a single integer in 1D.
    length
        Size of the box. One value per axis, or a single value for all of them.

    Examples
    --------
    >>> grid = Grid(256, 20.0)
    >>> grid.shape, grid.spacing
    ((256,), (0.078125,))
    >>> Grid((128, 64), (20.0, 10.0)).ndim
    2
    """

    def __init__(self, points: int | Sequence[int], length: float | Sequence[float]) -> None:
        shape = (points,) if isinstance(points, (int, np.integer)) else tuple(points)
        lengths = (
            (float(length),) * len(shape)
            if isinstance(length, (int, float, np.number))
            else tuple(float(value) for value in length)
        )
        if not 1 <= len(shape) <= 3:
            raise ValueError(f"a grid has 1, 2 or 3 axes, got {len(shape)}")
        if len(lengths) != len(shape):
            raise ValueError(f"got {len(shape)} axes and {len(lengths)} lengths")
        if any(n != int(n) or n < 2 for n in shape):
            raise ValueError(f"each axis needs an integer number of points, 2 or more, got {shape}")
        if not all(np.isfinite(value) and value > 0 for value in lengths):
            raise ValueError(f"lengths must be finite and positive, got {lengths}")
        self.shape: tuple[int, ...] = tuple(int(n) for n in shape)
        self.lengths: tuple[float, ...] = lengths

    def __repr__(self) -> str:
        return f"Grid(points={self.shape}, length={self.lengths})"

    @property
    def ndim(self) -> int:
        """Number of axes."""
        return len(self.shape)

    @property
    def size(self) -> int:
        """Total number of points."""
        return int(np.prod(self.shape))

    @property
    def spacing(self) -> tuple[float, ...]:
        """Distance between neighbouring points along each axis."""
        return tuple(length / n for n, length in zip(self.shape, self.lengths, strict=True))

    @property
    def cell_volume(self) -> float:
        """Volume of one grid cell, the weight of each point in an integral."""
        return float(np.prod(self.spacing))

    @cached_property
    def coordinates(self) -> tuple[NDArray[np.float64], ...]:
        """Position along each axis, shaped to broadcast against a state."""
        axes = [
            (np.arange(n) - n // 2) * step for n, step in zip(self.shape, self.spacing, strict=True)
        ]
        return tuple(np.meshgrid(*axes, indexing="ij", sparse=True))

    @cached_property
    def wavenumbers(self) -> tuple[NDArray[np.float64], ...]:
        """Angular wavenumber along each axis, in the order the FFT uses."""
        axes = [
            2 * np.pi * np.fft.fftfreq(n, d=step)
            for n, step in zip(self.shape, self.spacing, strict=True)
        ]
        return tuple(np.meshgrid(*axes, indexing="ij", sparse=True))

    @cached_property
    def k_squared(self) -> NDArray[np.float64]:
        """Squared modulus of the wavevector at each point of Fourier space."""
        total = np.zeros(self.shape)
        for k in self.wavenumbers:
            total += k**2
        return total

    def integrate(self, values: ArrayLike) -> float:
        """Integral of a real function sampled on the grid.

        ``grid.integrate(abs(psi) ** 2 * x)`` is the mean position of a
        normalised state, and ``grid.integrate(abs(psi) ** 2 * (x > 0))`` the
        probability of finding the particle at positive ``x``.
        """
        return float(np.sum(np.broadcast_to(np.asarray(values), self.shape)) * self.cell_volume)

    def norm(self, psi: ArrayLike) -> float:
        """Square root of the integral of ``|psi|**2``."""
        return float(np.sqrt(self.integrate(np.abs(np.asarray(psi)) ** 2)))

    def normalize(self, psi: ArrayLike) -> NDArray[np.complex128]:
        """Return ``psi`` scaled to unit norm."""
        state = self.check(psi)
        norm = self.norm(state)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f"cannot normalise a state of norm {norm}")
        return state / norm

    def check(self, psi: ArrayLike) -> NDArray[np.complex128]:
        """Return a complex copy of ``psi`` after checking its shape."""
        state = np.array(psi, dtype=np.complex128)
        if state.shape != self.shape:
            raise ValueError(f"the state has shape {state.shape} and the grid {self.shape}")
        return state
