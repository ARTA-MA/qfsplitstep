"""Initial states."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from qfsplitstep.grid import Grid

__all__ = ["gaussian_packet"]


def gaussian_packet(
    grid: Grid,
    *,
    center: float | Sequence[float] = 0.0,
    width: float | Sequence[float] = 1.0,
    wavevector: float | Sequence[float] = 0.0,
) -> NDArray[np.complex128]:
    """Normalised Gaussian wave packet.

    A single number applies to every axis.

    Parameters
    ----------
    grid
        Grid of the state.
    center
        Mean position.
    width
        Standard deviation of the position, so the density goes as
        ``exp(-(x - center)**2 / (2 * width**2))``.
    wavevector
        Mean wavevector. The mean velocity is ``hbar * wavevector / mass``.
    """

    def per_axis(name: str, value: float | Sequence[float]) -> NDArray[np.float64]:
        values = np.asarray(value, dtype=np.float64)
        if values.ndim > 1 or (values.ndim == 1 and len(values) != grid.ndim):
            raise ValueError(f"{name} needs one value, or {grid.ndim}, got {value}")
        return np.broadcast_to(values, (grid.ndim,))

    centers = per_axis("center", center)
    widths = per_axis("width", width)
    wavevectors = per_axis("wavevector", wavevector)
    if not np.all(widths > 0):
        raise ValueError(f"width must be positive, got {width}")
    psi = np.ones(grid.shape, dtype=np.complex128)
    for x, x0, sigma, k in zip(grid.coordinates, centers, widths, wavevectors, strict=True):
        psi = psi * np.exp(-((x - x0) ** 2) / (4 * sigma**2) + 1j * k * x)
    return grid.normalize(psi)
