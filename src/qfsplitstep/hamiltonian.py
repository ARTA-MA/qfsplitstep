"""The Hamiltonian of one particle, or of a condensate, on a grid."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.fft
from numpy.typing import ArrayLike, NDArray

from qfsplitstep.grid import Grid

__all__ = ["Hamiltonian"]


class Hamiltonian:
    r"""Kinetic energy, external potential and contact interaction.

    .. math::

        H = -\frac{\hbar^2}{2m}\nabla^2 + V(\mathbf r, t) + g\,|\psi|^2

    With ``interaction=0`` this is the linear Schrödinger equation. Any other
    value of ``g`` gives the Gross-Pitaevskii equation, with ``psi`` normalised
    to one.

    Parameters
    ----------
    grid
        Grid on which the states live.
    potential
        A number, an array with the shape of the grid, or a function of the
        coordinates: ``lambda x: x**2 / 2`` in 1D, ``lambda x, y: ...`` in 2D.
        With ``time_dependent=True`` the function takes the time as its last
        argument.
    mass, hbar
        Units. The defaults give natural units.
    interaction
        Strength ``g`` of the contact interaction.
    time_dependent
        Whether the potential depends on time.
    """

    def __init__(
        self,
        grid: Grid,
        potential: ArrayLike | Callable[..., Any] = 0.0,
        *,
        mass: float = 1.0,
        hbar: float = 1.0,
        interaction: float = 0.0,
        time_dependent: bool = False,
    ) -> None:
        for name, value in (("mass", mass), ("hbar", hbar)):
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if not np.isfinite(interaction):
            raise ValueError(f"interaction must be finite, got {interaction}")
        if time_dependent and not callable(potential):
            raise TypeError("a time-dependent potential must be a function")
        self.grid = grid
        self.mass = float(mass)
        self.hbar = float(hbar)
        self.interaction = float(interaction)
        self.time_dependent = time_dependent
        self.kinetic: NDArray[np.float64] = self.hbar**2 * grid.k_squared / (2 * self.mass)
        self._potential = potential
        self._static = None if time_dependent else self._sample(0.0)

    def _sample(self, t: float) -> NDArray[np.float64]:
        values: Any = self._potential
        if callable(values):
            coordinates = self.grid.coordinates
            values = values(*coordinates, t) if self.time_dependent else values(*coordinates)
        values = np.asarray(values)
        if np.iscomplexobj(values):
            raise TypeError("the potential must be real; use an absorber to remove probability")
        try:
            sampled = np.array(np.broadcast_to(values, self.grid.shape), dtype=np.float64)
        except ValueError:
            raise ValueError(
                f"the potential has shape {values.shape} and the grid {self.grid.shape}"
            ) from None
        if not np.all(np.isfinite(sampled)):
            raise ValueError("the potential is not finite at every grid point")
        return sampled

    def potential(self, t: float = 0.0) -> NDArray[np.float64]:
        """External potential on the grid at time ``t``."""
        return self._sample(t) if self._static is None else self._static

    def apply(self, psi: ArrayLike, t: float = 0.0) -> NDArray[np.complex128]:
        """Return ``H psi``. The state must be normalised if there is interaction."""
        state = self.grid.check(psi)
        result: NDArray[np.complex128] = scipy.fft.ifftn(self.kinetic * scipy.fft.fftn(state))
        result += self.potential(t) * state
        if self.interaction:
            result += self.interaction * np.abs(state) ** 2 * state
        return result

    def energy(self, psi: ArrayLike, t: float = 0.0) -> float:
        """Energy per particle of ``psi``, which is normalised first."""
        state = self.grid.normalize(psi)
        density = np.abs(state) ** 2
        spectrum = np.abs(scipy.fft.fftn(state)) ** 2
        kinetic = float(np.sum(self.kinetic * spectrum)) * self.grid.cell_volume / self.grid.size
        return kinetic + self.grid.integrate(
            density * (self.potential(t) + 0.5 * self.interaction * density)
        )
