"""Real-time evolution with split-step Fourier methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.fft
from numpy.typing import ArrayLike, NDArray

from qfsplitstep.grid import Grid
from qfsplitstep.hamiltonian import Hamiltonian

__all__ = ["Evolution", "absorbing_layer", "evolve"]

# Fractions of the time step of each Strang step. Order 4 is Yoshida's triple jump.
_JUMP = 1 / (2 - 2 ** (1 / 3))
_COMPOSITIONS = {2: (1.0,), 4: (_JUMP, 1 - 2 * _JUMP, _JUMP)}


@dataclass(frozen=True)
class Evolution:
    """States saved by :func:`evolve`.

    Attributes
    ----------
    times
        Time of each saved state.
    states
        Saved states, with the time along the first axis.
    """

    times: NDArray[np.float64]
    states: NDArray[np.complex128]

    @property
    def final(self) -> NDArray[np.complex128]:
        """State at the last time."""
        state: NDArray[np.complex128] = self.states[-1]
        return state

    @property
    def density(self) -> NDArray[np.float64]:
        """Probability density of each saved state."""
        return np.abs(self.states) ** 2


def evolve(
    hamiltonian: Hamiltonian,
    psi: ArrayLike,
    dt: float,
    steps: int,
    *,
    order: int = 2,
    save_every: int | None = None,
    absorber: ArrayLike | None = None,
    start: float = 0.0,
) -> Evolution:
    r"""Evolve a state in real time.

    Each step applies half of the potential, the whole kinetic term in Fourier
    space and the other half of the potential (Strang splitting). The norm is
    conserved to rounding error for any ``dt``.

    Parameters
    ----------
    hamiltonian
        System to evolve.
    psi
        Initial state. It is not normalised.
    dt
        Time step. A negative value evolves backwards.
    steps
        Number of steps.
    order
        2 for Strang splitting, 4 for its fourth-order composition, which costs
        three times as much per step.
    save_every
        Save one state every this many steps, plus the initial one. By default
        only the initial and final states are saved.
    absorber
        Absorption rate :math:`W \ge 0` in energy units, which adds
        :math:`-iW` to the Hamiltonian. See :func:`absorbing_layer`.
    start
        Initial time, for time-dependent potentials.
    """
    if order not in _COMPOSITIONS:
        raise ValueError(f"order must be 2 or 4, got {order}")
    if not np.isfinite(dt) or dt == 0:
        raise ValueError(f"dt must be finite and not zero, got {dt}")
    if steps < 1:
        raise ValueError(f"steps must be 1 or more, got {steps}")
    interval = steps if save_every is None else save_every
    if interval < 1 or steps % interval:
        raise ValueError(f"save_every must divide the number of steps, got {interval} and {steps}")

    grid, hbar = hamiltonian.grid, hamiltonian.hbar
    state = grid.check(psi)
    damping = None
    if absorber is not None:
        rate = np.asarray(absorber, dtype=np.float64)
        if rate.shape != grid.shape or not np.all(rate >= 0):
            raise ValueError("the absorber must have the shape of the grid and no negative values")
        if dt < 0:
            raise ValueError("an absorber cannot be used backwards in time")
        damping = np.exp(-rate * dt / (2 * hbar))

    fractions = _COMPOSITIONS[order]
    drift = {c: np.exp(-1j * hamiltonian.kinetic * c * dt / hbar) for c in set(fractions)}
    static = not hamiltonian.time_dependent
    kick = {
        c: np.exp(-0.5j * hamiltonian.potential() * c * dt / hbar) for c in set(fractions) if static
    }

    def half_kick(state: NDArray[np.complex128], c: float, t: float) -> None:
        if static:
            state *= kick[c]
        else:
            state *= np.exp(-0.5j * hamiltonian.potential(t) * c * dt / hbar)
        if hamiltonian.interaction:
            # |psi|^2 does not change during this substep, so the phase is exact.
            phase = 0.5 * hamiltonian.interaction * c * dt / hbar
            state *= np.exp(-1j * phase * np.abs(state) ** 2)

    saved = steps // interval + 1
    times = start + dt * interval * np.arange(saved)
    states = np.empty((saved, *grid.shape), dtype=np.complex128)
    states[0] = state
    for step in range(steps):
        t = start + step * dt
        if damping is not None:
            state *= damping
        for c in fractions:
            half_kick(state, c, t)
            state = scipy.fft.fftn(state, overwrite_x=True)
            state *= drift[c]
            state = scipy.fft.ifftn(state, overwrite_x=True)
            t += c * dt
            half_kick(state, c, t)
        if damping is not None:
            state *= damping
        if (step + 1) % interval == 0:
            states[(step + 1) // interval] = state
    return Evolution(times, states)


def absorbing_layer(
    grid: Grid,
    width: float,
    strength: float,
    *,
    axes: tuple[int, ...] | None = None,
) -> NDArray[np.float64]:
    """Absorption rate that grows as a cube from zero towards the edges.

    The grid is periodic, so a packet that leaves through one side comes back
    through the other. This layer removes it first.

    Parameters
    ----------
    grid
        Grid of the simulation.
    width
        Thickness of the layer at each end of an axis.
    strength
        Rate at the edge, in energy units. A good start is the kinetic energy
        of the packet. Too small a value lets part of it through, and too large
        a value reflects it.
    axes
        Axes with a layer. All of them by default.
    """
    chosen = tuple(range(grid.ndim)) if axes is None else axes
    if any(not 0 <= axis < grid.ndim for axis in chosen):
        raise ValueError(f"axes must be between 0 and {grid.ndim - 1}, got {axes}")
    if any(not 0 < width <= grid.lengths[axis] / 2 for axis in chosen):
        raise ValueError(f"width must be positive and at most half of the box, got {width}")
    if not (np.isfinite(strength) and strength >= 0):
        raise ValueError(f"strength must be finite and not negative, got {strength}")
    rate = np.zeros(grid.shape)
    for axis in chosen:
        depth = np.abs(grid.coordinates[axis]) - (grid.lengths[axis] / 2 - width)
        rate = rate + strength * np.clip(depth / width, 0, None) ** 3
    return rate
