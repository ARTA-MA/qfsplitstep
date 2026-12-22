"""Ground states and bound states."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.fft
import scipy.sparse.linalg
from numpy.typing import ArrayLike, NDArray

from qfsplitstep.hamiltonian import Hamiltonian

__all__ = ["ConvergenceError", "GroundState", "eigenstates", "ground_state"]

Real = NDArray[np.float64]


class ConvergenceError(RuntimeError):
    """A stationary state did not reach the requested tolerance."""


@dataclass(frozen=True)
class GroundState:
    """Result of :func:`ground_state`.

    Attributes
    ----------
    energy
        Energy per particle.
    chemical_potential
        Eigenvalue of the equation. Equal to ``energy`` without interaction.
    state
        Real and normalised state.
    residual
        Norm of ``H psi - chemical_potential * psi``.
    iterations
        Iterations needed.
    """

    energy: float
    chemical_potential: float
    state: Real
    residual: float
    iterations: int


class _Problem:
    """Real, dimensionless form of the static problem, with a unit vector as state.

    A state ``u`` here has ``sum(u**2) == 1``. Energies are divided by the
    smallest kinetic energy of the box and measured from the potential minimum.
    """

    def __init__(self, hamiltonian: Hamiltonian) -> None:
        if hamiltonian.time_dependent:
            raise ValueError("a time-dependent Hamiltonian has no stationary states")
        grid = hamiltonian.grid
        self.shape = grid.shape
        self.axes = tuple(range(-grid.ndim, 0))
        self.unit = hamiltonian.hbar**2 * (2 * np.pi / max(grid.lengths)) ** 2
        self.unit /= 2 * hamiltonian.mass
        potential = hamiltonian.potential()
        self.offset = float(potential.min())
        self.potential: Real = (potential - self.offset) / self.unit
        # Half of the last axis is enough for the transform of a real array.
        self.kinetic: Real = hamiltonian.kinetic[..., : grid.shape[-1] // 2 + 1] / self.unit
        self.coupling = hamiltonian.interaction / (grid.cell_volume * self.unit)

    def filter(self, factor: Real, u: Real) -> Real:
        """Multiply ``u`` by ``factor`` in Fourier space."""
        spectrum = factor * scipy.fft.rfftn(u, axes=self.axes)
        result: Real = scipy.fft.irfftn(spectrum, s=self.shape, axes=self.axes)
        return result

    def linear(self, u: Real) -> Real:
        """Kinetic and potential terms."""
        return self.filter(self.kinetic, u) + self.potential * u


def _check(tol: float, max_iterations: int) -> None:
    if not 0 < tol < 1:
        raise ValueError(f"tol must be between 0 and 1, got {tol}")
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be 1 or more, got {max_iterations}")


def ground_state(
    hamiltonian: Hamiltonian,
    *,
    guess: ArrayLike | None = None,
    tol: float = 1e-8,
    max_iterations: int = 5000,
) -> GroundState:
    """State of lowest energy, with or without interaction.

    The energy is minimised on the sphere of normalised states with a
    preconditioned conjugate gradient. Unlike evolution in imaginary time, the
    result has no error from a time step.

    Parameters
    ----------
    hamiltonian
        System, with a static potential.
    guess
        Initial state. By default, a smooth one that follows the potential.
    tol
        Residual at which to stop, relative to the energy scale of the state
        (the sum of its kinetic, potential and interaction terms).
    max_iterations
        Iterations before giving up.

    Raises
    ------
    ConvergenceError
        If the residual is above ``tol`` after ``max_iterations``.
    """
    _check(tol, max_iterations)
    problem, grid = _Problem(hamiltonian), hamiltonian.grid
    g, potential, kinetic = problem.coupling, problem.potential, problem.kinetic
    if guess is None:
        # The noise breaks symmetries that would leave the search on a saddle point.
        noise = np.random.default_rng(0).random(grid.shape)
        u = (1 + 0.1 * noise) / (1 + potential / (1 + float(np.median(potential))))
        u = problem.filter(1 / (1 + kinetic) ** 0.5, u)
    else:
        start = grid.normalize(guess)
        if np.linalg.norm(start.imag) > 1e-8 * np.linalg.norm(start):
            raise ValueError("the guess must be real")
        u = start.real
    u = u / np.linalg.norm(u)

    lu = problem.linear(u)
    step = old_gradient = np.zeros_like(u)
    old_product = 0.0
    residual = scale = np.inf
    for iteration in range(max_iterations + 1):
        density = u**2
        gradient = lu + g * density * u
        mu = float(np.vdot(u, gradient))
        gradient -= mu * u
        residual = float(np.linalg.norm(gradient))
        contact = float(np.vdot(density, density))
        linear = float(np.vdot(u, lu))
        scale = 1 + linear + abs(g) * contact
        if residual <= tol * scale:
            volume = float(np.sqrt(grid.cell_volume))
            state = u / volume if u.sum() >= 0 else -u / volume
            return GroundState(
                energy=(linear + 0.5 * g * contact) * problem.unit + problem.offset,
                chemical_potential=mu * problem.unit + problem.offset,
                state=state,
                residual=residual * problem.unit,
                iterations=iteration,
            )

        weight = 1 / np.sqrt(scale + potential + abs(g) * density)
        z = weight * problem.filter(scale / (scale + kinetic), weight * gradient)
        product = float(np.vdot(gradient, z))
        beta = 0.0
        if old_product:
            beta = max((product - float(np.vdot(old_gradient, z))) / old_product, 0.0)
        direction = beta * step - z
        direction -= np.vdot(u, direction) * u
        if np.vdot(direction, gradient) >= 0:
            direction = -z + np.vdot(u, z) * u
        length = float(np.linalg.norm(direction))
        direction /= length
        old_gradient, old_product = gradient, product

        ld = problem.linear(direction)
        angle = _best_angle(
            linear,
            float(np.vdot(direction, lu)),
            float(np.vdot(direction, ld)),
            [0.5 * g * float(np.sum(u ** (4 - j) * direction**j)) for j in range(5)],
        )
        cos, sin = np.cos(angle), np.sin(angle)
        # The next iteration needs this direction with its length, moved along with u.
        step = length * (cos * direction - sin * u)
        u, lu = cos * u + sin * direction, cos * lu + sin * ld
        norm = np.linalg.norm(u)
        u, lu = u / norm, lu / norm
        if iteration % 50 == 49:
            lu = problem.linear(u)  # removes the rounding error of the updates
    raise ConvergenceError(
        f"relative residual {residual / scale:.1e} after {max_iterations} iterations, "
        f"above tol = {tol:.1e}"
    )


def _best_angle(a: float, b: float, c: float, quartic: list[float]) -> float:
    """Minimise the energy of ``cos(t) * u + sin(t) * d`` over ``t``.

    ``a``, ``b`` and ``c`` are the matrix elements of the linear part, and
    ``quartic`` the integrals of the interaction.
    """
    weights = np.array(quartic) * [1, 4, 6, 4, 1]
    powers = np.arange(5)

    def energy(t: Real) -> Real:
        cos, sin = np.cos(t), np.sin(t)
        value: Real = a * cos**2 + 2 * b * sin * cos + c * sin**2
        for j in powers:
            value = value + weights[j] * cos ** (4 - j) * sin**j
        return value

    def derivatives(t: float) -> tuple[float, float]:
        cos, sin = np.cos(t), np.sin(t)
        # With p(cos, sin) homogeneous: d/dt = cos * p_sin - sin * p_cos.
        q = np.array([a, 2 * b, c])
        first = _rotate(q)
        second = _rotate(first)
        first4 = _rotate(weights)
        second4 = _rotate(first4)

        def value(p: Real) -> float:
            n = len(p) - 1
            return float(sum(p[j] * cos ** (n - j) * sin**j for j in range(n + 1)))

        return value(first) + value(first4), value(second) + value(second4)

    slope, curvature = derivatives(0.0)
    angle = -slope / curvature if curvature > 0 else np.inf
    if abs(angle) > 0.3:
        samples = np.linspace(-np.pi / 2, np.pi / 2, 721)
        angle = float(samples[np.argmin(energy(samples))])
    for _ in range(4):
        slope, curvature = derivatives(angle)
        if curvature <= 0:
            break
        angle -= slope / curvature
    return float(angle)


def _rotate(p: Real) -> Real:
    """Differentiate ``sum(p[j] * cos**(n - j) * sin**j)`` in the same basis."""
    n = len(p) - 1
    result = np.zeros(n + 1)
    for j in range(n + 1):
        if j > 0:
            result[j - 1] += j * p[j]
        if j < n:
            result[j + 1] -= (n - j) * p[j]
    return result


def eigenstates(
    hamiltonian: Hamiltonian,
    count: int,
    *,
    tol: float = 1e-7,
    max_iterations: int = 2000,
) -> tuple[Real, Real]:
    """Lowest energies and states of a linear Hamiltonian.

    Uses LOBPCG with a kinetic preconditioner, so the Hamiltonian is only
    applied and never stored. The error of the energies goes as the square of
    ``tol``.

    Parameters
    ----------
    hamiltonian
        System, with a static potential and no interaction.
    count
        Number of states.
    tol
        Residual at which to stop, relative to the highest energy found,
        measured from the minimum of the potential.
    max_iterations
        Iterations before giving up.

    Returns
    -------
    energies
        Energies in increasing order.
    states
        Real and orthonormal states, one per row of the first axis.

    Raises
    ------
    ConvergenceError
        If a residual is above ``tol`` after ``max_iterations``.
    """
    _check(tol, max_iterations)
    if hamiltonian.interaction:
        raise ValueError("eigenstates needs interaction = 0; use ground_state")
    problem, grid = _Problem(hamiltonian), hamiltonian.grid
    # Extra states speed up the convergence of the highest wanted ones.
    block = count + max(2, count // 2)
    if count < 1 or 5 * block > grid.size:
        raise ValueError(f"cannot find {count} states on a grid of {grid.size} points")

    def on_columns(function: object, x: Real) -> Real:
        rows = x.T.reshape(-1, *grid.shape)
        result: Real = function(rows).reshape(len(rows), -1).T  # type: ignore[operator]
        return result

    noise = np.random.default_rng(0).standard_normal((grid.size, block))
    cutoff = float(np.sort(hamiltonian.kinetic, axis=None)[2 * block]) / problem.unit
    x = on_columns(lambda u: problem.filter(1 / (1 + problem.kinetic / cutoff) ** 2, u), noise)

    def smooth(u: Real) -> Real:
        return problem.filter(1 / (problem.kinetic + cutoff), u)

    size = (grid.size, grid.size)
    residual = np.inf
    done = 0
    while done < max_iterations:
        with warnings.catch_warnings():
            # LOBPCG warns when it stops early. The residual is checked below.
            warnings.simplefilter("ignore", UserWarning)
            values, x = scipy.sparse.linalg.lobpcg(
                scipy.sparse.linalg.LinearOperator(
                    size,
                    matvec=lambda v: on_columns(problem.linear, v.reshape(-1, 1)),
                    matmat=lambda v: on_columns(problem.linear, v),
                    dtype=np.float64,
                ),
                x,
                M=scipy.sparse.linalg.LinearOperator(
                    size,
                    matvec=lambda v: on_columns(smooth, v.reshape(-1, 1)),
                    matmat=lambda v: on_columns(smooth, v),
                    dtype=np.float64,
                ),
                tol=1e-14,
                maxiter=min(40, max_iterations - done),
                largest=False,
            )
        done += min(40, max_iterations - done)
        order = np.argsort(values)
        values, x = values[order], x[:, order]
        wanted = x[:, :count]
        errors = on_columns(problem.linear, wanted) - values[:count] * wanted
        residual = float(np.linalg.norm(errors, axis=0).max()) / (1 + float(values[count - 1]))
        if residual <= tol:
            states = wanted.T.reshape(count, *grid.shape) / np.sqrt(grid.cell_volume)
            return values[:count] * problem.unit + problem.offset, states
    raise ConvergenceError(
        f"relative residual {residual:.1e} after {max_iterations} iterations, above tol = {tol:.1e}"
    )
