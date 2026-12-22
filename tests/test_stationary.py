"""Ground states and bound states against solutions known in closed form."""

import numpy as np
import pytest

from qfsplitstep import (
    ConvergenceError,
    Grid,
    Hamiltonian,
    eigenstates,
    evolve,
    gaussian_packet,
    ground_state,
)


def oscillator(*coordinates):
    return sum(x**2 for x in coordinates) / 2


@pytest.mark.parametrize(
    ("points", "length", "expected"),
    [
        (256, 20.0, [0.5, 1.5, 2.5, 3.5, 4.5]),
        ((64, 64), 16.0, [1, 2, 2, 3, 3, 3]),
        ((24, 24, 24), 12.0, [1.5, 2.5, 2.5, 2.5]),
    ],
)
def test_harmonic_oscillator(points, length, expected):
    system = Hamiltonian(Grid(points, length), oscillator)
    energies, _ = eigenstates(system, len(expected))
    np.testing.assert_allclose(energies, expected, atol=1e-9)
    assert ground_state(system).energy == pytest.approx(expected[0], abs=1e-9)


def test_morse_levels_with_other_units():
    # E_n = hbar w (n + 1/2) - (hbar w (n + 1/2))^2 / 4D, with w = a sqrt(2D / m).
    depth, a, mass, hbar = 12.0, 0.7, 1.9, 0.6
    system = Hamiltonian(
        Grid(512, 24.0),
        lambda x: depth * (np.exp(-2 * a * (x + 8)) - 2 * np.exp(-a * (x + 8))),
        mass=mass,
        hbar=hbar,
    )
    quantum = hbar * a * np.sqrt(2 * depth / mass) * (np.arange(5) + 0.5)
    energies, _ = eigenstates(system, 5)
    np.testing.assert_allclose(energies, quantum - quantum**2 / (4 * depth) - depth, atol=1e-8)


def test_electron_in_si_units():
    hbar, mass, charge = 1.054571817e-34, 9.1093837e-31, 1.602176634e-19
    omega = 1e-3 * charge / hbar  # a level spacing of 1 meV
    size = np.sqrt(hbar / (mass * omega))
    system = Hamiltonian(
        Grid(256, 16 * size), lambda x: mass * omega**2 * x**2 / 2, mass=mass, hbar=hbar
    )
    energies, _ = eigenstates(system, 3)
    np.testing.assert_allclose(energies / charge * 1e3, [0.5, 1.5, 2.5], rtol=1e-9)
    assert ground_state(system).energy / charge * 1e3 == pytest.approx(0.5, rel=1e-9)


def test_states_are_orthonormal_and_stationary():
    grid = Grid(256, 16.0)
    system = Hamiltonian(grid, lambda x: (x**2 - 4) ** 2 / 4)
    energies, states = eigenstates(system, 4, tol=1e-9)
    overlaps = states @ states.T * grid.cell_volume
    np.testing.assert_allclose(overlaps, np.eye(4), atol=1e-10)
    for energy, state in zip(energies, states, strict=True):
        assert grid.norm(system.apply(state) - energy * state) < 1e-7
    final = evolve(system, states[1], 0.001, 1000, order=4).final
    np.testing.assert_allclose(final, np.exp(-1j * energies[1]) * states[1], atol=1e-7)


def test_tunnel_splitting_of_a_double_well_matches_a_dense_matrix():
    grid = Grid(256, 16.0)
    system = Hamiltonian(grid, lambda x: 2 * (x**2 - 4) ** 2)
    dense = np.fft.ifft(system.kinetic[:, None] * np.fft.fft(np.eye(256), axis=0), axis=0).real
    exact = np.linalg.eigvalsh(dense + np.diag(system.potential()))[:4]
    energies, _ = eigenstates(system, 4)
    np.testing.assert_allclose(energies, exact, atol=1e-10)
    assert 0 < energies[1] - energies[0] < 1e-6


def test_ground_state_of_an_attractive_condensate():
    # Bright soliton: mu = -g^2 / 8 and E = -g^2 / 24.
    # With interaction the error of mu goes as the residual, not as its square.
    system = Hamiltonian(Grid(512, 40.0), interaction=-4.0)
    result = ground_state(system, tol=1e-10)
    assert result.chemical_potential == pytest.approx(-2, abs=1e-9)
    assert result.energy == pytest.approx(-16 / 24, abs=1e-9)


def test_ground_state_approaches_thomas_fermi():
    g = 2000.0
    grid = Grid(1024, 60.0)
    result = ground_state(Hamiltonian(grid, oscillator, interaction=g))
    mu = (3 * g / (4 * np.sqrt(2))) ** (2 / 3)
    assert result.chemical_potential == pytest.approx(mu, rel=1e-3)
    assert result.state[grid.size // 2] ** 2 == pytest.approx(mu / g, rel=1e-3)


def test_ground_state_is_a_solution_of_the_equation():
    grid = Grid((64, 64), 16.0)
    system = Hamiltonian(grid, lambda x, y: x**2 / 2 + 2 * y**2, interaction=50.0)
    result = ground_state(system)
    assert grid.norm(result.state) == pytest.approx(1, abs=1e-12)
    error = system.apply(result.state) - result.chemical_potential * result.state
    assert grid.norm(error) == pytest.approx(result.residual, rel=1e-3)
    assert grid.norm(error) < 1e-6
    assert result.energy == pytest.approx(system.energy(result.state), rel=1e-10)


def test_free_particle():
    system = Hamiltonian(Grid(64, 10.0), 3.0)
    assert ground_state(system).energy == pytest.approx(3, abs=1e-9)
    first = (2 * np.pi / 10) ** 2 / 2
    np.testing.assert_allclose(eigenstates(system, 3)[0], [3, 3 + first, 3 + first], atol=1e-9)


def test_guess_is_used():
    grid = Grid(128, 16.0)
    system = Hamiltonian(grid, oscillator)
    exact = gaussian_packet(grid, width=np.sqrt(0.5))
    assert ground_state(system, guess=exact).iterations == 0
    with pytest.raises(ValueError, match="real"):
        ground_state(system, guess=gaussian_packet(grid, wavevector=1.0))


def test_failure_to_converge_is_an_error():
    system = Hamiltonian(Grid(256, 20.0), oscillator)
    with pytest.raises(ConvergenceError, match="after 2 iterations"):
        ground_state(system, max_iterations=2)
    with pytest.raises(ConvergenceError, match="after 2 iterations"):
        eigenstates(system, 3, max_iterations=2)


def test_refuses_systems_without_stationary_states():
    grid = Grid(64, 10.0)
    driven = Hamiltonian(grid, lambda x, t: x * t, time_dependent=True)
    with pytest.raises(ValueError, match="time-dependent"):
        ground_state(driven)
    with pytest.raises(ValueError, match="ground_state"):
        eigenstates(Hamiltonian(grid, interaction=1.0), 2)
    for count in (0, 40):
        with pytest.raises(ValueError, match="cannot find"):
            eigenstates(Hamiltonian(grid), count)
    with pytest.raises(ValueError, match="tol"):
        ground_state(Hamiltonian(grid), tol=0)
    with pytest.raises(ValueError, match="max_iterations"):
        ground_state(Hamiltonian(grid), max_iterations=0)
