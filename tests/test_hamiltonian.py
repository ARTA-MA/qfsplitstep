import numpy as np
import pytest

from qfsplitstep import Grid, Hamiltonian, gaussian_packet


def test_energy_of_a_packet_in_a_harmonic_trap():
    # <T> = hbar^2 (k^2 + 1 / 4 w^2) / 2m and <V> = m omega^2 (x0^2 + w^2) / 2.
    hbar, mass, omega, k, x0, width = 0.7, 2.0, 1.3, 1.1, 0.4, 0.9
    grid = Grid(256, 24.0)
    system = Hamiltonian(grid, lambda x: mass * omega**2 * x**2 / 2, mass=mass, hbar=hbar)
    psi = gaussian_packet(grid, center=x0, width=width, wavevector=k)
    kinetic = hbar**2 * (k**2 + 1 / (4 * width**2)) / (2 * mass)
    potential = mass * omega**2 * (x0**2 + width**2) / 2
    assert system.energy(psi) == pytest.approx(kinetic + potential, rel=1e-12)
    assert system.energy(5j * psi) == pytest.approx(kinetic + potential, rel=1e-12)


def test_interaction_energy_of_a_gaussian():
    # The integral of |psi|^4 of a Gaussian density is 1 / (2 sqrt(pi) w).
    grid = Grid(256, 24.0)
    psi = gaussian_packet(grid, width=1.5)
    free, interacting = Hamiltonian(grid), Hamiltonian(grid, interaction=3.0)
    expected = 0.5 * 3.0 / (2 * np.sqrt(np.pi) * 1.5)
    assert interacting.energy(psi) - free.energy(psi) == pytest.approx(expected, rel=1e-12)


def test_apply_is_consistent_with_the_energy():
    grid = Grid((32, 32), 12.0)
    system = Hamiltonian(grid, lambda x, y: x**2 / 2 + np.cos(y))
    psi = gaussian_packet(grid, center=(1, 0), wavevector=(0, 1))
    mean = grid.integrate((psi.conj() * system.apply(psi)).real)
    assert mean == pytest.approx(system.energy(psi), rel=1e-12)


def test_potential_can_be_a_number_an_array_or_a_function():
    grid = Grid(16, 4.0)
    (x,) = grid.coordinates
    np.testing.assert_array_equal(Hamiltonian(grid, 2.0).potential(), np.full(16, 2.0))
    np.testing.assert_array_equal(Hamiltonian(grid, x**2).potential(), x**2)
    np.testing.assert_array_equal(Hamiltonian(grid, lambda x: x**2).potential(), x**2)


def test_time_dependent_potential():
    system = Hamiltonian(Grid(16, 4.0), lambda x, t: x * t, time_dependent=True)
    np.testing.assert_allclose(system.potential(2.0), 2 * system.potential(1.0))


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"mass": 0}, ValueError, "mass"),
        ({"hbar": -1}, ValueError, "hbar"),
        ({"interaction": np.inf}, ValueError, "interaction"),
        ({"potential": np.ones(5)}, ValueError, "shape"),
        ({"potential": lambda x: 1j * x}, TypeError, "real"),
        ({"potential": lambda x: np.where(x == 0, np.inf, 0)}, ValueError, "not finite"),
        ({"time_dependent": True}, TypeError, "function"),
    ],
)
def test_refuses_invalid_systems(arguments, error, message):
    with pytest.raises(error, match=message):
        Hamiltonian(Grid(16, 4.0), **arguments)
