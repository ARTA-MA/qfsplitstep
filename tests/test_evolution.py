"""Real-time evolution against solutions known in closed form."""

import numpy as np
import pytest

from qfsplitstep import Grid, Hamiltonian, absorbing_layer, evolve, gaussian_packet


def free_packet(x, t, x0, width, k, hbar=1.0, mass=1.0):
    """Exact free evolution of a Gaussian packet."""
    velocity = hbar * k / mass
    spread = width * (1 + 1j * hbar * t / (2 * mass * width**2))
    return (
        (2 * np.pi) ** -0.25
        / np.sqrt(spread)
        * np.exp(
            -((x - x0 - velocity * t) ** 2) / (4 * width * spread)
            + 1j * k * (x - x0)
            - 1j * hbar * k**2 * t / (2 * mass)
        )
        * np.exp(1j * k * x0)
    )


def coherent_state(x, t, x0):
    """Coherent state of the unit oscillator released at rest from ``x0``."""
    position, momentum = x0 * np.cos(t), -x0 * np.sin(t)
    phase = -t / 2 - position * momentum / 2
    return np.pi**-0.25 * np.exp(-((x - position) ** 2) / 2 + 1j * (momentum * x + phase))


def test_free_packet_moves_and_spreads():
    grid = Grid(1024, 120.0)
    (x,) = grid.coordinates
    parameters = {"hbar": 0.8, "mass": 1.7}
    psi = gaussian_packet(grid, center=-20, width=1.5, wavevector=3.0)
    result = evolve(Hamiltonian(grid, **parameters), psi, dt=5.0, steps=4)
    exact = free_packet(x, 20.0, -20, 1.5, 3.0, **parameters)
    np.testing.assert_allclose(result.final, exact, atol=1e-10)


@pytest.mark.parametrize(("order", "steps"), [(2, (100, 200, 400)), (4, (50, 100, 200))])
def test_order_of_convergence(order, steps):
    grid = Grid(256, 24.0)
    (x,) = grid.coordinates
    system = Hamiltonian(grid, lambda x: x**2 / 2)
    errors = [
        grid.norm(
            evolve(system, coherent_state(x, 0, 2.0), 5.0 / n, n, order=order).final
            - coherent_state(x, 5.0, 2.0)
        )
        for n in steps
    ]
    rates = np.log2(np.array(errors[:-1]) / errors[1:])
    np.testing.assert_allclose(rates, order, atol=0.05)


@pytest.mark.parametrize(("order", "steps"), [(2, (100, 200, 400)), (4, (50, 100, 200))])
def test_order_of_convergence_with_a_driven_potential(order, steps):
    # An oscillator pushed by F sin(w t) follows the classical trajectory.
    force, drive, time = 0.5, 0.6, 6.0
    grid = Grid(256, 24.0)
    (x,) = grid.coordinates
    system = Hamiltonian(
        grid, lambda x, t: x**2 / 2 - force * np.sin(drive * t) * x, time_dependent=True
    )
    exact = force * (np.sin(drive * time) - drive * np.sin(time)) / (1 - drive**2)
    errors = []
    for n in steps:
        density = abs(evolve(system, coherent_state(x, 0, 0), time / n, n, order=order).final) ** 2
        errors.append(abs(grid.integrate(density * x) - exact))
    rates = np.log2(np.array(errors[:-1]) / errors[1:])
    np.testing.assert_allclose(rates, order, atol=0.1)


def test_norm_and_reversibility():
    grid = Grid((64, 64), 16.0)
    system = Hamiltonian(grid, lambda x, y: x**2 / 2 + np.cos(y), interaction=5.0)
    psi = gaussian_packet(grid, center=(1, -1), wavevector=(1, 2))
    forward = evolve(system, psi, 0.01, 300, save_every=100)
    for state in forward.states:
        assert grid.norm(state) == pytest.approx(1, abs=1e-12)
    back = evolve(system, forward.final, -0.01, 300, start=3.0)
    np.testing.assert_allclose(back.final, psi, atol=1e-11)
    assert back.times[-1] == pytest.approx(0)


def test_bright_soliton_keeps_its_shape():
    # psi = sqrt(b / 2) sech(b (x - v t)) exp(i ...) with b = |g| / 2.
    g, velocity, time = -4.0, 1.0, 5.0
    b = -g / 2
    grid = Grid(512, 40.0)
    (x,) = grid.coordinates

    def soliton(t):
        phase = velocity * x + (b**2 - velocity**2) * t / 2
        return np.sqrt(b / 2) / np.cosh(b * (x - velocity * t)) * np.exp(1j * phase)

    result = evolve(Hamiltonian(grid, interaction=g), soliton(0), 0.002, 2500, order=4)
    np.testing.assert_allclose(result.final, soliton(time), atol=1e-7)


def test_transmission_through_a_smooth_barrier():
    # Eckart barrier V0 / cosh(x)^2, averaged over the wavevectors of the packet.
    height, k0, width = 0.6, 1.0, 12.0
    grid = Grid(4096, 640.0)
    (x,), (k,) = grid.coordinates, grid.wavenumbers
    psi = gaussian_packet(grid, center=-80, width=width, wavevector=k0)
    system = Hamiltonian(grid, lambda x: height / np.cosh(x) ** 2)
    final = evolve(system, psi, 0.02, 9000, order=2).final
    transmitted = grid.integrate(abs(final) ** 2 * (x > 0))

    weights = abs(np.fft.fft(psi)) ** 2
    weights /= weights.sum()
    inside = np.cosh(np.pi / 2 * np.sqrt(8 * height - 1)) ** 2
    exact = np.sum(weights * np.sinh(np.pi * k) ** 2 / (np.sinh(np.pi * k) ** 2 + inside))
    assert 0.2 < exact < 0.8
    assert transmitted == pytest.approx(exact, abs=1e-5)


def test_absorbing_layer_removes_an_outgoing_packet():
    grid = Grid(512, 80.0)
    psi = gaussian_packet(grid, width=2.0, wavevector=3.0)
    system = Hamiltonian(grid)
    absorber = absorbing_layer(grid, width=15.0, strength=4.5)
    absorbed = evolve(system, psi, 0.02, 1500, absorber=absorber)
    free = evolve(system, psi, 0.02, 1500)
    assert grid.norm(free.final) == pytest.approx(1)
    assert grid.norm(absorbed.final) ** 2 < 1e-3


def test_absorber_gives_the_exact_decay_when_uniform():
    grid = Grid(64, 10.0)
    psi = gaussian_packet(grid)
    result = evolve(Hamiltonian(grid, hbar=2.0), psi, 0.1, 10, absorber=np.full(64, 0.3))
    # d|psi|^2 / dt = -2 W |psi|^2 / hbar
    assert grid.norm(result.final) ** 2 == pytest.approx(np.exp(-2 * 0.3 * 1.0 / 2.0), rel=1e-12)


def test_absorbing_layer_on_one_axis():
    grid = Grid((32, 32), 10.0)
    layer = absorbing_layer(grid, width=2.0, strength=1.0, axes=(1,))
    assert np.all(layer == layer[:1])
    assert layer[0, 0] == pytest.approx(1.0)
    assert np.all(layer[:, 7:26] == 0)


def test_saved_states():
    grid = Grid(32, 10.0)
    psi = gaussian_packet(grid)
    result = evolve(Hamiltonian(grid), psi, 0.1, 6, save_every=2, start=1.0)
    np.testing.assert_allclose(result.times, [1.0, 1.2, 1.4, 1.6])
    assert result.states.shape == (4, 32)
    np.testing.assert_array_equal(result.states[0], psi)
    np.testing.assert_allclose(result.density, abs(result.states) ** 2)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"order": 3}, "order"),
        ({"dt": 0}, "dt"),
        ({"steps": 0}, "steps"),
        ({"save_every": 3}, "divide"),
        ({"absorber": np.ones(5)}, "shape"),
        ({"absorber": -np.ones(32)}, "negative"),
        ({"absorber": np.ones(32), "dt": -0.1}, "backwards"),
    ],
)
def test_refuses_invalid_runs(arguments, message):
    grid = Grid(32, 10.0)
    run = {"dt": 0.1, "steps": 10} | arguments
    with pytest.raises(ValueError, match=message):
        evolve(Hamiltonian(grid), gaussian_packet(grid), **run)


@pytest.mark.parametrize(
    "arguments",
    [{"width": 0}, {"width": 6}, {"strength": -1}, {"axes": (1,)}],
)
def test_refuses_invalid_layers(arguments):
    with pytest.raises(ValueError, match=r"width|strength|axes"):
        absorbing_layer(Grid(32, 10.0), **({"width": 1.0, "strength": 1.0} | arguments))
