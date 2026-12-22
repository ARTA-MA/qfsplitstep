import numpy as np
import pytest

from qfsplitstep import Grid, gaussian_packet


def test_coordinates_are_periodic_and_include_the_origin():
    grid = Grid(8, 4.0)
    (x,) = grid.coordinates
    np.testing.assert_allclose(x, [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    assert grid.spacing == (0.5,)


def test_axes_broadcast_and_keep_their_order():
    grid = Grid((8, 4), (8.0, 2.0))
    x, y = grid.coordinates
    assert x.shape == (8, 1)
    assert y.shape == (1, 4)
    assert (x + y).shape == grid.shape
    assert grid.cell_volume == pytest.approx(0.5)
    assert grid.size == 32


def test_one_length_applies_to_every_axis():
    assert Grid((8, 4, 2), 3.0).lengths == (3.0, 3.0, 3.0)


def test_wavenumbers_differentiate_a_plane_wave():
    grid = Grid((32, 16), (5.0, 3.0))
    x, y = grid.coordinates
    kx, ky = 2 * np.pi * 3 / 5, -2 * np.pi * 2 / 3
    wave = np.exp(1j * (kx * x + ky * y))
    laplacian = np.fft.ifftn(-grid.k_squared * np.fft.fftn(wave))
    np.testing.assert_allclose(laplacian, -(kx**2 + ky**2) * wave, atol=1e-11)


def test_integrals_of_a_gaussian():
    grid = Grid((64, 64), 24.0)
    x, y = grid.coordinates
    density = abs(gaussian_packet(grid, center=(1, -2), width=(0.8, 1.1))) ** 2
    assert grid.integrate(density) == pytest.approx(1, abs=1e-14)
    assert grid.integrate(density * x) == pytest.approx(1, abs=1e-12)
    assert grid.integrate(density * y) == pytest.approx(-2, abs=1e-12)
    assert grid.integrate(density * (y + 2) ** 2) == pytest.approx(1.21, abs=1e-12)


def test_integrate_broadcasts_a_single_axis():
    grid = Grid((8, 4), (8.0, 2.0))
    assert grid.integrate(np.ones((8, 1))) == pytest.approx(16)


def test_packet_has_the_requested_wavevector():
    grid = Grid(512, 60.0)
    psi = gaussian_packet(grid, width=2.0, wavevector=1.5)
    spectrum = abs(np.fft.fft(psi)) ** 2
    (k,) = grid.wavenumbers
    assert np.sum(k * spectrum) / np.sum(spectrum) == pytest.approx(1.5, abs=1e-12)


@pytest.mark.parametrize(
    ("points", "length", "message"),
    [
        (1, 1.0, "2 or more"),
        ((8, 8.5), 1.0, "integer"),
        ((8, 8, 8, 8), 1.0, "1, 2 or 3 axes"),
        ((8, 8), (1.0,), "2 axes and 1 lengths"),
        (8, -1.0, "positive"),
        (8, np.nan, "finite"),
    ],
)
def test_refuses_invalid_grids(points, length, message):
    with pytest.raises(ValueError, match=message):
        Grid(points, length)


def test_refuses_states_that_do_not_fit():
    grid = Grid(8, 1.0)
    with pytest.raises(ValueError, match="shape"):
        grid.check(np.ones(9))
    with pytest.raises(ValueError, match="norm 0"):
        grid.normalize(np.zeros(8))


@pytest.mark.parametrize("arguments", [{"width": 0}, {"center": (1, 2)}, {"width": (1, 1, 1)}])
def test_refuses_invalid_packets(arguments):
    with pytest.raises(ValueError, match=r"width|center"):
        gaussian_packet(Grid(8, 1.0), **arguments)
