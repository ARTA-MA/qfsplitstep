"""The radix-2 FFT against closed forms and against NumPy."""

import numpy as np
import pytest

from qfsplitstep.radix2 import fft_iterative, fft_recursive

implementations = pytest.mark.parametrize("fft", [fft_recursive, fft_iterative])
EPS = np.finfo(float).eps


def random_signal(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


@implementations
@pytest.mark.parametrize("n", [1, 2, 4, 8, 64, 1024])
def test_matches_numpy(fft, n):
    x = random_signal(n)
    np.testing.assert_allclose(fft(x), np.fft.fft(x), atol=1e-14 * n)
    np.testing.assert_allclose(fft(x, inverse=True), np.fft.ifft(x), atol=1e-14)


@implementations
def test_rounding_error_does_not_grow_with_the_length(fft):
    x = random_signal(2**15)
    exact = np.fft.fft(x)
    error = np.linalg.norm(fft(x) - exact) / np.linalg.norm(exact)
    assert error < 10 * EPS


@implementations
@pytest.mark.parametrize("position", [0, 1, 50, 255])
def test_delta_gives_a_plane_wave(fft, position):
    x = np.zeros(256)
    x[position] = 1
    np.testing.assert_allclose(
        fft(x), np.exp(-2j * np.pi * np.arange(256) * position / 256), atol=1e-13
    )


@implementations
@pytest.mark.parametrize("k", [0, 3, 200])
def test_plane_wave_gives_a_delta(fft, k):
    expected = np.zeros(256)
    expected[k] = 256
    np.testing.assert_allclose(
        fft(np.exp(2j * np.pi * np.arange(256) * k / 256)), expected, atol=1e-10
    )


@implementations
def test_square_pulse_gives_a_dirichlet_kernel(fft):
    n, start, width = 1024, 256, 100
    x = np.zeros(n)
    x[start : start + width] = 1
    root = np.exp(-2j * np.pi * np.arange(1, n) / n)
    expected = root**start * (1 - root**width) / (1 - root)
    np.testing.assert_allclose(fft(x), np.concatenate([[width], expected]), atol=1e-11)


@implementations
@pytest.mark.parametrize("n", [4, 64, 1024])
def test_identities(fft, n):
    x = random_signal(n)
    np.testing.assert_allclose(fft(fft(x), inverse=True), x, atol=1e-13)
    np.testing.assert_allclose(fft(fft(fft(fft(x)))) / n**2, x, atol=1e-12)
    assert np.linalg.norm(fft(x)) == pytest.approx(np.sqrt(n) * np.linalg.norm(x), rel=1e-13)


@implementations
@pytest.mark.parametrize("n", [0, 3, 12, 1000])
def test_refuses_lengths_that_are_not_a_power_of_two(fft, n):
    with pytest.raises(ValueError, match="power of 2"):
        fft(np.ones(n))


@implementations
def test_refuses_more_than_one_dimension(fft):
    with pytest.raises(ValueError, match="one dimension"):
        fft(np.ones((4, 4)))


@implementations
def test_leaves_the_input_unchanged(fft):
    x = random_signal(16)
    before = x.copy()
    fft(x)
    np.testing.assert_array_equal(x, before)
