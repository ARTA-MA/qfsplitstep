"""Transmission of a wave packet through a barrier, against the exact result.

Writes ``tunnelling.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qfsplitstep import Grid, Hamiltonian, evolve, gaussian_packet

IMAGES = Path(__file__).parents[1] / "docs" / "images"
K0, ENERGY = 1.0, 0.5


def exact_transmission(k, height):
    """Transmission of a plane wave through height / cosh(x)^2 (Landau and Lifshitz, 25)."""
    inside = np.cosh(np.pi / 2 * np.sqrt(np.abs(8 * height - 1))) ** 2
    if 8 * height < 1:
        inside = np.cos(np.pi / 2 * np.sqrt(1 - 8 * height)) ** 2
    return np.sinh(np.pi * k) ** 2 / (np.sinh(np.pi * k) ** 2 + inside)


def main():
    grid = Grid(2048, 400.0)
    (x,), (k,) = grid.coordinates, grid.wavenumbers
    psi = gaussian_packet(grid, center=-50, width=8.0, wavevector=K0)
    weights = np.abs(np.fft.fft(psi)) ** 2
    weights /= weights.sum()

    heights = np.linspace(0.0, 1.2, 13)
    measured = []
    for height in heights:
        system = Hamiltonian(grid, lambda x, height=height: height / np.cosh(x) ** 2)
        final = evolve(system, psi, dt=0.05, steps=2200).final
        measured.append(grid.integrate(np.abs(final) ** 2 * (x > 0)))
    exact = np.array([np.sum(weights * exact_transmission(k, height)) for height in heights])
    print(f"largest difference with the exact transmission: {np.abs(measured - exact).max():.1e}")

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    system = Hamiltonian(grid, lambda x: ENERGY / np.cosh(x) ** 2)
    result = evolve(system, psi, dt=0.05, steps=2200, save_every=1100)
    for density, time, color in zip(
        result.density, result.times, ("#999999", "#0072B2", "#D55E00"), strict=True
    ):
        left.plot(x, density, color=color, label=f"t = {time:.0f}")
    left.axvline(0, color="black", linewidth=0.8, linestyle=":")
    left.set(xlim=(-110, 110), xlabel="x", ylabel=r"$|\psi|^2$")
    left.set_title("Barrier as high as the mean energy")
    left.legend(frameon=False)

    fine = np.linspace(0.0, 1.2, 200)
    curve = [np.sum(weights * exact_transmission(k, height)) for height in fine]
    right.plot(fine / ENERGY, curve, color="black", linewidth=1, label="exact")
    right.plot(heights / ENERGY, measured, "o", color="#D55E00", label="qfsplitstep")
    right.set(xlabel="barrier height / mean energy", ylabel="transmission", ylim=(0, 1.05))
    right.set_title("Transmission of the packet")
    right.legend(frameon=False)
    figure.savefig(IMAGES / "tunnelling.png", dpi=150)


if __name__ == "__main__":
    main()
