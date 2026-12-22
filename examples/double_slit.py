"""A wave packet crosses a wall with two slits and interferes with itself.

Writes ``double_slit.png`` and ``double_slit.gif``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from qfsplitstep import Grid, Hamiltonian, absorbing_layer, evolve, gaussian_packet

IMAGES = Path(__file__).parents[1] / "docs" / "images"
WALL, SEPARATION, OPENING = 0.6, 4.0, 1.2


def wall(x, y):
    """Return a wall at x = 0, open around y = +-SEPARATION / 2."""
    slits = np.abs(np.abs(y) - SEPARATION / 2) < OPENING / 2
    return 400.0 * ((np.abs(x) < WALL / 2) & ~slits)


def main():
    grid = Grid((512, 512), (50.0, 50.0))
    psi = gaussian_packet(grid, center=(-9, 0), width=(2.0, 3.5), wavevector=(8, 0))
    layer = absorbing_layer(grid, width=5.0, strength=32.0)
    result = evolve(
        Hamiltonian(grid, wall), psi, dt=0.002, steps=1500, save_every=30, absorber=layer
    )

    x, y = (axis.ravel() for axis in grid.coordinates)
    window = np.ix_(abs(x) <= 18, abs(y) <= 15)
    extent = (-18, 18, -15, 15)
    # The density spans several decades, so its square root shows the fringes better.
    frames = [np.abs(state)[window].T for state in result.states]
    closed = np.ma.masked_equal(wall(*grid.coordinates)[window].T > 0, 0)

    def draw(axis, frame):
        image = axis.imshow(frame, extent=extent, origin="lower", cmap="magma", vmin=0)
        image.set_clim(0, frame.max())
        axis.imshow(closed, extent=extent, origin="lower", cmap="gray", vmin=0, vmax=1.4)
        return image

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True, layout="constrained")
    for axis, index in zip(axes, (0, 20, 38), strict=True):
        draw(axis, frames[index])
        axis.set(title=f"t = {result.times[index]:.2f}", xlabel="x")
    axes[0].set_ylabel("y")
    figure.savefig(IMAGES / "double_slit.png", dpi=150)

    figure, axis = plt.subplots(figsize=(4.8, 4), layout="constrained")
    image = draw(axis, frames[0])
    axis.set_axis_off()

    def update(index):
        image.set_data(frames[index])
        image.set_clim(0, frames[index].max())
        return (image,)

    animation = FuncAnimation(figure, update, frames=len(frames))
    animation.save(IMAGES / "double_slit.gif", writer=PillowWriter(fps=15), dpi=64)


if __name__ == "__main__":
    main()
