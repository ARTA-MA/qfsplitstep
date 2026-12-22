"""Error of a coherent state after one period, against the time step.

Writes ``convergence.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qfsplitstep import Grid, Hamiltonian, evolve, gaussian_packet

IMAGES = Path(__file__).parents[1] / "docs" / "images"


def main():
    grid = Grid(256, 24.0)
    psi = gaussian_packet(grid, center=2.0, width=np.sqrt(0.5))
    system = Hamiltonian(grid, lambda x: x**2 / 2)
    figure, axis = plt.subplots(figsize=(6, 4.2), layout="constrained")
    for order, color, marker in ((2, "#0072B2", "o"), (4, "#D55E00", "s")):
        steps = 2 ** np.arange(5, 13)
        dt = 2 * np.pi / steps
        # After one period the state comes back with its sign changed.
        error = [
            grid.norm(evolve(system, psi, h, int(n), order=order).final + psi)
            for h, n in zip(dt, steps, strict=True)
        ]
        axis.loglog(dt, error, marker=marker, color=color, label=f"order {order}")
        reference = error[3] * (dt / dt[3]) ** order
        axis.loglog(dt, reference, color="0.6", linewidth=1, linestyle="--", zorder=0)
    axis.set(xlabel="time step", ylabel="error of the state", ylim=(1e-12, 3))
    axis.legend(frameon=False)
    figure.savefig(IMAGES / "convergence.png", dpi=150)


if __name__ == "__main__":
    main()
