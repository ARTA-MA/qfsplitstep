"""Split-step Fourier solver for the Schrödinger and Gross-Pitaevskii equations."""

from qfsplitstep.evolution import Evolution, absorbing_layer, evolve
from qfsplitstep.grid import Grid
from qfsplitstep.hamiltonian import Hamiltonian
from qfsplitstep.states import gaussian_packet
from qfsplitstep.stationary import ConvergenceError, GroundState, eigenstates, ground_state

__version__ = "0.2.0"

__all__ = [
    "ConvergenceError",
    "Evolution",
    "Grid",
    "GroundState",
    "Hamiltonian",
    "absorbing_layer",
    "eigenstates",
    "evolve",
    "gaussian_packet",
    "ground_state",
]
