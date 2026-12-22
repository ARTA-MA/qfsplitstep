# Method

The library solves

```math
i\hbar\,\partial_t\psi = \left[-\frac{\hbar^2}{2m}\nabla^2 + V(\mathbf r, t) + g\,|\psi|^2\right]\psi
```

on a uniform periodic grid, with $\int|\psi|^2 = 1$. It is the Schrödinger equation for $g = 0$ and the Gross-Pitaevskii equation otherwise.

## Evolution

One step of order 2 (Strang splitting) is

1. $`\psi \leftarrow e^{-i(V + g|\psi|^2)\,dt/2\hbar}\,\psi`$
2. $`\hat\psi \leftarrow e^{-i\hbar k^2\,dt/2m}\,\hat\psi`$, in Fourier space
3. step 1 again, with the potential at $t + dt$ and the new density.

Steps 1 and 3 are exact for the interaction, because they do not change $|\psi|^2$. The kinetic step is exact for every wavenumber of the grid. The only error in time comes from $T$ and $V$ not commuting, and it goes as $dt^2$.

Order 4 chains three of these steps with sizes $`a\,dt`$, $`(1 - 2a)\,dt`$ and $`a\,dt`$, where $a = 1/(2 - 2^{1/3})$. The middle one goes backwards in time. It costs three times as much per step, and pays off when the error must be small.

An absorber $W \ge 0$ adds $-iW$ to the Hamiltonian. It is applied in two halves, before and after the whole step, so with order 4 the absorption itself is still of order 2.

### Choosing the grid and the time step

- The largest wavenumber on the grid is $\pi/dx$. It must exceed the largest one in the state, including the speed it gains by falling in the potential.
- The method is stable for any $dt$ without interaction, but not accurate. As a first guess, keep $`dt\,(V_\text{max} - V_\text{min})/\hbar`$ below 1 where the state lives, then halve $dt$ and compare.
- With interaction, keep the phase of the largest wavenumber, $`\hbar k_\text{max}^2\,dt/2m`$, below $\pi$. Above it a numerical resonance can make noise grow.

## Ground states

`ground_state` minimises the energy on the sphere $\int|\psi|^2 = 1$ with a preconditioned conjugate gradient, following Antoine, Levitt and Tang (2017). The preconditioner combines $1/(\alpha + T)$ and $1/(\alpha + V + |g||\psi|^2)$, where $\alpha$ is the energy scale of the current state. The minimum along each direction is found exactly up to rounding, because the energy there is a polynomial in the sine and cosine of one angle.

Evolution in imaginary time is the usual alternative. Its result depends on the time step, and this one does not.

Without interaction the error of the energy goes as the square of the residual. With interaction the same holds for the energy, but the error of the chemical potential goes as the residual itself.

## Bound states

`eigenstates` uses LOBPCG from SciPy with a preconditioner $1/(c + T)$, where $c$ is a constant. It only needs products $H\psi$, computed with the FFT, so memory grows as the number of grid points and not as its square. A few extra states are computed to help the last ones converge.

If the potential does not confine, the states above its edge are those of the periodic box, not physical ones.

## References

- G. Strang, *On the construction and comparison of difference schemes*, SIAM J. Numer. Anal. 5, 506 (1968).
- M. D. Feit, J. A. Fleck and A. Steiger, *Solution of the Schrödinger equation by a spectral method*, J. Comput. Phys. 47, 412 (1982).
- H. Yoshida, *Construction of higher order symplectic integrators*, Phys. Lett. A 150, 262 (1990).
- A. V. Knyazev, *Toward the optimal preconditioned eigensolver: locally optimal block preconditioned conjugate gradient method*, SIAM J. Sci. Comput. 23, 517 (2001).
- X. Antoine, A. Levitt and Q. Tang, *Efficient spectral computation of the stationary states of rotating Bose-Einstein condensates by preconditioned nonlinear conjugate gradient methods*, J. Comput. Phys. 343, 92 (2017).
