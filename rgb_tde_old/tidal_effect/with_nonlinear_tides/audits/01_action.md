# Audit 01: action and angular normalization

**Conclusion:** The proposed coefficients `4*pi/15` in the modal Lagrangian and `16*pi/15` in the mass quadrupole are correct for the displacement actually constructed by `TDECalculator.whole_star_sample`. No factor-of-two correction is needed. All Cartesian tensor contractions must include both off-diagonal entries (or use an orthonormal five-component STF basis).

## Independent derivation

For one mode, write `s(n)=q_ij n_i n_j`, with real symmetric trace-free `q`. The source sampler implements the physical displacement

\[
\boldsymbol\xi(R_*x,\boldsymbol n)
=R_*[\xi_r(x)s(\boldsymbol n)\boldsymbol n
+\xi_h(x)\nabla_\Omega s(\boldsymbol n)].
\]

Indeed, `grad_Omega s = 2[q n-s n]`; the two horizontal terms in the source's sampler are its theta and phi projections. The angular identities are

\[
\int n_i n_j\,d\Omega={4\pi\over3}\delta_{ij},\qquad
\int n_i n_j n_k n_l\,d\Omega={4\pi\over15}
(\delta_{ij}\delta_{kl}+\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk}),
\]
\[
\int s(q)s(p)\,d\Omega={8\pi\over15}q:p,\qquad
\int\nabla_\Omega s(q)\cdot\nabla_\Omega s(p)\,d\Omega
=6{8\pi\over15}q:p.
\]

The radial and horizontal vectors are pointwise orthogonal. Consequently

\[
{1\over2}\int\rho\,\dot{\boldsymbol\xi}^2d^3x
={4\pi\over15}M_*R_*^2 N_n\,\dot q_n:\dot q_n,
\quad
N_n={R_*^3\over M_*}\int_0^1\rho x^2(\xi_r^2+6\xi_h^2)dx.
\]

The same modal norm multiplies the restoring potential. The physical STF mass quadrupole at linear order is

\[
Q_{ij}=\int\rho[x_i\xi_j+x_j\xi_i-{2\over3}\delta_{ij}\boldsymbol x\cdot\boldsymbol\xi]d^3x.
\]

The radial angular integral equals `(16*pi/15) xi_r q_ij`; the horizontal integral equals `(16*pi/5) xi_h q_ij`. Therefore

\[
Q_{ij}={16\pi\over15}M_*R_*^2D_nq_{n,ij},\quad
D_n={R_*^3\over M_*}\int_0^1\rho x^3(\xi_r+3\xi_h)dx.
\]

Expansion of the companion potential gives `U_int=+Q:E/2` with the source convention `E=G M_companion (I-3nn)/R^3`. Varying `L_mode-Q:E/2` thus yields

\[
\ddot q_{n,ij}+\omega_n^2q_{n,ij}=-{D_n\over N_n}E_{ij},
\]

exactly the source's Green-function response. Its quadrupole response has `(16*pi/15) M_* R_*^2 D_n^2/N_n`, also matching the source.

## Assumptions and implementation requirements

1. The source conversion `1000*(R/100)**3/(M/1000)` equals `R**3/M` for its CGS data. No residual SI factor belongs in `N` or `D`.
2. Real adiabatic eigenfunctions are assumed. The supplied solar `gyre.in` requests `ad_output` and leaves `nad_output` empty. A future complex nonadiabatic input needs a revised modal treatment; silently taking its real part is not justified.
3. A constant rescaling of each eigenfunction changes `D -> a D`, `N -> a^2 N`, `q -> q/a`; both physical displacement and quadrupole are invariant. GYRE's arbitrary overall mode normalization therefore introduces no extra factor.
4. The sum of independent oscillator actions assumes radial eigenmode orthogonality. Grid interpolation and numerical quadrature should be checked before reusing one mode's `x,rho` arrays for every mode, as the original source does.
5. STF tensor coordinates have five degrees of freedom. A full `3x3` implementation is valid if symmetry and trace are maintained; a three-/five-component implementation must retain the tensor metric. In particular, replacing `q:q` by `q_xx^2+q_yy^2+q_xy^2` is incorrect.
6. Nonrotating spherical stellar backgrounds make the five angular components degenerate. Spin splitting and inertial-frame Coriolis terms are outside this action.

Files examined: `TDECalculator.py` (overlap, response, displacement, and energy methods), `star-files/MAMS1Msun/gyre.in`.
