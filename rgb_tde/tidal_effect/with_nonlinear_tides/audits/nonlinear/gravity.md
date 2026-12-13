# Cubic self-gravity audit and radial matcher

The gravity matcher uses the material-coordinate gravitational energy and the
same real, unit-normalized spherical harmonics as the pressure matcher. Its
output is a matched coupling, with no fitted saturation constant.

## Definitions and normalization

For the axisymmetric member of radial mode `a`, write

\[
\boldsymbol\xi_a=u_a(r)Y_{20}\boldsymbol e_r
                   +v_a(r)\boldsymbol\nabla_\Omega Y_{20},
\qquad Y_{20}=\sqrt{5/(16\pi)}(3\cos^2\theta-1).
\]

The caller supplies the physical eigenfunctions per canonical amplitude.
`gravity_couplings` does not infer or change their normalization. With the
unit-norm STF basis in `binary_tides/tensors.py`,

\[
V_3={1\over6}\sum_{abc}k_{abc}\operatorname{tr}(U_aU_bU_c),
\qquad k_{abc}=\sqrt6 K_{a0,b0,c0}.
\]

The factor follows from `tr(BASIS[0]**3) = 1/sqrt(6)`. Supplying unnormalized
physical eigenfunctions still evaluates a well-defined cubic energy tensor,
but that result cannot be inserted into a canonical kinetic Hamiltonian.

## Starting point and independent source check

Mass conservation in material coordinates gives

\[
W[\xi]=-{G\over2}\int d^3x\,d^3x'\,
 {\rho_0(x)\rho_0(x')\over|x-x'+\xi(x)-\xi(x')|}.
\]

Its third derivative gives

\[
K^{\mathrm{grav}}_{abc}=-{G\over2}\int \rho_0\rho_0'
 \Delta\xi_a^i\Delta\xi_b^j\Delta\xi_c^k
 \partial_{ijk}{1\over|x-x'|}\,d^3x\,d^3x'.
\]

Expanding the relative displacements and using the linear Poisson equation
gives the equivalent local expression

\[
K^{\mathrm{grav}}_{abc}=\int\rho_0\left[
 \xi_a^i\xi_b^j\delta\Phi_{c,ij}
+\xi_b^i\xi_c^j\delta\Phi_{a,ij}
+\xi_c^i\xi_a^j\delta\Phi_{b,ij}
+\xi_a^i\xi_b^j\xi_c^k\Phi_{0,ijk}\right]d^3x.
\]

This is the gravitational part of Schenk et al., Eq. (4.20), after converting
their convention to `V3 = K q^3 / 6`: `K = -2 kappa_Schenk`.
Primary source: [Schenk et al. (2002), arXiv:gr-qc/0101092](https://arxiv.org/pdf/gr-qc/0101092).
The pair expression supplies the definition at sharp density boundaries.

## Multipole solution without density derivatives

Define

\[
\begin{aligned}
 M(r)&=4\pi\int_0^r\rho(s)s^2ds,\\
 A_a(r)&=\int_0^r\rho(s)s^3[2u_a(s)+6v_a(s)]ds,\\
 B_a(r)&=\int_r^R{\rho(s)\over s^2}[-3u_a(s)+6v_a(s)]ds.
\end{aligned}
\]

Integration by parts in the `l=2` Poisson solution yields

\[
\delta\Phi_a(r,\Omega)=\phi_a(r)Y_{20}(\Omega),\qquad
\phi_a=-{4\pi G\over5}\left({A_a\over r^3}+r^2B_a\right).
\]

The potential is matched to the decaying vacuum solution outside the outer
radius. If the final density is nonzero, the displacement-induced surface
mass sheet is already contained in this expression. The derivative jump is
`phi'_out - phi'_in = 4*pi*G*rho(R)*u_a(R)`.

The only angular integrals needed for the local cubic formula are

\[
 C_0=\int Y_{20}^3d\Omega={\sqrt{5/\pi}\over7},\quad
 \int Y_{20}(\partial_\theta Y_{20})^2d\Omega=3C_0,\quad
 \int(\partial_\theta Y_{20})^2\partial_\theta^2Y_{20}d\Omega=9C_0.
\]

For `P = u_a u_b u_c` and
`T = u_a v_b v_c + v_a u_b v_c + v_a v_b u_c`, the implementation evaluates

\[
\boxed{
k_{abc}={\sqrt{30/\pi}\over7}G\int_0^R\rho r^2\left[
 {M\over r^4}(6P-9T)
-{4\pi\over5}\sum_{\mathrm{cyc}(a,b,c)}
 \left\{{12A_c\over r^5}(u_au_b-u_av_b-v_au_b)
 +B_c(2u_au_b+3u_av_b+3v_au_b+15v_av_b)\right\}
\right]dr .
}
\]

This is a radial reduction of the local expression, not a Cowling
approximation. The cyclic sum always has three entries, also when radial
indices coincide.

## Surface and interface handling

Differentiating the local potentials creates terms proportional to `rho'`
and `(rho*u)'`. Their sum in the radial cubic integral is
`-4*pi*G*r^2*(rho^2*u_a*u_b*u_c)'`. Integrating by parts, including the jump to
vacuum, cancels the remaining local `rho^2` terms. This produces the boxed
formula without density derivatives or a separate surface correction.

For a finite surface density, using only ordinary interior derivatives in the
unreduced local formula would omit `+4*pi*G*R^2*rho(R)^2*P(R)` times `C0` in
`K000`. That omission is avoided here. In distribution language the density
multiplying a surface delta uses the limit inherited from a resolved density
transition. The pair-energy definition fixes this limit.

Repeated radii are permitted to represent the inner and outer density limits
of an interface. Radial displacement must be continuous so that the material
interface has a single position. A discontinuous radial displacement is
rejected. Tangential eigenfunction values can differ on the two sides because
the final formula contains no radial derivative of them. Every zero-width
interface interval contributes zero to the ordinary radial quadratures.

The gravity routine explicitly assumes vacuum beyond the last sample. This
is the gravity of the truncated supplied background, not an extrapolated
stellar atmosphere. The pressure matching and equilibrium model must use
the same outer boundary.

## Finite-grid accuracy and cost

- Integrals use the nonuniform trapezoidal rule, with second-order error for
  sufficiently resolved smooth profiles. This is a finite-grid estimate of
  the continuum coupling, not a certified continuum value.
- If the supplied grid omits `r=0`, the code prepends constant central density
  and zero central displacements, closing the first cell with linear
  displacements. Resolve that cell or supply the center explicitly when its
  contribution is material. Use the same closed grid in the pressure matcher.
- A physical density discontinuity requires one-sided samples at a repeated
  radius. Interpolating it across a finite cell changes the stellar model.
- Highly oscillatory eigenfunctions require radial convergence checks.
  Cancellation between pressure and gravity can increase the relative error
  of their sum even when the two separate integrals are well resolved.
- Three cumulative radial integrals and a symmetric cubic radial-mode loop
  cost `O(n_modes^3 * n_radius)`. There is no production pairwise volume
  quadrature.

## Verification performed

`python -m unittest discover -s tests -p test_nonlinear_gravity.py -v`
passes six tests, covering:

1. A uniform-density sphere with a sharp vacuum surface. For the affine
   displacement `u=2r, v=r`, direct expansion of the deformed pair energy gives
   `K000 = (3*C0/(2*pi))*W0`. The numerical result agrees within `2e-6` relative.
2. The same exact affine benchmark in a two-density sphere, with a resolved
   sharp internal interface and finite surface density.
3. Non-affine polynomial modes in a smooth star. An independent test computes
   the analytic Poisson potentials, differentiates them, and integrates the
   original local formula exactly as polynomials. Grid refinement gives the
   expected factor-of-four error reduction.
4. Exact permutation symmetry, trilinear eigenfunction scaling, gravity's
   length and density scaling, explicit central closure, and invalid-profile
   rejection.

These checks validate the formula and its discretization. A specific MESA/GYRE
model additionally needs its own radial-resolution and normalization checks.
