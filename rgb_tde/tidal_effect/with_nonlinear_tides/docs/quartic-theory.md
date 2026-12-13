# Quartic stellar tides

The new intrinsic potential includes the fourth variation of the stellar internal and self-gravitational energy.
The delivered physical coefficient retains the complete five-component f-mode multiplet of `MAMS0p15Msun`.
Its matched quartic is positive in every angular direction, so the intrinsic polynomial through fourth order is bounded below in that retained mode space.
The calculation uses the same explicit material EOS closure as the cubic package.
It does not establish global stability of the orbit or validity at large displacement.

## Coordinates and the fourth variation

Material labels are fixed at the unperturbed stellar position and the physical position is

\[
y^i(x,t)=x^i+\xi^i(x,t),\qquad
\xi^i(x,t)=\sum_a u_a(t)\,\xi_a^i(x).
\]

Here the eigenfunctions are canonically normalized, with

\[
\int d^3x\,\rho_0\,\boldsymbol\xi_a\cdot\boldsymbol\xi_b=\delta_{ab}.
\]

The composite index \(a=(n,\alpha)\) labels the radial mode and one of the five real STF components.
The existing code uses \(U_n=u_{n\alpha}\mathcal Y_\alpha\), where \(\mathcal Y_\alpha:\mathcal Y_\beta=\delta_{\alpha\beta}\).
The canonical radial eigenfunctions are returned by `canonical_eigenfunctions` without further rescaling.
They equal the stored radial functions multiplied by \(\operatorname{sgn}(D_n)/\sqrt{M_\star N_n}\), with the code's sign choice \(+1\) when the linear overlap vanishes.

The kinetic energy is exactly quadratic in this material-coordinate, linear-mode expansion.
The isolated stellar potential becomes

\[
V_\star=V_0+\frac12\sum_a\omega_a^2u_a^2
+\frac1{3!}\sum_{abc}K_{abc}u_au_bu_c
+\frac1{4!}\sum_{abcd}K_{abcd}u_au_bu_cu_d+O(u^5),
\]

\[
K_{abcd}=\left.
\frac{\partial^4 V_\star[\sum_eu_e\boldsymbol\xi_e]}
{\partial u_a\partial u_b\partial u_c\partial u_d}
\right|_{u=0}.
\]

This definition makes the four-index coefficient completely symmetric in its composite indices.
Its contribution to the canonical equation of motion is

\[
\ddot u_a+\omega_a^2u_a
=-\frac12\sum_{bc}K_{abc}u_bu_c
-\frac16\sum_{bcd}K_{abcd}u_bu_cu_d
-\frac{\partial V_{\rm tide}}{\partial u_a}.
\]

The cubic radial tensor `kappa[n,m,p]` retains its existing convention through \(K_{(n,\alpha)(m,\beta)(p,\gamma)}=\kappa_{nmp}\operatorname{tr}(\mathcal Y_\alpha\mathcal Y_\beta\mathcal Y_\gamma)\).
The new archive field `quartic` stores the full four-index composite tensor in C-order flattening of `(n, alpha)`.
It does not assume that different radial multiplets share a single angular contraction.

## Pressure energy

Mass conservation fixes \(\rho=\rho_0/J\), with \(J=\det(I+\partial\xi)\).
The internal energy is

\[
U[\xi]=\int d^3x\,\rho_0(x)\,
 u\!\left(\rho_0(x)/J(x),s_0(x),X_0(x)\right).
\]

The entropy \(s_0\) and composition \(X_0\) of each fluid element are fixed in all following thermodynamic derivatives.
Write \(\Gamma_1=(\partial\ln p/\partial\ln\rho)_{s,X}\), and denote its first and second adiabatic density derivatives by \(\Gamma_1'\) and \(\Gamma_1''\).
At a fixed material label, \(f(J)=\rho_0u(\rho_0/J,s_0,X_0)\) obeys

\[
\begin{aligned}
f'(1)&=-p_0,\\
f''(1)&=p_0\Gamma_1,\\
f'''(1)&=-p_0[\Gamma_1(\Gamma_1+1)+\Gamma_1'],\\
f''''(1)&=p_0[\Gamma_1(\Gamma_1+1)(\Gamma_1+2)
+3(\Gamma_1+1)\Gamma_1'+\Gamma_1''].
\end{aligned}
\]

For \(A^i{}_j=\partial_j\xi^i\), let \(t_k=\operatorname{tr}(A^k)\).
The three-dimensional determinant is exactly

\[
J=1+t_1+\frac12(t_1^2-t_2)
+\frac16(t_1^3-3t_1t_2+2t_3).
\]

There is no fourth-degree determinant term.
The fourth-order internal energy receives the products of lower-order determinant terms in the Taylor series of \(f\).
Keeping them gives

\[
\boxed{
\begin{aligned}
U_4[\xi]=\frac1{24}\int d^3x\,p_0\Big\{&
[\Gamma_1(\Gamma_1^2-3\Gamma_1+3)
+3(\Gamma_1-1)\Gamma_1'+\Gamma_1'']t_1^4\\
&+6[\Gamma_1(\Gamma_1-2)+\Gamma_1']t_1^2t_2
+3\Gamma_1t_2^2+8\Gamma_1t_1t_3\Big\}.
\end{aligned}}
\]

The new required thermodynamic input is \(\Gamma_1''\), in addition to the first derivative needed by the cubic potential.
Neither derivative is a spatial derivative along a stratified stellar profile.
The provided closure takes

\[
p(\rho,x)=p_0(x)[\rho/\rho_0(x)]^{\Gamma_1(x)},
\qquad \Gamma_1'=\Gamma_1''=0.
\]

The background \(\Gamma_1(x)\) can vary with material label.
Only its change under compression of a fixed element is set to zero.
This is an explicit nonlinear completion of the available MESA data, not a measured or tabulated nonlinear MESA EOS.

`quartic_pressure_density` evaluates the boxed integrand for any displacement gradient.
`pressure_self_coupling` integrates it for the zonal member of a single quadrupole multiplet and returns \(K_{0000}=24U_4[\xi_{20}]\).
The angular quadrature integrates the polynomial exactly up to floating-point error.
Radial derivatives use the existing second-order nonuniform-grid prescription.

## Complete self-gravity

The Newtonian gravitational energy in material coordinates is

\[
W[\xi]=-\frac G2\int d^3x\,d^3x'\,
\frac{\rho_0(x)\rho_0(x')}{|\boldsymbol d+\Delta\boldsymbol\xi|},
\qquad
\boldsymbol d=\boldsymbol x-\boldsymbol x',\quad
\Delta\boldsymbol\xi=\boldsymbol\xi(x)-\boldsymbol\xi(x').
\]

Taking four derivatives gives

\[
\boxed{
K^{\rm gravity}_{abcd}
=-\frac G2\int d^3x\,d^3x'\,\rho_0\rho_0'
\Delta\xi_a^i\Delta\xi_b^j\Delta\xi_c^k\Delta\xi_d^l
\,\partial_i\partial_j\partial_k\partial_l\frac1d.}
\]

For \(d>0\), the kernel is

\[
\partial_i\partial_j\partial_k\partial_l\frac1d
=\frac1{d^5}\left[
105\hat d_i\hat d_j\hat d_k\hat d_l
-15\sum_{6}\delta_{ij}\hat d_k\hat d_l
+3\sum_{3}\delta_{ij}\delta_{kl}
\right].
\]

The sums include the six different choices of the delta pair and the three different pairings of four indices.
For one combined displacement this reduces to

\[
\boxed{
W_4[\xi]=-\frac G{16}\int d^3x\,d^3x'\,
\frac{\rho_0\rho_0'}{d^5}
\left[35(\hat{\boldsymbol d}\cdot\Delta\boldsymbol\xi)^4
-30(\hat{\boldsymbol d}\cdot\Delta\boldsymbol\xi)^2|\Delta\boldsymbol\xi|^2
+3|\Delta\boldsymbol\xi|^4\right].}
\]

For smooth displacements, \(\Delta\xi=O(d)\), so the coincidence singularity is integrable.
A measure-zero coincident quadrature sample contributes zero in the low-level discrete helper.
Nearby pairs are never softened.
This pair-potential calculation contains the full perturbed self-gravity contribution.
No Cowling approximation is made.

## Exact common-orientation average for one quadrupole multiplet

For one radial multiplet the only rotationally invariant homogeneous quartic polynomial of a real three-dimensional STF tensor is \([\operatorname{tr}(U^2)]^2\).
Indeed, the Cayley-Hamilton identity gives \(\operatorname{tr}(U^4)=[\operatorname{tr}(U^2)]^2/2\).
Consequently the rotational fourth moment of any unit STF tensor, expressed in the five-dimensional orthonormal basis, is

\[
\langle u_\alpha u_\beta u_\gamma u_\delta\rangle_{SO(3)}
=\frac{\delta_{\alpha\beta}\delta_{\gamma\delta}
+\delta_{\alpha\gamma}\delta_{\beta\delta}
+\delta_{\alpha\delta}\delta_{\beta\gamma}}{35},
\qquad u_\alpha u_\alpha=1.
\]

To evaluate a pair, fix its two radial directions and write its relative displacement as \(\Delta\xi_i=D_{i\alpha}u_\alpha\).
Define \(C_{ij}=D_{i\alpha}D_{j\alpha}\) and \(\hat d_i=d_i/d\).
The common-orientation average of the contracted fourth-derivative kernel is

\[
\frac{
315(\hat d_iC_{ij}\hat d_j)^2
-90(\hat d_iC_{ij}\hat d_j)\operatorname{tr}C
-180\hat d_i(C^2)_{ij}\hat d_j
+9(\operatorname{tr}C)^2+18\operatorname{tr}(C^2)
}{35d^5}.
\]

The common angular integral contributes \(8\pi^2\).
The remaining angular variable is the cosine \(\mu\) between the two radii.
The implementation sets \(\mu=1-2t^2\), with \(0<t<1\), so that \(|d\mu|=4t\,dt\) cancels the integrable angular endpoint singularity when the two radii coincide.
The two radial integrations use positive trapezoidal weights on the supplied profile.
This reduction requires one shared radial multiplet.
It cannot be used to replace all mixed-radial quartic invariants by one scalar.

An independent analytic check uses an affine displacement with radial and horizontal functions \(2r\) and \(r\).
For any spherical density profile, the exact gravitational fourth derivative is

\[
K^{\rm gravity}_{0000}=\frac{45}{14\pi^2}W_0.
\]

Since \(W_0<0\), gravity alone has a negative quartic coefficient in this example.
A stabilizing total quartic therefore requires the matched pressure and gravity terms, not a sign assigned to gravity by hand.

## Matching and boundedness

For the single radial multiplet define \(K_{0000}\) by the zonal component just matched.
Rotational symmetry then fixes every four-component coefficient as

\[
K_{\alpha\beta\gamma\delta}
=\frac{K_{0000}}3
(\delta_{\alpha\beta}\delta_{\gamma\delta}
+\delta_{\alpha\gamma}\delta_{\beta\delta}
+\delta_{\alpha\delta}\delta_{\beta\gamma}),
\qquad
V_4=\frac{K_{0000}}{24}(u_\alpha u_\alpha)^2.
\]

A strictly positive \(K_{0000}\) makes \(V_2+V_3+V_4\) coercive in this retained stellar space.
The cubic terms cannot dominate at large amplitude.
The same statement holds after adding a finite externally imposed quadrupolar tidal field, whose potential is at most quadratic in these mode coordinates.
It does not extend to orbital separation approaching zero.

The bound on the cubic invariant is

\[
|\operatorname{tr}(U^3)|\leq\frac{\|u\|^3}{\sqrt6}.
\]

Consequently the isolated single-multiplet polynomial obeys

\[
V_2+V_3+V_4\geq
\frac{\omega^2}{2}\|u\|^2
-\frac{|\kappa|}{6\sqrt6}\|u\|^3
+\frac{K_{0000}}{24}\|u\|^4.
\]

Completing the quadratic in \(\|u\|\) after factoring out \(\|u\|^2\) proves that \(V\geq0\) if \(\kappa^2\leq18\omega^2K_{0000}\).
The origin is the unique global minimum when that inequality is strict.
The stronger sufficient condition \(\kappa^2<16\omega^2K_{0000}\) makes the derivative along every nonzero radial ray positive, excluding all additional stationary points.
At equality in the latter condition, the extremal cubic ray has a double stationary root, so strict inequality matters.
For the delivered archive, \(\kappa=-6208.936498366108\), \(\omega=7.039505725613217\), and \(\kappa^2/(\omega^2K_{0000})=1.08270921243\).
Both strict criteria therefore hold for the isolated retained polynomial.

For the delivered fixed-\(\Gamma_1\) f-mode model, the source-grid match gives

| Contribution | Canonical \(K_{0000}\) |
|---|---:|
| Pressure | 749535.7733715158 |
| Self-gravity | -31016.7495297448 |
| Total | 718519.0238417710 |

The canonical units have \(G=M_\odot=R_\odot=1\), and \(u\) has dimension \(M^{1/2}L\).
Thus \(K_{abcd}\) has dimensions energy divided by \(u^4\).
The archive records the stellar fingerprint, selected radial order, EOS closure and quadrature size.
`docs/quartic-matching-convergence.json` records the actual discretization comparisons.
Refining an interpolation of the existing profile checks quadrature and differentiation sensitivity.
It does not create independent stellar-structure information.

For the linear quadrupole \(Q=cU\), where `star.coupling` supplies the existing canonical coefficient \(c\), the same quartic is

\[
V_4=\frac{K_{0000}}{24c^4}(Q_{ij}Q_{ij})^2.
\]

The physical quadrupole still contains its existing quadratic displacement contribution.
The material-coordinate mass quadrupole is exactly quadratic in \(\xi\), so no cubic quadrupole term appears merely because the intrinsic fluid potential is extended to fourth order.
Keeping the same quadratic quadrupole in the observable, tidal force and orbital backreaction preserves the Hamiltonian energy-exchange identity.

## Retained modes and omitted responses

The delivered match is a direct Galerkin restriction to the complete f-mode multiplet.
Other radial or angular modes are set to zero in the energy, not integrated out.
Quadratic mode forcing can excite \(\ell=0\) and \(\ell=4\) modes, which affect the full stellar response at the same perturbative orders relevant to quartic theory.
The delivered f-mode model should therefore not be described as a complete stellar response through third order in the external tidal field.

For example, consider omitted stable canonical modes \(z_A\), with a potential containing

\[
\frac12\Omega_A^2z_A^2+\frac12K_{Aij}z_Au_iu_j.
\]

In a static elimination, their stationary values are \(z_A=-K_{Aij}u_iu_j/(2\Omega_A^2)\).
Substitution produces an additional quartic term

\[
\Delta V_4=-\frac18\sum_A\frac{(K_{Aij}u_iu_j)^2}{\Omega_A^2},
\]

\[
K^{\rm eff}_{ijkl}=K^{\rm direct}_{ijkl}
-\sum_A\frac{
K_{Aij}K_{Akl}+K_{Aik}K_{Ajl}+K_{Ail}K_{Ajk}}
{\Omega_A^2}.
\]

Dynamical elimination instead contains frequency-dependent propagators and cannot generally be represented by that local coefficient near resonance.
Neither of these omitted-mode corrections has been included in the delivered f-mode archive.
The general solver accepts a full symmetric composite-index quartic tensor when such a calculation is supplied.

## Physical validity and references

Positive quartic coefficients can remove the artificial large-amplitude runaway of a cubic polynomial.
They do not establish accuracy at large material strain, near trajectory crossing, near disruption, or outside the retained mode subspace.
The density map must retain \(J>0\), and displacement-gradient diagnostics remain relevant after the quartic extension.
A negative matched quartic should be reported as a failure of quartic coercivity, not replaced by its absolute value.

The material energy and mode expansion follow the framework of Schenk et al., *Nonlinear mode coupling in rotating stars and the r-mode instability in neutron stars*, [arXiv:gr-qc/0101092](https://arxiv.org/abs/gr-qc/0101092).
The formulas above are direct fourth variations with the package's real canonical-coordinate convention.
Yu et al., *Beyond the linear tide*, [arXiv:2211.07002](https://arxiv.org/abs/2211.07002), discuss the artificial cubic-potential runaway in Appendix B and include perturbed self-gravity in four-mode coupling in Appendix D.
Their phase-space amplitudes and coupling conventions differ from the canonical real coordinates used here.
The sign and factorials of their tabulated coefficients must not be copied without that conversion.
