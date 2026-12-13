# Independent quartic audit

The extension uses the fourth variation of the same material-coordinate energy as the cubic solver.
It adds a cubic modal force and retains the exact quadratic material mass quadrupole.
No positive term is inserted solely to stabilize the integration.

The canonical mode coordinates in the code have unit inertia and are denoted by `u[n,a]`.
Flattening the radial index and the five STF components in C order gives the indices of the quartic tensor.
Its potential, gradient and Hessian are

\[
V_4=\frac1{24}K_{abcd}u_a u_b u_c u_d,
\qquad
\partial_a V_4=\frac16K_{abcd}u_bu_cu_d,
\qquad
\partial_a\partial_b V_4=\frac12K_{abcd}u_cu_d.
\]

These factors follow from full permutation symmetry.
The force is the negative gradient.
The separate cubic and quartic energy routines use their respective Euler factors, three and four.

## Internal-energy fourth variation

For the material map \(y=x+\xi\), let \(A^i{}_j=\partial_j\xi^i\), \(\theta=\operatorname{tr}A\), and \(t_k=\operatorname{tr}(A^k)\).
The determinant is exactly

\[
J=1+\theta+\frac12(\theta^2-t_2)
  +\frac16(\theta^3-3\theta t_2+2t_3).
\]

Define \(\Gamma_1'=\partial\Gamma_1/\partial\ln\rho\) and \(\Gamma_1''=\partial^2\Gamma_1/\partial(\ln\rho)^2\), at fixed material entropy and composition.
For \(f(J)=\rho_0 u(\rho_0/J)\), direct thermodynamic differentiation gives

\[
f^{(4)}(1)=p_0\left[
\Gamma_1(\Gamma_1+1)(\Gamma_1+2)
+3(\Gamma_1+1)\Gamma_1'+\Gamma_1''
\right].
\]

Combining the determinant terms with the Taylor expansion of \(f\) yields

\[
\begin{aligned}
U_4=\frac1{24}\int d^3x\,p_0\big[&
\{\Gamma_1^3-3\Gamma_1^2+3\Gamma_1
+3(\Gamma_1-1)\Gamma_1'+\Gamma_1''\}\theta^4\\
&+6\{\Gamma_1(\Gamma_1-2)+\Gamma_1'\}\theta^2t_2
+3\Gamma_1t_2^2+8\Gamma_1\theta t_3\big].
\end{aligned}
\]

The code requires both derivatives explicitly.
A spatial derivative along a stratified background is not an adiabatic density derivative.
The runnable closure sets both derivatives to zero separately at every material element and records this assumption.

The independent pressure test differentiates an exact two-component material EOS with nonzero \(\Gamma_1'\) and \(\Gamma_1''\).
It evaluates the determinant directly in 90-digit arithmetic and agrees with the fourth-order density.
This check does not use the production determinant-invariant expansion.

## Complete self-gravity

Let \(d=x-x'\) and \(\Delta\xi=\xi(x)-\xi(x')\).
The fourth variation of the pair potential gives

\[
W_4=-\frac{G}{48}\iint d^3x\,d^3x'\,
\rho_0(x)\rho_0(x')\,
\Delta\xi^i\Delta\xi^j\Delta\xi^k\Delta\xi^l
\partial_i\partial_j\partial_k\partial_l\frac1{|d|}.
\]

Writing \(n=d/|d|\), its diagonal contraction is

\[
\Delta\xi^i\Delta\xi^j\Delta\xi^k\Delta\xi^l
\partial_{ijkl}\frac1{|d|}
=\frac{105(n\cdot\Delta\xi)^4
-90(n\cdot\Delta\xi)^2|\Delta\xi|^2
+9|\Delta\xi|^4}{|d|^5}.
\]

The relative displacement makes the coincident-pair singularity locally integrable for smooth fields.
The production matcher analytically averages the common pair orientation for one complete radial multiplet.
It integrates the remaining two radii and relative angle without a Cowling approximation.

Three independent checks constrain its sign and normalization.
The pair kernel agrees with a 90-digit fourth difference of the exact Newtonian pair potential.
A homologous deformation of an arbitrary finite mass cloud reproduces \(W(q)=W_0/(1+q)\), hence \(K_{aaaa}=24W_0\).
An affine quadrupolar deformation of a spherical profile gives an analytic continuum benchmark.
For \(\xi=\nabla(r^2Y_{20})\) in the code's normalized harmonic convention,

\[
K_{0000}^{\rm gravity}=\frac{45}{14\pi^2}W_0.
\]

The numerical spherical matcher approaches this result under radial refinement.
Because \(W_0<0\), this particular quartic gravity contribution is negative.
Positivity must be assessed for the total pressure-plus-gravity coefficient.

## Rotation symmetry and mode truncation

For one STF tensor, \(\operatorname{tr}(U^4)=\tfrac12[\operatorname{tr}(U^2)]^2\).
One complete radial multiplet therefore has

\[
V_4=\frac{K_{0000}}{24}\left(\sum_{a=1}^5 u_a^2\right)^2.
\]

The stellar profile matcher deliberately supports one radial multiplet.
It rejects a multi-radial input rather than inferring unsupported cross-couplings.
The general solver accepts a dense tensor over all retained radial and angular indices.
Its independent two-multiplet fixture contains the three mixed invariants
\(\operatorname{tr}(A^2)\operatorname{tr}(B^2)\),
\([\operatorname{tr}(AB)]^2\), and
\(\operatorname{tr}(A^2B^2)\).
These terms cannot all be reconstructed from an all-\(m=0\) calculation.

The matched coefficients describe a direct restriction to the retained linear eigenfunctions.
Other radial and angular modes have not been integrated out.
Their elimination can change the effective quartic vertex and cannot be inferred from this direct restriction.

## Boundedness and physical validity

A nonzero real cubic polynomial is unbounded below when added to a quadratic potential on the unrestricted coordinate space.
A strictly positive quartic form makes the isolated stellar polynomial bounded below.
Adding fourth-order terms with arbitrary signs does not establish this property.

The single-multiplet report checks the invariant coefficient with a conservative allowance for tensor residuals.
For multiple multiplets, a positive symmetric-pair matrix supplies a sufficient certificate.
A negative directional quartic value supplies a valid unboundedness witness.
A negative symmetric-pair eigenvalue alone is inconclusive, since its eigenvector need not be a rank-one product of physical coordinates.
Positive samples also remain inconclusive.
The tests include the nonnegative polynomial \(\operatorname{tr}(A^2B^2)=\|AB\|_F^2\), whose pair matrix is indefinite, to prevent that false inference.

The build command also writes analytic certificates for the isolated single-multiplet polynomial to its JSON sidecar.
For \(V_2=\omega^2\|u\|^2/2\) and \(V_3=\kappa\operatorname{tr}(U^3)/6\), the STF bound \(|\operatorname{tr}(U^3)|\leq\|u\|^3/\sqrt6\) gives

\[
V\geq\|u\|^2\left[
\frac{\omega^2}{2}-\frac{|\kappa|\|u\|}{6\sqrt6}
+\frac{K_{0000}\|u\|^2}{24}\right].
\]

For \(K_{0000}>0\), completing this quadratic proves that \(\kappa^2<18\omega^2K_{0000}\) makes the origin the unique global minimum.
The stronger condition \(\kappa^2<16\omega^2K_{0000}\) makes every nonzero radial derivative positive and excludes all additional stationary points.
The build command uses these strict thresholds and does not issue either certificate for nonpositive \(K_{0000}\).
These threshold checks are analytic and refer only to the isolated retained polynomial.

This report concerns the isolated stellar polynomial.
The full point-mass binary energy retains its singularity at zero separation.
Polynomial boundedness also does not validate a large material displacement.
Strain, positive Jacobian, modal truncation, stellar profile resolution and multipole resolution remain separate requirements.

## Quadrupole, orbital force and capture diagnostics

The physical mass quadrupole in material coordinates is exactly

\[
Q_{ij}=2\int d^3x\,\rho_0 x_{\langle i}\xi_{j\rangle}
+\int d^3x\,\rho_0\xi_{\langle i}\xi_{j\rangle}.
\]

No new cubic quadrupole term is generated by extending the intrinsic energy to fourth order.
The interaction remains \(E_{ij}Q^{ij}/2\) at the retained monopole-quadrupole multipole order.
The orbital force, modal force and total energy all follow from this Hamiltonian.

The finite outgoing-phase estimate now includes the quartic internal energy.
At fixed nonnegative harmonic energy \(E_h\), define \(z_a=\omega_a u_a\).
Then \(\sum_a z_a^2\leq2E_h\), and Cauchy-Schwarz gives

\[
|V_4|\leq\frac1{24}
\left\|\frac{K_{abcd}}{\omega_a\omega_b\omega_c\omega_d}\right\|_F
(2E_h)^2.
\]

This bounds phase changes at fixed harmonic energies.
Those energies evolve under nonlinear mode coupling, so the estimate is not a guarantee of permanent capture.

## Verification records

The untouched package passed 58 baseline tests.
`quartic-baseline.txt` records that result.
The complete suite then passed 78 tests, including 20 new quartic tests, in 93.742 seconds.
`quartic-test-log.txt` records that final invocation.
The added suites independently test exact energy variations, modal and orbital gradients, the quartic Hessian, finite rotations, internal torque, integrated energy and angular momentum conservation, equilibrium initialization, outgoing-phase bounds, coefficient archives, invalid tensor rejection, and boundedness logic.
The final matcher also accepts a density interface with continuous displacement and rejects a horizontal displacement jump at the same interface.
Their numerical fixtures are explicitly synthetic.

The physical motivation is also discussed in Appendix B of Yu, Weinberg, Arras, Kwon and Venumadhav, *Beyond the linear tide*, MNRAS **519**, 4325 (2023).
Their four-mode terms partially cancel higher iterations of cubic interactions in their neutron-star example, and their Appendix D retains perturbed self-gravity.
The present implementation derives its coefficients directly from the material energy and does not transplant their numerical neutron-star coefficients.

Source https://academic.oup.com/mnras/article/519/3/4325/6889529
