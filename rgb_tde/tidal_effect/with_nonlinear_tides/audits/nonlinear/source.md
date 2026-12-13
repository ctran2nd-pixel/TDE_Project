# Nonlinear source and response audit

Auditor scope: the material mass quadrupole, external nonlinear driving,
canonical normalization, quadratic response and retained angular sectors.

## Definitions and factors

Use the undeformed material position x and physical position y=x+xi.
Mass conservation is rho(y) d^3y = rho_0(x) d^3x. For a spherical background
with the center of mass fixed, the physical STF mass quadrupole is exactly

\[
Q_{ij}=2\int dm\,x_{\langle i}\xi_{j\rangle}
       +\int dm\,\xi_{\langle i}\xi_{j\rangle}.
\]

With real material eigenfunctions and xi=sum_a q_a xi_a, define

\[
A_{a,ij}=2\int dm\,x_{\langle i}\xi_{a,j\rangle},\qquad
B_{ab,ij}=2\int dm\,\xi_{a,\langle i}\xi_{b,j\rangle}.
\]

Then Q=Aq+Bqq/2. The tidal potential energy is +E:Q/2, where
E=Hessian(Phi_external). Its mode force is

\[
F_a^{\rm tide}=-\tfrac12 A_a:E-\tfrac12\sum_b B_{ab}:E\,q_b.
\]

The same B must appear in the physical quadrupole and in this force. It
also enters the orbital force through the physical Q. Keeping only a
cubic internal potential does not give the complete quadratic response.
The factor 1/2 in the B-dependent force follows from differentiating a
symmetric sum over both mode indices.

An independent reference is Weinberg et al., *Nonlinear Tides in Close
Binary Systems*, [arXiv:1107.0946](https://arxiv.org/abs/1107.0946), equations
(2), (3), (9) and (13). Their complex phase-space amplitudes have a
different normalization, so their numerical coefficients cannot be
inserted directly into this code.

## The exact angular integral used in the code

The code basis obeys T_a:T_b=delta_ab. The normalized real harmonic is

\[
Y_{2a}=\sqrt{15/(8\pi)}\,T_a^{ij}n_i n_j.
\]

Let f_n and h_n be canonical radial and horizontal eigenfunctions, so
xi_na=f_n n Y_2a+h_n grad_Omega Y_2a. For the existing model archive,

\[
f_n=\frac{\operatorname{phase}(D_n)\,\mathrm{xi\_r}_n}{\sqrt{M N_n}},\qquad
h_n=\frac{\operatorname{phase}(D_n)\,\mathrm{xi\_h}_n}{\sqrt{M N_n}},
\]

where phase(0)=+1. The integration coordinate s=R star.r is physical
radius in code units. No division by the linear tidal overlap is needed.

The angular identity is

\[
\int d\Omega\,\xi_{na,\langle i}\xi_{mb,j\rangle}
=\frac{4 f_n f_m+6(f_n h_m+h_n f_m)+30h_nh_m}{7}
  [T_aT_b]_{\langle ij\rangle}.
\]

Consequently the canonical convention in nonlinear.py is

\[
Q_2=\sum_{nm}\beta_{nm}[U_nU_m]_{\rm STF},\qquad
\beta_{nm}=\int ds\,\frac{\rho_0s^2}{7}
 [4f_nf_m+6(f_nh_m+h_nf_m)+30h_nh_m].
\]

Here U_n=sum_a u_na T_a has unit canonical inertia. The angular integral
is exact. The code applies the same trapezoidal radial discretization as
the linear model conversion and preserves repeated interface coordinates.
The resulting beta is dimensionless in physical units.

## Canonical potential and derivatives

The module stores symmetric kappa_nmp and beta_nm with

\[
V_3=\frac16\sum_{nmp}\kappa_{nmp}\operatorname{tr}(U_nU_mU_p),\qquad
V_{{\rm tide},2}=\frac12E:Q_2.
\]

The canonical gradients are

\[
\frac{\partial V_3}{\partial u_{na}}
=\frac12\sum_{mp}\kappa_{nmp}\operatorname{tr}(T_aU_mU_p),
\]

\[
\frac{\partial V_{{\rm tide},2}}{\partial u_{na}}
=\sum_m\beta_{nm}\operatorname{tr}(T_a E U_m).
\]

Both enter pdot with a minus sign. The cubic potential contains no new
kinetic term in these nonrotating Newtonian material coordinates.
Coefficients are stored with their convention and a SHA-256 fingerprint
of the mass, radius, mode order, frequencies, norm, overlap and supplied
radial profiles. The loader rejects a different model or mode selection.
Intrinsic kappa must be supplied explicitly, or derived separately.

## Quadratic response check

For one ordinary real coordinate, write

\[
V=\tfrac12 k q^2+\tfrac16 Kq^3,\qquad Q=Aq+\tfrac12Bq^2,
\qquad k=I\omega^2.
\]

The stable static branch has

\[
Q(E)=-\frac{A^2}{2k}E
+\left[-\frac{KA^3}{8k^3}+\frac{3BA^2}{8k^2}\right]E^2+O(E^3).
\]

The B coefficient contains two source-force permutations and the
observable correction. This gives a simple independent factor check.
For a single isotropic STF multiplet in the code convention, the
corresponding tensor response Q=-lambda E-lambda_2[E^2]_STF is

\[
\lambda=\frac{c^2}{2\omega^2},\qquad
\lambda_2=\frac{\kappa c^3}{8\omega^6}
          -\frac{3\beta c^2}{4\omega^4}.
\]

Equivalently, if X=cU, the intrinsic coefficient is kappa_X=kappa/c^3
and Q=X+(eta/2)[X^2]_STF with eta=2 beta/c^2. Then
lambda_2=kappa_X lambda^3-(3/2)eta lambda^2. This rewriting is only valid
for nonzero c. The implemented canonical variables remain regular at c=0.

## Truncation and physical scope

Quadrupolar forcing excites polar angular sectors l=0,2,4 in the
second-order displacement. A quadrupole-only retained basis therefore
does not reconstruct the complete second-order density or displacement.
However, the linear mass-quadrupole overlap vanishes for l=0 and l=4,
so these sectors do not enter the mass quadrupole through O(E^2) for
initially unexcited modes under pure quadrupolar forcing. The retained
radial l=2 basis can still be incomplete, and that error needs a mode-set
convergence study.

Parametric daughter networks, saturation and the complete amplitude-
squared frequency shift require additional sectors and/or fourth-order
fluid energy. A cubic truncation is not a globally bounded stellar
potential. It must remain a weakly nonlinear model. It supplies no
physical viscosity, heating or disruption calibration.

For the implemented conservative truncation, the internal energy must
include V_3. Its work identity remains dE_star/dt=-E:dot(Q_physical)/2.
This identity also tests the B-dependent force and observable together.

## Independent checks performed

* Sixty random angular tensor/eigenfunction combinations were integrated
  independently with Gauss-Legendre polar and uniform azimuthal
  quadrature. The maximum absolute error in the analytic beta angular
  identity was 1.78e-14.
* A three-radial-mode random symmetric fixture compared both canonical
  gradients against centered finite differences of their potentials.
  Maximum absolute errors were 5.43e-11 for V_3 and 6.80e-11 for the
  nonlinear tidal potential, with a step of 1e-5.
* An explicit triple loop of matrix traces agreed with intrinsic_energy
  to 1.17e-15, independently of its homogeneous-potential implementation.
* Beta was exactly unchanged after simultaneously multiplying the
  eigenfunctions and overlap by -2 and the norm by 4.
* A pickle-free NPZ round trip retained both coefficient arrays exactly.
  Batch operators returned their documented shapes.
* For A=1.7, B=0.9, K=-0.4 and k=2.3, direct Newton solutions of the
  static equilibrium approached the predicted quadratic coefficient
  0.20457076518451553. The coefficient error halved as E was halved,
  consistent with the omitted O(E^3) response.

The persistent nonlinear regression suite is owned by the independent
numerical auditor and extends these checks to coupled orbital dynamics.

## Integration cross-review and sampled deformation checks

The integrated system, diagnostics, initialization and integration modules
were independently reviewed. The intrinsic and tidal gradients, common
physical quadrupole in orbital backreaction, cubic internal energy,
equilibrium Hessian and differentiated adiabatic initial momentum have
consistent signs and factors. The rotating-pattern generator and double
commutator in circular initialization also have the expected sign.

The new validity.py measures the sampled largest singular value of the
full material gradient and the sampled minimum determinant of I+grad(xi).
It differentiates the original radial profiles, separately across repeated
interfaces, before selecting radial samples. Angular derivatives are
analytic for the retained l=2 eigenfunctions. The output is explicitly a
sampled estimate, with no automatic stopping event or continuous bound.

Five focused validity tests pass. They include an independent Cartesian
finite difference of a nonaffine material displacement, finite affine
maps with exact singular norms and Jacobian determinants, a negative
Jacobian case, eigenfunction rescaling and interface-side checks, and
empty-mode/invalid-input cases. These checks verify the implementation,
not the physical adequacy of any particular mode truncation.
