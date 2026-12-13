# Cubic pressure coupling audit

The material internal energy is

\[
U[\xi]=\int d^3x\,\rho_0 u(\rho_0/J,s_0,X_0),\qquad
J=\det(I+\nabla\xi).
\]

Entropy and composition are carried by each fluid element. Defining
\(F(J)=\rho_0u(\rho_0/J,s_0,X_0)\), its derivatives at equilibrium are

\[
F'=-p_0,\quad F''=p_0\Gamma_1,\quad
F'''=-p_0[\Gamma_1(\Gamma_1+1)+\Gamma_1'],
\qquad \Gamma_1'=\left(\partial\Gamma_1/\partial\ln\rho\right)_{s,X}.
\]

With \(A_a{}^i{}_j=\partial_j\xi_a^i\), \(d_a=\operatorname{tr}A_a\), and
\(U_3=\tfrac16\sum_{abc}K^p_{abc}q_aq_bq_c\), expanding the determinant gives

\[
K^p_{abc}=-\int d^3x\,p_0\left[
((\Gamma_1-1)^2+\Gamma_1')d_ad_bd_c
+(\Gamma_1-1)\{d_a\operatorname{tr}(A_bA_c)
+d_b\operatorname{tr}(A_cA_a)+d_c\operatorname{tr}(A_aA_b)\}
+\operatorname{tr}(A_aA_bA_c)+\operatorname{tr}(A_aA_cA_b)
\right].
\]

The expression includes repeated indices without additional factorials.
It agrees with Schenk et al., Eq. (4.20), under
\(K^p=-2\kappa^p_{\rm Schenk}\) for identical eigenfunctions. Their coefficient
is the projection of the quadratic acceleration. Dimensionless or complex
amplitude conventions require their additional normalization factors.
Reference: [Schenk et al., arXiv:gr-qc/0101092](https://arxiv.org/abs/gr-qc/0101092),
Eqs. (4.14), (4.20), and Appendix J.

The implemented radial matcher accepts physical displacement per canonical
coordinate. Harmonics satisfy \(\int Y_{2m}Y_{2m'}d\Omega=\delta_{mm'}\).
For \(T_{20}=\operatorname{diag}(-1,-1,2)/\sqrt6\), its result is

\[
k_{nmp}=\sqrt6 K^p_{(n0)(m0)(p0)},\qquad
V_3^p=\frac16\sum_{nmp}k_{nmp}\operatorname{tr}(U_nU_mU_p).
\]

No eigenfunction normalization is inferred inside the matcher. If the modal
coordinates are dimensionless and eigenfunctions have length units,
\(K^p\) has energy units. For canonical coordinates, the eigenfunctions and
coefficient carry the corresponding inverse powers of the canonical unit.
Under an eigenfunction rescaling, each coefficient scales by the product of
its three eigenfunction factors.

## Evaluation and model requirements

For \(Y=c\,n^TTn\), \(c=\sqrt{15/(8\pi)}\), set
\(P=I-nn^T\), \(g=2cPTn\), and
\(H=2c[PTP-(n^TTn)P]\). For radial functions \(u,v\),

\[
\nabla\xi=u'Ynn^T+v'gn^T+\frac{u-v}{r}ng^T
+\frac{uY}{r}P+\frac vrH,
\quad \nabla\cdot\xi=(u'+2u/r-6v/r)Y.
\]

The four angular matrices multiplying \(u',v',u/r,v/r\) are contracted once.
Their cubic invariants have angular polynomial degree at most twelve.
Eight Gauss-Legendre nodes and sixteen uniform azimuths integrate them exactly
up to floating-point roundoff. Radial derivatives use second-order nonuniform
finite differences. Radial integration uses positive trapezoidal weights.
The returned tensor is explicitly symmetric under all mode permutations.

Both \(\Gamma_1\) and \(\Gamma_1'\) are required. An explicit caller-supplied
zero derivative is a local constant-Gamma closure. A derivative along the
background radial profile generally differs from the derivative at fixed
entropy and composition. The closure cannot be inferred from a linear Love
number, overlap, or eigenfrequency.

Repeated radii are rejected with a message explaining the interface issue.
An upstream model converter may merge identical one-sided data explicitly.
Discontinuous interfaces require resolved one-sided smooth segments and a sum
of segment integrals. No derivative is silently taken across duplicate radii.
The calculation integrates only the supplied radial interval. Free-surface
stellar applications require a consistent surface treatment, ordinarily
\(p_0(R)=0\), and adequate radial convergence.

This module supplies only the pressure contribution. The fluid coupling also
requires self-gravity. Its use assumes adiabatic material motion, an invertible
map \(J>0\), and sufficiently small displacement gradients for cubic truncation.

## Verification evidence

An independent preliminary audit evaluated 120 mixed third derivatives of the
exact determinant-based internal energy using 90-digit decimal arithmetic
with a step of \(10^{-12}\). It covered general nonsymmetric gradients,
repeated mode indices, \(p=\rho^2\), \(p=\rho^{5/3}\), and
\(p=\rho^2+\tfrac23\rho^{5/3}\). The largest scaled difference from the
analytic formula was \(6.5047\times10^{-23}\). These are high-precision finite
differences, not a claim of exact symbolic equality.

The committed tests in `tests/test_nonlinear_pressure.py` reproduce independent
checks relevant to the actual matcher:

- An affine trace-free displacement gives the analytic sign, normalization,
  trilinear scaling, and mode-permutation symmetry.
- A compressible field tests all Gamma terms, including an explicit nonzero
  density derivative.
- A smooth cubic displacement on progressively refined nonuniform radial
  grids converges toward its analytic continuum integral.
- An 80-digit mixed finite difference of the exact material energy for a
  variable-Gamma EOS mixture checks the implemented mixed-mode coefficient.
  It uses a separately derived Cartesian displacement gradient.
- Validation checks reject missing EOS derivatives, duplicate interfaces,
  nonfinite or complex profiles, and inconsistent shapes.

Run the focused checks from the project root with
`python -m unittest discover -s tests -p test_nonlinear_pressure.py -v`.

## Supplied 0.15 solar-mass model: source and grid checks

The recovered MESA file and the portable GYRE background both have 383 radial
points, beginning at the center. The retained radial orders are 0 through 10.
The source file is `PerTDE-main/star-files/MAMS0p15Msun/MAMS0p15Msun.mesa`,
SHA-256 `32c7b95474f1cd9cfc04c9748d0d4ada43c39132e9df07ef4034827e1468ed06`.
Direct comparison to the raw text file gave:

| Comparison | Result |
| --- | ---: |
| Recovered pressure versus raw pressure in code units, maximum relative difference | 4.44e-16 |
| Recovered Gamma1 versus raw Gamma1 | Identical |
| Raw MESA density interpolated to portable grid versus portable density, maximum relative difference | 6.56e-16 |
| Same density comparison, RMS relative difference | 1.90e-16 |
| Integrated mass difference between those density profiles, divided by stellar mass | 8.16e-17 |
| Portable density mass integral divided by header mass, minus one | 3.30e-6 |
| Surface pressure divided by central pressure | 9.54e-12 |

The cgs conversions used were
\(\rho_{\rm code}=\rho_{\rm cgs}R_\odot^3/M_\odot\) and
\(p_{\rm code}=p_{\rm cgs}R_\odot^4/(GM_\odot^2)\), with the package's unit
constants. The MESA format-101 pressure, density, and Gamma1 columns are
zero-based columns 4, 6, and 9, respectively. These checks establish that the
pressure and density supplied to the two matchers describe the same tabulated
background for this demonstration model.

The matching wrapper uses physical canonical eigenfunctions
\(f_n=\operatorname{phase}(D_n)\xi_{r,n}/\sqrt{M N_n}\) and the corresponding
horizontal function. It adds pressure and gravity in the same
\(\sqrt6 K_{000}\) convention. The fixed-Gamma completion explicitly supplies
\(\Gamma_1'=0\) for each material element. Spatial variation of Gamma1 is
retained. This is an assumed nonlinear EOS completion, not a measurement of
the missing MESA adiabatic derivative.

On the supplied grid, the f-mode self-coupling is

\[
k^p_{fff}=-5986.79068751554,\qquad
k^g_{fff}=-222.145810850566,\qquad
k_{fff}=-6208.93649836611.
\]

All values use the canonical code-unit convention. A fresh full eleven-mode
calculation agrees exactly with the stored `all-fixed-gamma` coefficient
array. The full tensor has Frobenius norm \(3.90639711000504\times10^9\).

The following sensitivity check keeps the original canonical normalization
fixed. Decimation keeps every second, third, or fourth supplied point and
always retains both endpoints. Subdivision samples shape-preserving cubic
interpolants of the same density, pressure, Gamma1, and eigenfunction arrays.
The pressure and gravity integrals are both recomputed on each resulting grid.

| Grid operation | Points | Total f coefficient | Signed f change | Full tensor relative Frobenius change |
| --- | ---: | ---: | ---: | ---: |
| Supplied grid | 383 | -6208.936498 | 0 | 0 |
| Decimate by 2 | 192 | -6210.506653 | +0.02529% | 0.24806% |
| Decimate by 3 | 129 | -6212.969649 | +0.06496% | 0.65974% |
| Decimate by 4 | 97 | -6217.159702 | +0.13244% | 1.23936% |
| Subdivide each cell by 2 using PCHIP | 765 | -6208.393427 | -0.008747% | 0.06198% |
| Subdivide each cell by 4 using PCHIP | 1529 | -6208.248676 | -0.01108% | 0.07750% |
| Subdivide each cell by 8 using PCHIP | 3057 | -6208.211390 | -0.01168% | 0.08138% |

Signed f change means \((k_{fff}^{\rm changed}-k_{fff}^{\rm supplied})/
k_{fff}^{\rm supplied}\). The tensor metric is
\(\|k^{\rm changed}-k^{\rm supplied}\|_F/\|k^{\rm supplied}\|_F\), avoiding
misleading relative errors of individual coefficients near zero. The largest
absolute decimation changes occur in the p10 self-coupling. At eightfold
subdivision, the pressure and gravity f coefficients change by -0.009991%
and -0.05716%, respectively. Their full-tensor relative changes are 0.08138%
and 0.09992%.

As a response-weighted check, the intrinsic-cubic contribution alone to the
static quadratic response is

\[
\lambda^{(2)}_{\rm cubic}
=\sum_{nmp}k_{nmp}\frac{c_n}{2\omega_n^2}
\frac{c_m}{2\omega_m^2}\frac{c_p}{2\omega_p^2}
=-5.95577630992032\times10^{-7}
\]

for all eleven modes. It changes by +0.02367% under twofold decimation and
-0.01160% under eightfold subdivision. This number excludes the quadratic
mass-quadrupole vertex and is not the complete quadratic tidal response.

These are sensitivity checks of a fixed tabulation. Interpolated subdivision
does not provide a separately resolved stellar model or new EOS information.
They must not be described as a measurement of the physical coefficient error.

## Independent quadratic consistency residual

The same material energy also supplies a useful lower-order cross-check
against the saved linear spectrum. For each canonical eigenfunction, the
pressure Hessian was independently evaluated as

\[
H^p_{nn}=\int p r^2\left[
(\Gamma_1-1)(f'+2f/r-6h/r)^2+(f')^2
+12h'(f-h)/r+2f^2/r^2-12fh/r^2+30h^2/r^2
\right]dr.
\]

Its gravity partner was evaluated from
\(\int\rho\,\xi^i\xi^j\Phi_{0,ij}d^3x+
\int\rho\,\xi\cdot\nabla\delta\Phi\,d^3x\), with the quadrupolar Poisson
solution obtained by radial cumulative integrals. The comparison includes
the sampled modal norm, so interpolation-induced norm changes are divided out.

On the original grid the canonical norms equal unity. The relative residual
\((H^p_{nn}+H^g_{nn})/(\omega_n^2\|\xi_n\|_\rho^2)-1\) is -0.21485% for
the f mode and reaches -0.70226% for p10. Eightfold PCHIP subdivision changes
the f residual to -0.22276%, reduces the p10 residual to -0.00750%, and leaves
a largest absolute residual over the eleven modes of 0.31501%. The baseline
scalar virial residual \((3\int p\,d^3x+W)/|W|\) is -0.01333%.

These residuals record the finite profiles' compatibility with their saved
linear spectrum. Their remaining origin is not uniquely identified by these
checks. They are not removed by changing the saved frequencies or rescaling
the cubic coefficients. They also prevent interpreting the smaller
interpolation-sensitivity numbers as a physical accuracy certificate. A
stellar-model accuracy study should rerun the equilibrium and eigenmode
calculation at increased resolution, carry the needed EOS derivatives, and
repeat both the quadratic and cubic matching.
