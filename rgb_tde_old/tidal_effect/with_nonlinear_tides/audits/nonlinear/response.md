# Independent audit: normalization and nonlinear response

Audit scope: STF normalization, eigenfunction-to-canonical conversion, cubic variation, quadratic mass-quadrupole overlap, retarded response, and static matching. The derivation is in `docs/nonlinear-theory.md`. This audit was independent of the nonlinear implementation.

The code's `BASIS` is orthonormal under the full matrix contraction. Its displacement harmonic is \(s^{\mathsf T}B_\alpha s\), whose squared angular norm is \(8\pi/15\). Conversion to a unit-normalized real \(Y_{2\alpha}\) introduces \(\sqrt{15/(8\pi)}\). Reading `star.py`, `tensors.py`, `system.py`, `THEORY.md`, and the stellar converter confirmed that the existing canonical coefficient is

\[
c_n^2=\frac{32\pi}{15}MR^2D_n^2/N_n,
\qquad Q^{(1)}=\sum_n c_nU_n,
\qquad \ddot U_n+\omega_n^2U_n=-c_nE/2.
\]

The horizontal eigenfunction norm has coefficient six. The converter already uses this correct coefficient. No change to the old linear normalization is needed.

For the adopted API,

\[
V_3=\frac16\sum k_{nmp}\operatorname{tr}(U_nU_mU_p),\qquad
Q_{\rm phys}=\sum_nc_nU_n+\sum_{nm}\beta_{nm}\operatorname{STF}(U_nU_m),
\]

the extra canonical force is exactly

\[
-\frac12\sum_{mp}k_{nmp}\operatorname{STF}(U_mU_p)
-\sum_m\beta_{nm}\operatorname{STF}(EU_m).
\]

The fully symmetric cubic sum includes all ordered radial indices. The quadratic sum has no implicit one-half. Using these conventions consistently avoids the common factors of two and six.

The physical readout and the forcing must both include the quadratic quadrupole. In particular, for a single radial multiplet,

\[
\lambda=\frac{c^2}{2\omega^2},\qquad
\lambda_2=\frac{k c^3}{8\omega^6}-\frac{3\beta c^2}{4\omega^4}.
\]

Two of the three quadratic-quadrupole contributions to \(\lambda_2\) come from forcing. One comes from readout. A check that includes only the intrinsic cubic term cannot validate the full nonlinear tide.

## Numerical checks performed during the audit

The angular checks used 16-point Gauss–Legendre quadrature in \(\cos\theta\) and 32 equally spaced azimuths. Their integrands are finite-degree angular polynomials. Random tests used NumPy generator seed 932.

| Check | Cases | Maximum absolute discrepancy |
|---|---:|---:|
| \(B_\alpha:B_\beta=\delta_{\alpha\beta}\) | 25 | \(2.2\times10^{-16}\) |
| Linear quadrupole angular overlap | 5 | \(2.7\times10^{-15}\) |
| Tangential overlap equals three times radial overlap | 5 | \(1.2\times10^{-14}\) |
| Quadratic quadrupole angular identity in Eq. (7) | 250 | \(1.0\times10^{-14}\) |
| Cubic potential gradient against centered finite differences | 15 | \(5.5\times10^{-11}\) |

The cubic-gradient check used three radial multiplets, a symmetrized random coefficient tensor, all five angular coordinates, and finite-difference step \(10^{-5}\). It found
\(\partial V_3/\partial U_n=\tfrac12\sum_{mp}k_{nmp}\operatorname{STF}(U_mU_p)\).
Also verified \(\operatorname{tr}B_0^3=1/\sqrt6\), fixing \(k_{nmp}=\sqrt6K_{n0,m0,p0}\) when matching canonical eigenfields.

These angular and algebra checks establish normalization identities. They do not measure EOS accuracy, radial discretization convergence, or the accuracy of a stellar three-mode coefficient.

After `binary_tides/nonlinear.py` became available, an independent review confirmed that its `kappa` array stores the canonical \(k\) used above. Its intrinsic gradient, physical quadrupole, and tidal gradient follow the same convention. A mixed intrinsic/tidal potential finite-difference check on three retained radial modes and all five angular components gave a maximum discrepancy of \(6.4\times10^{-11}\). Rescaling the three supplied eigenfunctions by \((-3,2,-0.4)\), with the corresponding changes to \(N\) and \(D\), changed the computed \(\beta\) by at most \(1.1\times10^{-16}\) and \(c\) by \(6.9\times10^{-18}\). The computed quadratic quadrupole's trace was \(4.4\times10^{-16}\).

## Checks required of the integrated solver

1. Recover the old linear equations when both nonlinear arrays vanish.
2. Match finite-difference derivatives of the *same* Hamiltonian for orbital and mode forces.
3. Check a weak static field against the full \(\lambda_2\), including the factor three above.
4. For two-frequency forcing, retain the outgoing denominator \(\omega_n^2-(\omega_1+\omega_2+i0)^2\) and all three quadratic-quadrupole terms in Eq. (22).
5. Check covariance under generic three-dimensional rotations, with complete five-component multiplets.
6. Check energy and angular momentum conservation at tightened integration tolerances. Include \(V_3\) in stellar energy and the full quadrupole in interaction energy and backreaction.
7. Preserve regular canonical coordinates for zero or small linear overlaps. Avoid dividing by \(D_n\) or \(c_n\) in the dynamics or coefficient matcher.

## Corrections and limitations

The arXiv HTML for [2504.16025](https://arxiv.org/html/2504.16025v2) contains displayed normalization and sign inconsistencies in Eqs. (7), (8), (16), and (19)–(23). The action, mass-quadrupole definition, and explicit basis fix the implementation convention. `docs/nonlinear-theory.md` states the individual corrections.

The result \(\lambda_2=\kappa\lambda^3\) is restricted to the intrinsic cubic vertex. The physical mass quadrupole adds a source vertex and readout correction at the same order. Using a physical-quadrupole coordinate instead moves those terms into derivative interactions and does not remove the effect.

The current mode space is quadrupolar. Nonlinear excitation of radial or \(\ell=4\) modes, parametric daughter networks, rotation, damping, and saturation require a larger model. A pressure profile and a linear \(\Gamma_1\) profile do not determine the adiabatic derivative of \(\Gamma_1\). Setting that derivative to zero is an explicit material-polytrope closure.

Primary sources consulted: [Zhou et al.](https://arxiv.org/abs/2504.16025), [Schenk et al.](https://arxiv.org/abs/gr-qc/0101092), [Weinberg et al.](https://arxiv.org/abs/1107.0946), [Yu et al.](https://arxiv.org/abs/2211.07002).

## Second independent review of self-gravity matching

The new derivative-free reduction in `nonlinear_gravity.py` was checked independently of both its derivation and `tests/test_nonlinear_gravity.py`. The reference constructed complete Cartesian polynomial displacement fields and Poisson potentials, differentiated their Cartesian Hessians and third derivatives, contracted the unreduced local formula in Eq. (15) of the theory document, and integrated the resulting monomials exactly over a unit ball. No angular-reduction or derivative-free radial identity from the production routine entered this reference.

The background was \(\rho=(1-r^2)^2\). Three radial functions \(u_n=r(U_{n0}+U_{n1}r^2+U_{n2}r^4)\) used coefficient rows

\[
U=\begin{pmatrix}2&0.3&-0.11\\1.4&-0.2&0.09\\-0.8&0.17&0.06\end{pmatrix},
\qquad
V=\begin{pmatrix}1&-0.2&0.07\\0.7&0.15&-0.04\\-0.4&0.08&-0.02\end{pmatrix},
\]

where the horizontal functions use the same polynomial form with rows of \(V\). The leading coefficients obey \(U_{n0}=2V_{n0}\), so all displacement components are regular Cartesian polynomials. With \(C=\sqrt{5/(16\pi)}\), \(S=2z^2-x^2-y^2\), the reference displacement was

\[
\boldsymbol\Psi_n=C\left[
\frac{u_n-2v_n}{r^3}S\boldsymbol x
+\frac{v_n}{r}\nabla S\right].
\]

The exact angular and radial polynomial integration gave
\(k_{000}=-0.109915818611696\),
\(k_{012}=0.04127898539166236\), and
\(k_{222}=0.008557796371031863\).
All 27 entries were compared with production values:

| Radial points | Relative tensor Frobenius error | Error reduction |
|---:|---:|---:|
| 401 | \(1.1012756\times10^{-5}\) | — |
| 801 | \(2.7531656\times10^{-6}\) | 4.0000338 |
| 1601 | \(6.8829001\times10^{-7}\) | 4.0000081 |

This confirms both the non-affine, mixed-mode formula and the claimed second-order radial convergence.

The sharp boundary was checked separately by direct evaluation of the material pair kernel in Eq. (14). For the same three eigenfunctions with constant unit density, 4,194,304 uniform-ball pairs were generated with eight scrambled six-dimensional Sobol sequences, seeds 700–707. The direct pair estimates for \((k_{000},k_{012})\) were \((-2.432433,0.493059)\), compared with \((-2.436954,0.492932)\) from 4001-point radial integration. Their relative differences were 0.19% and 0.026%. Scatter of the mean across scrambles was \((0.01811,0.00365)\). This is a supplementary numerical consistency check with stochastic uncertainty, not a precision bound on the radial result.

The surface factor also follows analytically from a resolved density transition. The three perturbed-potential Hessians contribute \(+6\pi G R^2\rho_s^2u_au_bu_c\), while the third background-potential derivative contributes \(-2\pi G R^2\rho_s^2u_au_bu_c\), before the angular factor \(\int Y_{20}^3d\Omega\). Their sum is the \(+4\pi\) surface correction stated in the gravity audit. The same argument includes internal jumps by using the difference of the squared one-sided densities. This supports the interface cancellation in the derivative-free formula.

The gravity agent's six tests were reviewed. They cover two independent affine pair-energy benchmarks with finite surface density, one including an internal density jump, plus analytic non-affine local-potential matching and grid convergence. The Cartesian contraction above additionally checks the angular factors independently of that radial local-potential reference.

## Matcher normalization and nonlinear capture bound

`matching.canonical_eigenfunctions` returns
\(\xi_{r,h,n}\operatorname{phase}(D_n)/\sqrt{MN_n}\), multiplying unit-normalized \(Y_{2m}\). This is the physical displacement per canonical amplitude: the factor \(R\) in physical displacement cancels the \(R\) in \(\sqrt{MR^2N_n}\). Supplying the physical grid \(r=R\,\texttt{star.r}\) to the pressure and gravity matchers therefore has the correct length and mass normalization. Both outputs multiply \(\operatorname{tr}(U_nU_mU_p)/6\) and can be added directly.

The nonlinear endpoint bound in `examples/tidal_capture.py` has the correct factors. At fixed per-star harmonic energy \(E_h\), set \(t_n=\omega_n\|U_n\|_F\), so \(\sum_nt_n^2\le2E_h\). The triangle and Cauchy–Schwarz inequalities give

\[
\|Q_1\|_F\le\sqrt{4E_h\lambda},\qquad
\|Q_2\|_F\le2E_h
\left\|\frac{|\beta_{nm}|}{\omega_n\omega_m}\right\|_2,
\]

\[
|V_3|\le\frac{(2E_h)^{3/2}}6
\left\|\frac{k_{nmp}}{\omega_n\omega_m\omega_p}\right\|_F,
\qquad
|E_{\rm int}|\le\frac12\|E\|_F(\|Q_1\|_F+\|Q_2\|_F).
\]

At fixed total energy and harmonic energies, the upper orbital-energy bound must contain the actual endpoint \(V_3+E_{\rm int}\) and the positive bounds on their possible negative values. The implementation includes both, with no missing factor or duplicate cubic contribution. Harmonic energies are not conserved during nonlinear evolution, so this remains an endpoint constraint and does not imply permanent capture.
