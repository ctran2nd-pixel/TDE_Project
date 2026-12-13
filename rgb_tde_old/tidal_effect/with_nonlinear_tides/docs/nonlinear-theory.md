# Leading nonlinear quadrupole tides

This extension keeps the existing canonical coordinates, fixed spherical stellar backgrounds, and Newtonian monopole–quadrupole orbital interaction. It adds the cubic stellar potential and the quadratic dependence of the physical mass quadrupole on displacement. The retained modes have angular degree `l=2`, with all five angular components for every radial mode. This is a weak nonlinear mode truncation. Quadrupole–quadrupole gravity, other angular degrees, dissipation, nonlinear saturation, and disruption are outside this truncation.

The derivation below fixes the signs and normalization used by `binary_tides`. It extends the linear model in [Zhou et al., arXiv:2504.16025](https://arxiv.org/abs/2504.16025). General stellar three-mode interactions and nonlinear tidal forcing are treated by [Schenk et al., arXiv:gr-qc/0101092](https://arxiv.org/abs/gr-qc/0101092) and [Weinberg et al., arXiv:1107.0946](https://arxiv.org/abs/1107.0946). Coupling coefficients from different conventions require the normalization conversion below.

## 1. The physical quadrupole follows from mass conservation

Use material coordinates \(\boldsymbol x\), a Lagrangian displacement \(\boldsymbol\xi\), and the physical position

\[
\boldsymbol y=\boldsymbol x+\boldsymbol\xi(t,\boldsymbol x),\qquad
dm=\rho_0(\boldsymbol x)d^3x=\rho(t,\boldsymbol y)d^3y.
\]

Define the symmetric trace-free product by

\[
\operatorname{STF}(AB)=\frac{AB+BA}{2}-\frac{\operatorname{tr}(AB)}3\,\mathbf1
\]

for symmetric matrices. The spherical background has zero mass quadrupole. At a fixed stellar center of mass,

\[
\begin{aligned}
Q_{ij}
&=\int dm\,y_{\langle i}y_{j\rangle}\\
&=2\int d^3x\,\rho_0 x_{\langle i}\xi_{j\rangle}
  +\int d^3x\,\rho_0\xi_{\langle i}\xi_{j\rangle}.
\end{aligned}
\tag{1}
\]

This identity is exactly quadratic in the displacement. Its second term must be retained when computing a response through second order in the tidal field. The displacement can still be expanded in the *linear* eigenfunctions. Nonlinear eigenfunctions are not required to evaluate the third variation of the stellar energy.

## 2. The code's eigenfunction and canonical conventions

For one star, write \(x=r/R\), let \(\hat{\boldsymbol s}\) be its internal radial direction, and let \(B_\alpha\), \(\alpha=0,\ldots,4\), be `tensors.BASIS`. They obey

\[
B_\alpha:B_\beta=\delta_{\alpha\beta},\qquad
B_0=\frac{\operatorname{diag}(-1,-1,2)}{\sqrt6},\qquad
\operatorname{tr}(B_0^3)=\frac1{\sqrt6}.
\]

The stored dimensionless radial eigenfunctions are `xi_r` and `xi_h`. The pre-existing tensor amplitude \(q_n\) represents the physical displacement as

\[
\boldsymbol\xi(Rx,\hat{\boldsymbol s})
=R\sum_n\left[
\xi_{r,n}(x)(\hat{\boldsymbol s}^{\mathsf T}q_n\hat{\boldsymbol s})\hat{\boldsymbol s}
+\xi_{h,n}(x)\nabla_\Omega(\hat{\boldsymbol s}^{\mathsf T}q_n\hat{\boldsymbol s})
\right].
\tag{2}
\]

Here \(\nabla_\Omega(s^{\mathsf T}qs)=2[qs-(s^{\mathsf T}qs)s]\). This angular function is not a unit-normalized scalar spherical harmonic. The relevant identities are

\[
\int(s^{\mathsf T}qs)^2d\Omega=\frac{8\pi}{15}q:q,
\qquad
\int|\nabla_\Omega(s^{\mathsf T}qs)|^2d\Omega
=6\frac{8\pi}{15}q:q.
\]

Consequently the existing radial integrals are

\[
N_n=\frac{R^3}{M}\int_0^1\rho_0 x^2(\xi_{r,n}^2+6\xi_{h,n}^2)dx,
\qquad
D_n=\frac{R^3}{M}\int_0^1\rho_0 x^3(\xi_{r,n}+3\xi_{h,n})dx.
\tag{3}
\]

Set \(s_n=-1\) when \(D_n<0\), and \(s_n=+1\) otherwise. The canonical matrix and momentum are

\[
U_n=\sum_\alpha u_{n\alpha}B_\alpha
=s_n\sqrt{\frac{8\pi}{15}MR^2N_n}\,q_n,
\qquad P_n=\dot U_n.
\tag{4}
\]

Thus \(T=\tfrac12\sum_nP_n:P_n\). The existing nonnegative coefficient `Star.coupling` is

\[
c_n=\sqrt{\frac{32\pi}{15}MR^2\frac{D_n^2}{N_n}},
\qquad Q^{(1)}=\sum_n c_nU_n.
\tag{5}
\]

These definitions remain regular at \(D_n=0\). They must not be replaced by a coordinate transformation that divides by the tidal overlap.

For comparison with unit-normalized real harmonics,

\[
Y_{2\alpha}=\sqrt{\frac{15}{8\pi}}\,s^{\mathsf T}B_\alpha s.
\]

In that convention the linear modal quadrupole is
\(Q^n=\sqrt{32\pi/15}\,MR^2 I_n\sum_\alpha q^Y_{n\alpha}B_\alpha\), with \(I_n=D_n\). The tensor amplitudes satisfy \(q_{n\alpha}=\sqrt{15/(8\pi)}q^Y_{n\alpha}\). The canonical amplitudes in (4) are therefore \(u_{n\alpha}=s_n\sqrt{MR^2N_n}\,q^Y_{n\alpha}\).

## 3. The quadratic quadrupole coefficient is an eigenfunction overlap

Substitute (2) and (4) into the second integral in (1). The result is

\[
Q_{\rm phys}=\sum_n c_nU_n
+\sum_{nm}\beta_{nm}\operatorname{STF}(U_nU_m),
\qquad \beta_{nm}=\beta_{mn}.
\tag{6}
\]

There is no extra factor \(1/2\) in this definition. Direct angular integration gives

\[
\boxed{
\beta_{nm}
=\frac{s_ns_m R^3}{7M\sqrt{N_nN_m}}
\int_0^1\rho_0x^2
\left[
4\xi_{r,n}\xi_{r,m}
+6(\xi_{r,n}\xi_{h,m}+\xi_{h,n}\xi_{r,m})
+30\xi_{h,n}\xi_{h,m}
\right]dx.}
\tag{7}
\]

For example, the angular identity before canonical normalization is

\[
\begin{aligned}
&\int d\Omega\,\operatorname{STF}\Big(
[a(s^{\mathsf T}Bs)s+b\nabla_\Omega(s^{\mathsf T}Bs)]
\otimes
[c(s^{\mathsf T}Cs)s+d\nabla_\Omega(s^{\mathsf T}Cs)]\Big)\\
&\hspace{1cm}=\frac{8\pi}{105}[4ac+6(ad+bc)+30bd]\operatorname{STF}(BC).
\end{aligned}
\]

Thus \(\beta\) needs the density and displacement eigenfunctions, whereas the intrinsic cubic potential also needs thermodynamic information.

## 4. The intrinsic cubic coefficient is a third energy variation

Let \(e(\rho,s)\) be the internal energy per unit mass, with composition held fixed together with entropy when taking adiabatic derivatives. The exact material-coordinate internal and gravitational energies are

\[
U_{\rm fluid}[\xi]=\int d^3x\,\rho_0 e(\rho_0/J,s_0),\qquad
J=\det(\mathbf1+\nabla\xi),
\]

\[
W[\xi]=-\frac G2\int d^3x\,d^3x'\,
\frac{\rho_0(\boldsymbol x)\rho_0(\boldsymbol x')}
{|\boldsymbol x-\boldsymbol x'+\boldsymbol\xi(\boldsymbol x)-\boldsymbol\xi(\boldsymbol x')|}.
\tag{8}
\]

Hydrostatic equilibrium makes the first variation of \(V=U_{\rm fluid}+W\) vanish. In material coordinates the kinetic energy is exactly quadratic, \(T=\tfrac12\int\rho_0\dot\xi^2d^3x\). All intrinsic nonlinearities of this nonrotating Newtonian model enter through \(V\).

Define the canonical eigenfield \(\Psi_{n\alpha}=\partial\xi/\partial u_{n\alpha}\) using (2) and (4). Its mass inner product is unity. With a collective label \(a=(n,\alpha)\),

\[
K_{abc}
=\left.\frac{\partial^3V[\sum_d u_d\Psi_d]}
{\partial u_a\partial u_b\partial u_c}\right|_{u=0},
\qquad
V_3=\frac16\sum_{abc}K_{abc}u_au_bu_c.
\tag{9}
\]

The tensor \(K_{abc}\) is symmetric in all three labels. It includes pressure and self-gravity. Spherical symmetry reduces three retained quadrupole multiplets to the unique scalar

\[
V_3=\frac16\sum_{nmp}k_{nmp}\operatorname{tr}(U_nU_mU_p),
\qquad
K_{n\alpha,m\beta,p\gamma}
=k_{nmp}\operatorname{tr}(B_\alpha B_\beta B_\gamma).
\tag{10}
\]

In particular,

\[
\boxed{k_{nmp}=\sqrt6\,K_{n0,m0,p0}.}
\tag{11}
\]

The trace of three real symmetric matrices is symmetric under permutation. No further factor is attached to repeated radial indices. Both (9) and (10) sum over all ordered labels.

To obtain the explicit pressure coefficient, define

\[
\Gamma_1=\left(\frac{\partial\ln p}{\partial\ln\rho}\right)_{s,X},
\qquad
\Gamma_{1,\ln\rho}=\left(\frac{\partial\Gamma_1}{\partial\ln\rho}\right)_{s,X}.
\]

For \(F(J)=\rho_0 e(\rho_0/J,s_0)\), the thermodynamic identity \(p=\rho^2\partial e/\partial\rho\) gives

\[
F'(1)=-p_0,\qquad F''(1)=\Gamma_1p_0,\qquad
F'''(1)=-p_0[\Gamma_1(\Gamma_1+1)+\Gamma_{1,\ln\rho}].
\]

If \(A=\nabla\xi\), then

\[
J=1+\operatorname{tr}A
+\frac12[(\operatorname{tr}A)^2-\operatorname{tr}(A^2)]
+\frac16[(\operatorname{tr}A)^3-3\operatorname{tr}A\operatorname{tr}(A^2)+2\operatorname{tr}(A^3)].
\]

Combining these expansions gives

\[
U_3=-\frac16\int p_0\left\{
[(\Gamma_1-1)^2+\Gamma_{1,\ln\rho}](\nabla\cdot\xi)^3
+3(\Gamma_1-1)(\nabla\cdot\xi)\operatorname{tr}[(\nabla\xi)^2]
+2\operatorname{tr}[(\nabla\xi)^3]\right\}d^3x.
\tag{12}
\]

Let \(A_a=\nabla\Psi_a\) and \(d_a=\operatorname{tr}A_a\). The pressure part of (9) is consequently

\[
\begin{aligned}
K^{p}_{abc}=-\int p_0\big\{&
[(\Gamma_1-1)^2+\Gamma_{1,\ln\rho}]d_ad_bd_c\\
&+(\Gamma_1-1)[d_a\operatorname{tr}(A_bA_c)
+d_b\operatorname{tr}(A_cA_a)+d_c\operatorname{tr}(A_aA_b)]\\
&+\operatorname{tr}(A_aA_bA_c)+\operatorname{tr}(A_aA_cA_b)
\big\}d^3x.
\end{aligned}
\tag{13}
\]

For gravity, put \(\boldsymbol d=\boldsymbol x-\boldsymbol x'\) and \(\Delta\Psi_a=\Psi_a(\boldsymbol x)-\Psi_a(\boldsymbol x')\). Direct differentiation of (8) yields

\[
K^g_{abc}=-\frac G2\int d^3x\,d^3x'\,\rho_0\rho'_0
\Delta\Psi_a^i\Delta\Psi_b^j\Delta\Psi_c^k
\partial_i\partial_j\partial_k\frac1d,
\tag{14}
\]

\[
\partial_i\partial_j\partial_k\frac1d
=\frac{3(\delta_{ij}d_k+\delta_{ik}d_j+\delta_{jk}d_i)}{d^5}
-\frac{15d_id_jd_k}{d^7}.
\]

For smooth eigenfields the relative displacements render this expression locally integrable. Consistent treatment of density interfaces and the stellar boundary remains necessary in numerical matching. An equivalent potential formulation is

\[
\begin{aligned}
K^g_{abc}=\int\rho_0\big[&
\Psi_a^i\Psi_b^j\partial_i\partial_j\delta\Phi_c
+\Psi_b^i\Psi_c^j\partial_i\partial_j\delta\Phi_a
+\Psi_c^i\Psi_a^j\partial_i\partial_j\delta\Phi_b\\
&+\Psi_a^i\Psi_b^j\Psi_c^k\partial_i\partial_j\partial_k\Phi_0\big]d^3x,
\end{aligned}
\tag{15}
\]

where \(\nabla^2\delta\Phi_a=-4\pi G\nabla\cdot(\rho_0\Psi_a)\), with the exterior gravitational boundary condition. The total coefficient is \(K=K^p+K^g\). Neglecting \(K^g\) would be a separate Cowling-type approximation.

The original portable stellar archives contain density and eigenfunctions but do not supply the pressure, \(\Gamma_1\), or the adiabatic EOS derivative required by (13). A pressure and \(\Gamma_1\) profile from MESA/GYRE still does not determine \(\Gamma_{1,\ln\rho}\). The radial derivative along the equilibrium star is generally a different derivative.

An explicitly labeled **material-polytrope closure** may set \(\Gamma_{1,\ln\rho}=0\). It means that each material element obeys
\(p(\rho)=p_0(\rho/\rho_0)^{\Gamma_1}\) during its displacement, with its own background values fixed. It matches the supplied local pressure and linear adiabatic exponent, but is an additional EOS assumption. Coefficients obtained with it must not be presented as exact nonlinear MESA EOS matching.

## 5. One Hamiltonian determines the mode and orbital forces

For each star use the `NonlinearCouplings` definitions (6) and (10). The API field `NonlinearCouplings.kappa` stores the canonical coefficient denoted by \(k\) here. It is distinct from the coefficient \(\kappa\) in physical-modal-quadrupole coordinates defined after Eq. (22). The binary Hamiltonian is

\[
\begin{aligned}
H={}&\frac\mu2 V^2-\frac{GM_1M_2}{R}
+\sum_A\left[\frac12\sum_n(P_{An}:P_{An}+\omega_{An}^2U_{An}:U_{An})+V_{3,A}\right]\\
&+\frac12\sum_AQ_{A,\rm phys}:E_A,
\qquad
E_A=\frac{GM_B}{R^3}(\mathbf1-3nn^{\mathsf T}).
\end{aligned}
\tag{16}
\]

The code uses \(G=M_\odot=R_\odot=1\). The companion field contains only the companion monopole. There is no quadrupole–quadrupole term in (16).

Varying at fixed \(E_A\) gives, separately within each star,

\[
\boxed{
\begin{aligned}
\dot U_n&=P_n,\\
\dot P_n&=-\omega_n^2U_n-\frac{c_n}{2}E
-\frac12\sum_{mp}k_{nmp}\operatorname{STF}(U_mU_p)
-\sum_m\beta_{nm}\operatorname{STF}(EU_m).
\end{aligned}}
\tag{17}
\]

The last term is the force from the quadratic physical quadrupole. Its coefficient has no additional factor two. The factor two from differentiating the symmetric \(\beta\) sum cancels the \(1/2\) in the tidal interaction.

Differentiating the same Hamiltonian with respect to the orbit while holding \(U\) fixed gives

\[
\ddot{\boldsymbol R}
=-\frac{G(M_1+M_2)}{R^2}\boldsymbol n
+\frac{3G}{\mu R^4}\sum_A M_B
\left[Q_{A,\rm phys}\boldsymbol n-\frac52Q_{A,\rm phys,nn}\boldsymbol n\right].
\tag{18}
\]

Using a linear quadrupole in (18) while using nonlinear tidal forcing in (17) breaks the common Hamiltonian and its balance laws.

With \(E_{\star,A}=\tfrac12\sum_n(P_n^2+\omega_n^2U_n^2)+V_{3,A}\),

\[
\dot E_{\star,A}=-\frac12E_A:\dot Q_{A,\rm phys},\qquad
\dot E_{\rm orb}=-\frac12\sum_AQ_{A,\rm phys}:\dot E_A,\qquad
\dot H=0.
\tag{19}
\]

The canonical angular momentum retains its original form,

\[
J_k=\mu(\boldsymbol R\times\boldsymbol V)_k
+2\sum_{A,n}\epsilon_{kij}U_{An,i\ell}P_{An,j\ell}.
\tag{20}
\]

The cubic and quadratic-quadrupole scalar contractions are rotationally invariant, so they introduce no external torque. All five components of every retained multiplet are needed for unrestricted three-dimensional rotations.

## 6. Retarded linear and nonlinear response

Use the Fourier convention \(f(t)=\int d\omega\,f(\omega)e^{-i\omega t}/(2\pi)\) and define the retarded inverse oscillator operator

\[
d_n(\omega)=\frac1{\omega_n^2-(\omega+i0^+)^2}.
\]

Iterating (17) in the external field gives

\[
U_n^{(1)}(\omega)=-\frac{c_n}{2}d_n(\omega)E(\omega),
\qquad
Q^{(1)}(\omega)=-\lambda_R(\omega)E(\omega),
\quad
\lambda_R=\sum_n\frac{c_n^2}{2}d_n.
\tag{21}
\]

Define the symmetric quadratic response by

\[
Q^{(2)}(\omega)=-\int\frac{d\omega_1d\omega_2}{(2\pi)^2}
\,2\pi\delta(\omega-\omega_1-\omega_2)
\lambda_R^{(2)}(\omega_1,\omega_2)\operatorname{STF}[E(\omega_1)E(\omega_2)].
\]

There is no \(1/2!\) in this definition. The complete tree-level kernel of (16) is

\[
\begin{aligned}
\lambda_R^{(2)}(\omega_1,\omega_2)
={}&\frac18\sum_{nmp}k_{nmp}c_nc_mc_p
d_n(\omega_1+\omega_2)d_m(\omega_1)d_p(\omega_2)\\
&-\frac14\sum_{nm}\beta_{nm}c_nc_m
\left\{d_n(\omega_1)d_m(\omega_2)
+d_n(\omega_1+\omega_2)[d_m(\omega_1)+d_m(\omega_2)]\right\}.
\end{aligned}
\tag{22}
\]

The first line is the intrinsic three-mode vertex. In the second line one contribution comes from reading out the quadratic quadrupole, and two come from nonlinear tidal forcing. All are required at the same response order.

For \(c_n\ne0\), define the linear modal quadrupole \(Q^n=c_nU_n\). Then

\[
\lambda_n=\frac{c_n^2}{2},\qquad
\kappa_{nmp}=\frac{k_{nmp}}{c_nc_mc_p},\qquad
b_{nm}=\frac{\beta_{nm}}{c_nc_m}.
\]

This recovers the earlier EFT convention
\(L_2=\sum_n(\dot Q^n:\dot Q^n-\omega_n^2Q^n:Q^n)/(4\lambda_n)\)
and \(V_3=\sum\kappa_{nmp}\operatorname{tr}(Q^nQ^mQ^p)/6\). These optional conversions must not be used for zero-overlap modes.

At zero frequency,

\[
\lambda=\sum_n\frac{c_n^2}{2\omega_n^2},\qquad
\boxed{\lambda_2=
\frac18\sum_{nmp}\frac{k_{nmp}c_nc_mc_p}{\omega_n^2\omega_m^2\omega_p^2}
-\frac34\sum_{nm}\frac{\beta_{nm}c_nc_m}{\omega_n^2\omega_m^2}.}
\tag{23}
\]

The conservative static action and the physical quadrupole obey

\[
L_{\rm eff}=\frac\lambda4 E:E+\frac{\lambda_2}{6}\operatorname{tr}(E^3)+O(E^4),
\qquad
Q_{\rm phys}=-2\frac{\partial L_{\rm eff}}{\partial E}\bigg|_{\rm STF}
=-\lambda E-\lambda_2\operatorname{STF}(E^2)+O(E^3).
\tag{24}
\]

The previously discussed \(\lambda_2=\kappa\lambda^3\) in a one-multiplet model is the intrinsic-cubic contribution only. The quadratic physical quadrupole changes it by \(-3b\lambda^2\). Redefining the coordinate itself to be the physical quadrupole produces cubic kinetic terms. It does not justify discarding the \(\beta\) contribution to dynamical response.

The retarded prescription imposes causal initial conditions. The conservative cubic interaction does not itself generate heat. A dissipative response requires additional dynamics or a specified dissipative kernel and corresponding energy accounting.

## 7. Interpretation and checks

Setting both \(k\) and \(\beta\) to zero recovers the original binary equations. Setting only \(k=0\) retains the nonlinear tidal coupling and readout, and therefore still gives a nonzero second-order response. Arbitrary numerical values for \(k\) can test the solver but do not constitute a stellar prediction.

The cubic potential is a local amplitude expansion and is generally unbounded at sufficiently large amplitude. Its validity requires small displacement gradients as well as controlled mode truncation and \(R_A/R\ll1\) for the multipole expansion. Small numerical conservation errors do not establish any of these physical conditions. Other angular degrees, including \(\ell=0,4\), can be sourced by quadratic products of quadrupole modes. They are not included here, and daughter-mode saturation is not claimed.

Static initialization must solve the nonlinear force balance when nonlinear coefficients are active. Exact periodic circular data must likewise satisfy the nonlinear rotating force balance. Substituting the original linear particular solution is only a leading-order initialization.

Required checks are the linear limit, derivatives of the common potential, rotation covariance, the small-field limit (23), two-frequency mixing in (22), and trajectory conservation and convergence. The independent response audit and its numerical angular checks are recorded in `audits/nonlinear/response.md`.

## Paper-convention corrections used here

- With the paper's vector harmonic \(r\nabla Y_{\ell m}\), the horizontal norm is \(\ell(\ell+1)\), giving six at \(\ell=2\). Equation (16) of the arXiv HTML instead displays \(\ell+1\). The existing converter already uses six.
- Unit-normalized STF matrices and the tensor coefficients of unit-normalized scalar harmonics differ by \(\sqrt{15/(8\pi)}\). Equations (19), (21), and (23) must be interpreted with a single consistent choice. Equations (2)–(5) state the choice actually used by this code.
- For \(E=\partial\partial\Phi\) and \(L_{\rm int}=-Q:E/2\), the stable response is \(Q=-\lambda_R E\). If written as \(Q=-G_{\rm ret}E/2\), then \(G_{\rm ret}=+2\lambda_R\), and the retarded integral begins at \(-\infty\). The displayed signs/limit in the paper's Eqs. (7)–(8) are not a consistent alternative convention.
- A dimensional force defined by the paper's Eq. (18) gives \(q=F/[MR^2N\,D(\omega)]\). The factor \(MR^2\) must be retained unless the force has already been divided by it.
- Coupling signs and factorials are fixed here by third derivatives of the physical potential. In the equal-eigenfunction convention, Schenk et al.'s force-based three-mode coefficient is \(-K_{abc}/2\), not the coefficient \(K_{abc}\) of (9).

Primary references: [Zhou et al.](https://arxiv.org/abs/2504.16025), [Schenk et al.](https://arxiv.org/abs/gr-qc/0101092), [Weinberg et al.](https://arxiv.org/abs/1107.0946), and [Yu et al.](https://arxiv.org/abs/2211.07002).
