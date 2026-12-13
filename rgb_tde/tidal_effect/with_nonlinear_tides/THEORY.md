# Binary stars with conservative dynamical tides

This document specifies the retained linear baseline. The implemented
nonlinear extension, normalization map, and complete second-order quadrupole
response are derived in [docs/nonlinear-theory.md](docs/nonlinear-theory.md).
The baseline assumptions below apply when `nonlinear=None`.

The solver evolves a Newtonian relative orbit together with linear quadrupolar oscillations in both stars. A common action determines the mode forcing and its backreaction on the orbit. Energy and angular momentum can move between the orbit and the modes while their totals remain conserved within this model.

The stellar backgrounds are spherical and nonrotating. Their masses, radii, density profiles, eigenfunctions, and eigenfrequencies remain fixed. Each retained radial mode has all five real components of its angular degree \(\ell=2\) multiplet. This preserves three-dimensional rotational invariance even when the radial mode list is truncated. Stellar damping, background spin evolution, higher multipoles, nonlinear fluid dynamics, mass transfer, and gravitational radiation are absent.

## Coordinates and stellar normalization

Let the stellar labels be \(A=1,2\), with \(B\ne A\) denoting the companion. Define

\[
\boldsymbol R=\boldsymbol z_1-\boldsymbol z_2,
\qquad R=|\boldsymbol R|,
\qquad \boldsymbol n=\boldsymbol R/R,
\qquad \mu=\frac{M_1M_2}{M_1+M_2}.
\]

In the center-of-mass frame,

\[
\boldsymbol z_1=\frac{M_2}{M_1+M_2}\boldsymbol R,
\qquad
\boldsymbol z_2=-\frac{M_1}{M_1+M_2}\boldsymbol R.
\]

All tensors are expressed in a fixed inertial Cartesian basis. Repeated Cartesian indices are summed over three dimensions. The contraction \(q:q=q_{ij}q_{ij}\) counts both off-diagonal entries. The mode label \(n\) denotes radial order and is distinct from the vector \(\boldsymbol n\).

For star \(A\), let \(x=r/R_A\) be its dimensionless radial coordinate and \(\hat{\boldsymbol s}\) a local angular direction. The original PerTDE eigenfunctions \(\xi_{r,An}(x)\) and \(\xi_{h,An}(x)\) are dimensionless. This extension represents the physical displacement as

\[
\boldsymbol\xi_A(R_Ax,\hat{\boldsymbol s},t)
=R_A\sum_n\left[
\xi_{r,An}(x)(q_{An,ij}s_i s_j)\hat{\boldsymbol s}
+\xi_{h,An}(x)\nabla_\Omega(q_{An,ij}s_i s_j)
\right],
\]

where each \(q_{An}\) is a real symmetric trace-free tensor. Since

\[
\nabla_\Omega(q_{ij}s_i s_j)
=2\left(q\hat{\boldsymbol s}-(q_{ij}s_i s_j)\hat{\boldsymbol s}\right),
\]

the normalization integrals inherited from PerTDE are

\[
N_{An}=\frac{R_A^3}{M_A}\int_0^1\rho_A(x)x^2
\left(\xi_{r,An}^2+6\xi_{h,An}^2\right)dx,
\]

\[
D_{An}=\frac{R_A^3}{M_A}\int_0^1\rho_A(x)x^3
\left(\xi_{r,An}+3\xi_{h,An}\right)dx.
\]

Here \(\rho_A(x)\) is the physical mass density evaluated at \(r=R_Ax\), expressed in units consistent with \(R_A\) and \(M_A\). Both \(N_{An}\) and \(D_{An}\) are dimensionless. An eigenfunction rescaling by a nonzero real factor \(a\) gives \(N\mapsto a^2N\), \(D\mapsto aD\), and \(q\mapsto q/a\). The physical displacement and \(D^2/N\) are unchanged.

For a trace-free \(q\), the angular integrals are

\[
\int (q_{ij}s_i s_j)^2d\Omega=\frac{8\pi}{15}q:q,
\qquad
\int |\nabla_\Omega(q_{ij}s_i s_j)|^2d\Omega
=6\frac{8\pi}{15}q:q.
\]

These identities fix the mode kinetic-energy normalization. Linearizing the mass quadrupole

\[
Q_{A,ij}=\int\delta\rho_A(\boldsymbol r)
\left(r_i r_j-\frac13r^2\delta_{ij}\right)d^3r
\]

with \(\delta\rho_A=-\nabla\cdot(\rho_A\boldsymbol\xi_A)\) gives

\[
Q_{A,ij}=\frac{16\pi}{15}M_AR_A^2
\sum_nD_{An}q_{An,ij}.
\]

The usual mode orthogonality is assumed when summing the uncoupled quadratic mode energies. The supplied data contain stable modes with real positive \(\omega_{An}\) and positive \(N_{An}\).

## Common action and orbital backreaction

The companion's monopole potential has the tidal Hessian

\[
E_{A,ij}=\partial_i\partial_j\left(-\frac{GM_B}{R}\right)
=\frac{GM_B}{R^3}(\delta_{ij}-3n_i n_j).
\]

The sign is part of the convention. A stretched star aligned with its companion has \(Q_{A,nn}>0\), while \(E_{A,nn}<0\). The same \(n_i n_j\) drives both stars because reversing the companion direction leaves the quadrupolar field unchanged.

At monopole–quadrupole order, the Lagrangian is

\[
\begin{aligned}
L={}&\frac\mu2|\dot{\boldsymbol R}|^2
+\frac{GM_1M_2}{R}\\
&+\frac{4\pi}{15}\sum_{A,n}M_AR_A^2N_{An}
\left(\dot q_{An}:\dot q_{An}-\omega_{An}^2q_{An}:q_{An}\right)
-\frac12\sum_A Q_A:E_A.
\end{aligned}
\]

The two terms in \(\sum_A Q_A:E_A\) describe the two distinct monopole–quadrupole interactions. They do not count the monopole potential twice. Varying the mode tensors gives

\[
\boxed{\ddot q_{An,ij}+\omega_{An}^2q_{An,ij}
=-\frac{D_{An}}{N_{An}}E_{A,ij}.}
\]

The orbital force follows by differentiating at fixed mode amplitudes. Since the tensors are trace-free,

\[
\frac12Q_A:E_A=-\frac{3GM_B}{2R^3}Q_{A,nn},
\qquad Q_{A,nn}=n_iQ_{A,ij}n_j.
\]

Using \(\partial_i n_j=(\delta_{ij}-n_i n_j)/R\) gives the closed orbital equation

\[
\boxed{
\mu\ddot{\boldsymbol R}
=-\frac{GM_1M_2}{R^2}\boldsymbol n
+\frac{3G}{R^4}\sum_A M_B
\left[Q_A\boldsymbol n-\frac52Q_{A,nn}\boldsymbol n\right].
}
\]

Thus the field driving star \(A\) contains \(M_B\), the point-mass relative acceleration contains \(M_1+M_2\), and the tidal force becomes an acceleration after division by \(\mu\). These mass factors remain distinct for equal stars as well as unequal stars.

## Canonical variables used by the code

The solver absorbs each radial-mode normalization into

\[
K_{An}=\frac{8\pi}{15}M_AR_A^2N_{An},
\qquad
u_{An}=\operatorname{sgn}(D_{An})\sqrt{K_{An}}\,q_{An},
\qquad p_{An}=\dot u_{An},
\]

\[
c_{An}=\sqrt{\frac{32\pi}{15}M_AR_A^2\frac{D_{An}^2}{N_{An}}}\geq0,
\qquad Q_A=\sum_n c_{An}u_{An}.
\]

For a zero overlap the code chooses \(\operatorname{sgn}(0)=+1\), so the coordinate transform remains invertible. That mode has \(c_{An}=0\) and is not forced by the retained tidal interaction. The inverse displacement transform is \(q_{An}=\operatorname{sgn}(D_{An})u_{An}/\sqrt{K_{An}}\).

The canonical dimensions are \([u]=[c]=M^{1/2}L\) and \([p]=M^{1/2}L/T\). With orbital momentum \(\boldsymbol P=\mu\dot{\boldsymbol R}\), the Hamiltonian is

\[
H=\frac{\boldsymbol P^2}{2\mu}-\frac{GM_1M_2}{R}
+\frac12\sum_{A,n}\left(p_{An}:p_{An}+\omega_{An}^2u_{An}:u_{An}\right)
+\frac12\sum_AQ_A:E_A.
\]

In particular,

\[
\dot u_{An}=p_{An},
\qquad
\dot p_{An}=-\omega_{An}^2u_{An}-\frac{c_{An}}2E_A.
\]

The factor \(1/2\) in this forcing is required by the canonical normalization. The source stores the relative velocity \(\boldsymbol V=\boldsymbol P/\mu\), rather than \(\boldsymbol P\), in its orbital state.

The five orthonormal symmetric trace-free basis matrices are

\[
B_0=\frac{\operatorname{diag}(-1,-1,2)}{\sqrt6},
\qquad B_1=\frac{\operatorname{diag}(1,-1,0)}{\sqrt2},
\]

\[
B_2=\frac{\boldsymbol e_x\boldsymbol e_y^{\mathsf T}+\boldsymbol e_y\boldsymbol e_x^{\mathsf T}}{\sqrt2},
\quad
B_3=\frac{\boldsymbol e_x\boldsymbol e_z^{\mathsf T}+\boldsymbol e_z\boldsymbol e_x^{\mathsf T}}{\sqrt2},
\quad
B_4=\frac{\boldsymbol e_y\boldsymbol e_z^{\mathsf T}+\boldsymbol e_z\boldsymbol e_y^{\mathsf T}}{\sqrt2}.
\]

They satisfy \(B_a:B_b=\delta_{ab}\), so ordinary five-component Euclidean products equal full tensor contractions. The stored state is \((\boldsymbol R,\boldsymbol V,\{u_{An,a}\},\{p_{An,a}\})\), with dimension \(6+10\sum_A n_{{\rm modes},A}\).

## Energy and angular momentum

The reported energy decomposition is

\[
E_{\rm orb}=\frac\mu2\boldsymbol V^2-\frac{GM_1M_2}{R},
\qquad
E_{\rm modes}=\frac12\sum_{A,n}\left(p_{An}:p_{An}+\omega_{An}^2u_{An}:u_{An}\right),
\qquad
E_{\rm int}=\frac12\sum_AQ_A:E_A.
\]

Their instantaneous exchange laws are

\[
\dot E_{\rm orb}=-\frac12\sum_AQ_A:\dot E_A,
\qquad
\dot E_{\rm modes}=-\frac12\sum_A\dot Q_A:E_A,
\]

\[
\dot E_{\rm int}=\frac12\sum_A
\left(\dot Q_A:E_A+Q_A:\dot E_A\right),
\qquad
\boxed{\dot H=0.}
\]

Consequently, finite-separation orbital energy loss equals the gain in mode energy plus the change in interaction energy. Omitting \(E_{\rm int}\) gives an incorrect conservation test near pericenter.

The rotational Noether charge has contributions from both indices of each tensor,

\[
J_{{\rm modes},k}
=2\sum_{A,n}\epsilon_{kij}u_{An,i\ell}p_{An,j\ell}
=\frac{16\pi}{15}\sum_{A,n}M_AR_A^2N_{An}
\epsilon_{kij}q_{An,i\ell}\dot q_{An,j\ell}.
\]

The total angular momentum is

\[
\boldsymbol J=\mu\boldsymbol R\times\boldsymbol V+\boldsymbol J_{\rm modes},
\qquad
\dot{\boldsymbol J}_{\rm orb}
=\frac{3G}{R^3}\sum_AM_B\boldsymbol n\times(Q_A\boldsymbol n)
=-\dot{\boldsymbol J}_{\rm modes}.
\]

A nonrotating equilibrium star can therefore support a traveling mode with nonzero angular momentum. This angular momentum belongs to the perturbation retained in the model. It does not represent a separately evolved rigid stellar spin, a Coriolis-shifted spectrum, or centrifugal deformation of the background.

The numerical method is adaptive DOP853. Its equations possess these invariants, but the time integrator is not symplectic and does not conserve them exactly. Output diagnostics measure their numerical drift. Tolerance convergence and trajectory or encounter comparisons are needed in addition to a small energy drift, particularly for weak capture and long phase evolution.

The reported reference energy scale is the larger of \(|E_{\rm orb}(0)|\) and the maximum total mode energy. The exchange scale is the larger of \(\max_t|E_{\rm orb}(t)-E_{\rm orb}(0)|\) and \(\max_t|E_{\rm modes}(t)-E_{\rm modes}(0)|\). Both scales have a numerical floor of \(10^{-30}\) in code units. The two corresponding error ratios therefore have different meanings. A nearly uncoupled point-mass run has essentially no exchange, so its exchange-scale ratio is not a useful accuracy measure.

## Static response

When the field varies slowly compared with all appreciably contributing mode frequencies,

\[
u_{An}^{\rm ad}=-\frac{c_{An}}{2\omega_{An}^2}E_A,
\qquad
Q_A^{\rm ad}=-\lambda_AE_A,
\]

\[
\lambda_A=\sum_n\frac{c_{An}^2}{2\omega_{An}^2}
=\frac{16\pi}{15}M_AR_A^2\sum_n\frac{D_{An}^2}{N_{An}\omega_{An}^2}.
\]

The deformability has dimensions \(L^5/G\). The code's dimensionless \(k_2\) convention is \(k_{2,A}=3G\lambda_A/(2R_A^5)\).

Eliminating the modes requires their restoring energy as well as their interaction energy. These contributions are \(+\lambda_A E_A:E_A/4\) and \(-\lambda_A E_A:E_A/2\), respectively. Since \(E_A:E_A=6G^2M_B^2/R^6\), the leading static potential and force are

\[
U_{\rm eff}=-\frac{GM_1M_2}{R}
-\frac{3G^2}{2R^6}(M_2^2\lambda_1+M_1^2\lambda_2),
\]

\[
F_R=-\frac{GM_1M_2}{R^2}
-\frac{9G^2}{R^7}(M_2^2\lambda_1+M_1^2\lambda_2).
\]

Differentiating only the interaction after substituting the static response would give twice the correct tidal force. Either eliminate the modes from the complete potential or differentiate at fixed modes before substituting their response.

## Bound and circular initial data

`eccentric_initial_state` starts a point-mass osculating ellipse at apocenter. For its specified semimajor axis \(a\) and eccentricity \(e\),

\[
\boldsymbol R_0=(a(1+e),0,0),
\qquad
\boldsymbol V_0=\left(0,\sqrt{\frac{G(M_1+M_2)(1-e)}{a(1+e)}},0\right).
\]

These are initial osculating elements. They do not constrain the coupled orbit to remain a Kepler ellipse. Adiabatic mode initialization sets both

\[
u_{An,0}=-\frac{c_{An}}{2\omega_{An}^2}E_A(\boldsymbol R_0),
\qquad
p_{An,0}=-\frac{c_{An}}{2\omega_{An}^2}\dot E_A(\boldsymbol R_0,\boldsymbol V_0).
\]

This is instantaneous tracking data. For a varying tide it generally differs from the exact forced solution and can contain free oscillations.

`circular_initial_state` instead solves for an exactly periodic circular state of the retained equations. Let \(\boldsymbol n=(\cos\Omega t,\sin\Omega t,0)\). In the stated STF basis,

\[
E_{A,0}=\sqrt{\frac32}\frac{GM_B}{R^3},
\quad
E_{A,1}=-\frac{3GM_B}{\sqrt2R^3}\cos(2\Omega t),
\quad
E_{A,2}=-\frac{3GM_B}{\sqrt2R^3}\sin(2\Omega t).
\]

At phase zero, the nonzero mode data are

\[
u_{An,0}=-\frac{c_{An}GM_B}{2R^3\omega_{An}^2}\sqrt{\frac32},
\qquad
u_{An,1}=\frac{3c_{An}GM_B}{2\sqrt2R^3(\omega_{An}^2-4\Omega^2)},
\qquad
p_{An,2}=2\Omega u_{An,1}.
\]

All other initial components vanish. The orbital data are \(\boldsymbol R_0=(R,0,0)\) and \(\boldsymbol V_0=(0,\Omega R,0)\). The constant and rotating responses produce

\[
Q_{A,nn}=\frac{GM_B}{4R^3}\sum_n c_{An}^2
\left[\frac1{\omega_{An}^2}+\frac3{\omega_{An}^2-4\Omega^2}\right],
\]

so radial force balance requires

\[
\boxed{
\Omega^2=\frac{G(M_1+M_2)}{R^3}
+\frac{9G^2}{8\mu R^8}\sum_A M_B^2\sum_n c_{An}^2
\left[\frac1{\omega_{An}^2}+\frac3{\omega_{An}^2-4\Omega^2}\right].
}
\]

The initializer selects the first weak-tide root above the Kepler rate and below the first coupled \(2\Omega=\omega_{An}\) resonance. Only modes with \(c_{An}>0\) restrict this interval. Zero-coupling modes are initialized at zero, and an entirely uncoupled system returns the Kepler solution. The trial upper frequency is the smaller of \(1.1\Omega_{\rm Kepler}\) and the nearest floating-point value below half the minimum coupled-mode frequency.

Below the first coupled pole, the force-balance residual is strictly concave as a function of \(\Omega^2\). If its derivative is already nonpositive at the Kepler rate, the requested weak-tide root is rejected. Otherwise, the implementation finds the residual's interior maximum when it lies within the trial interval, then brackets the first root between the Kepler rate and that maximum or the trial upper endpoint. This prevents a second root from hiding the first when both original endpoint residuals are negative. A root outside this restricted interval can still exist. At exact resonance a mode with nonzero coupling has no finite undamped periodic particular solution. Existence of a circular solution does not establish its stability.

The pericenter event detects a negative-to-positive zero of the radial velocity. For exactly circular motion this velocity vanishes identically, so event roots produced by roundoff do not represent distinct physical pericenters. They must not be used to count orbital periods or infer apsidal advance in a circular run.

## Stellar shape and contact diagnostics

The surface map follows directly from the original eigenfunctions at \(x=1\). Define the two surface tensors

\[
S_A^r=\sum_n\xi_{r,An}(1)q_{An},
\qquad S_A^h=\sum_n\xi_{h,An}(1)q_{An}.
\]

For a unit direction \(\hat{\boldsymbol s}\),

\[
\frac{\boldsymbol\xi_A(R_A,\hat{\boldsymbol s})}{R_A}
=(\hat{\boldsymbol s}^{\mathsf T}S_A^r\hat{\boldsymbol s})\hat{\boldsymbol s}
+2\left[S_A^h\hat{\boldsymbol s}
-(\hat{\boldsymbol s}^{\mathsf T}S_A^h\hat{\boldsymbol s})\hat{\boldsymbol s}\right].
\]

The two terms are orthogonal. For a real symmetric \(S_A^h\), the variance of its eigenvalues in a normalized direction is bounded by one quarter of their squared range. Thus the all-direction bound is

\[
\max_{\hat{\boldsymbol s}}\frac{|\boldsymbol\xi_A|}{R_A}
\leq
\sqrt{\|S_A^r\|_{\rm op}^2+
\left[\lambda_{\max}(S_A^h)-\lambda_{\min}(S_A^h)\right]^2}.
\]

`surface_displacement_sampled` measures 14 directions and is a lower estimate of the angular maximum. `surface_displacement_upper_bound` implements the rigorous bound above for the reconstructed linear surface. If `surface_enclosure_gap` is positive, the two enclosing spheres of radii \(R_A(1+\mathrm{bound}_A)\) do not intersect at that sampled time. This does not establish the validity of linear fluid theory in the stellar interior.

Mode orthogonality also gives the mass-weighted displacement measure

\[
\left[\frac1{M_AR_A^2}\int\rho_A|\boldsymbol\xi_A|^2d^3r\right]^{1/2}
=\left[\frac1{M_AR_A^2}\sum_nu_{An}:u_{An}\right]^{1/2}.
\]

The integration stops when the undeformed spherical surfaces reach \(R=R_1+R_2\). It does not model contact, Roche overflow, disruption, or a collision. A negative enclosure gap is a warning about the surface approximation rather than an implemented collision event.

## Incoming encounters and finite-radius capture

`encounter_initial_state` uses the point-mass osculating pericenter \(r_p\), relative speed at infinity \(v_\infty\), and finite starting separation \(R_0>r_p\). Its specific relative angular momentum and velocities are

\[
h=\sqrt{r_p^2v_\infty^2+2G(M_1+M_2)r_p},
\qquad V_{\phi,0}=h/R_0,
\]

\[
V_{R,0}=-\sqrt{v_\infty^2+\frac{2G(M_1+M_2)}{R_0}-\frac{h^2}{R_0^2}}.
\]

The initial vectors are \(\boldsymbol R_0=(R_0,0,0)\) and \(\boldsymbol V_0=(V_{R,0},V_{\phi,0},0)\). Initially \(u=p=0\), so \(E_{{\rm modes},0}=E_{{\rm int},0}=0\) and \(H=\mu v_\infty^2/2\). Finite-radius unexcited data differ from the response accumulated on an incoming orbit from infinity. Increasing \(R_0\) tests this preparation dependence. The actual pericenter is measured by the coupled evolution and need not equal \(r_p\).

The first outgoing weak-coupling state is called captured when its osculating orbital energy is negative with a resolved margin. The example classifier requires

\[
E_{{\rm orb,out}}<-
\left(|E_{{\rm int,out}}|+10\max_t|H(t)-H(0)|\right)
\]

and successful termination at the requested outgoing radius. Tolerance, mode truncation, and finite-start comparisons test uncertainties that this single diagnostic cannot measure. Capture at close passage cannot be inferred from a transient negative \(E_{\rm orb}\) alone.

At sufficiently large separation the energy transfer is approximately

\[
E_{{\rm orb,out}}\simeq\frac12\mu v_\infty^2-E_{{\rm modes,out}},
\]

while the exact finite-radius balance retains \(E_{{\rm int,out}}\). A negative outgoing orbital energy identifies first-passage capture in this conservative model. The excited modes can return energy to the orbit at later encounters. It does not establish permanent capture, circularization, or a dissipatively stabilized binary.

At a specified output radius, Cauchy–Schwarz gives an additional phase-independent interaction bound at fixed per-star oscillator energies,

\[
|E_{\rm int}|\leq B_{\rm out}
=\sum_A\sqrt{\frac{6G^2M_B^2}{R_{\rm out}^6}
\lambda_A E_{{\rm modes},A}}.
\]

At fixed total energy and those mode energies, the orbital energy over endpoint phases is therefore bounded above by \(E_{\rm orb,out}+E_{\rm int,out}+B_{\rm out}\), with the numerical error margin added in the metadata. This bound permits all mode configurations with the specified per-star energies and need not be attained by phase changes of a particular evolved mode mixture. The main example passes this stronger endpoint check as well. This bound does not hold the mode energies fixed during a subsequent physical encounter, and is not a permanent-capture criterion.

The outgoing osculating Kepler elements may be inferred from

\[
a_{\rm out}=-\frac{GM_1M_2}{2E_{{\rm orb,out}}},
\qquad
e_{\rm out}=
\left|\frac{\boldsymbol V\times(\boldsymbol R\times\boldsymbol V)}{G(M_1+M_2)}-\boldsymbol n\right|,
\]

\[
P_{\rm out}=2\pi\sqrt{\frac{a_{\rm out}^3}{G(M_1+M_2)}}.
\]

These are inferred elements at the output state. A computed period is not evidence that the full post-capture orbit, apocenter, or return passage was simulated.

## Units and data conversion

The code uses \(G=M_\odot=R_\odot=1\). Dimensional equations above restore every explicit \(G\). Physical values are obtained by multiplying stored values by the following units.

| Quantity | Physical unit |
|---|---|
| Mass | \(M_\odot\) |
| Position and stellar radius | \(R_\odot\) |
| Time | \(t_0=\sqrt{R_\odot^3/(GM_\odot)}\) |
| Velocity | \(R_\odot/t_0\) |
| Angular frequency | \(1/t_0\) |
| Energy | \(GM_\odot^2/R_\odot\) |
| Angular momentum | \(M_\odot R_\odot^2/t_0\) |
| Quadrupole | \(M_\odot R_\odot^2\) |
| Canonical \(u\) and coupling \(c\) | \(\sqrt{M_\odot}R_\odot\) |
| Canonical \(p\) | \(\sqrt{M_\odot}R_\odot/t_0\) |
| Tidal tensor | \(1/t_0^2\) |
| Deformability | \(R_\odot^5/G\) |

The adopted constants are \(G=6.67430\times10^{-11}\,\mathrm{m^3\,kg^{-1}\,s^{-2}}\), \(M_\odot=1.988409870698051\times10^{30}\,\mathrm{kg}\), and \(R_\odot=6.957\times10^8\,\mathrm m\). They give \(t_0=1592.858465636675\,\mathrm s\) and an energy unit of \(3.79311090499386\times10^{41}\,\mathrm J\).

GYRE's dimensionless angular frequency is \(\widehat\omega_{An}=\omega_{An,\rm phys}\sqrt{R_A^3/(GM_A)}\). The converted frequency is therefore

\[
\omega_{An,\rm code}=\widehat\omega_{An}
\sqrt{\frac{M_A/M_\odot}{(R_A/R_\odot)^3}}.
\]

The numerical GYRE frequency in cycles per day provides an independent conversion through \(\omega_{\rm phys}=2\pi\,\mathrm{freq}/(86400\,\mathrm s)\). In the converted data files, `r` remains \(x=r/R_A\), `rho` is in \(M_\odot/R_\odot^3\), and `omega` is in \(1/t_0\). The stored `U` defines the positive background binding-energy scale \(E_{{\rm bind},A}=U_AGM_A^2/R_A\). A mode energy divided by this scale is a diagnostic, not a calibrated disruption criterion.

`Simulation.save` writes the trajectory and diagnostics to an NPZ file and the run metadata to a companion JSON file. It does not serialize the complete `Star` models. Reproducing a run with a manually constructed or modified `Star` requires separately preserving its stellar parameters, radial background, frequencies, eigenfunctions, and normalization integrals. A stellar name and a list of radial orders alone do not identify a custom model.

## Terms outside the retained model

The leading quadrupole–quadrupole potential, if included in a later extension, is

\[
U_{QQ}=-\frac{G}{4R^5}
\left[105Q_{1,nn}Q_{2,nn}
-60(Q_1\boldsymbol n)\cdot(Q_2\boldsymbol n)
+6Q_1:Q_2\right].
\]

It is absent from the implemented Hamiltonian. Adding it requires varying the same additional term in both the orbital and mode equations. Substituting each companion's quadrupolar field into \(\tfrac12\sum_AQ_A:E_A\) without correcting the pair counting would count \(U_{QQ}\) twice.

Higher \(\ell\), nonlinear mode couplings, evolving stellar structure, shocks, mass loss, and mass transfer require additional degrees of freedom or a fluid treatment. Their errors are not measured by conservation of the truncated Hamiltonian. Likewise, treating oscillations as linear does not prove that a close encounter lies within the linear regime.

For the supplied capture example, reconstructing the displacement gradient from the saved states gives a maximum sampled principal strain of approximately \(0.19\), concentrated in the outer layers. This is a finite spatial and temporal sampling estimate, not a bound over the full continuous fluid. The example demonstrates capture within the retained linear model. Its physical accuracy requires comparison with nonlinear fluid dynamics, independently of its small integration errors.

No damping coefficient is used. If a term \(-2\gamma_{An}p_{An}\) were added, it would remove mode energy at rate \(-2\gamma_{An}p_{An}:p_{An}\) and mode angular momentum at rate \(-2\gamma_{An}\boldsymbol J_{An}\). Heat and background spin reservoirs would be required to track the conserved quantities of that enlarged system. Gravitational-wave losses and relativistic orbital corrections would require their own consistent dynamics and balance laws.
