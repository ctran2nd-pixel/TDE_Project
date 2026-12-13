# Binary stars with conservative dynamical tides

The derivation behind `bintides`, moved here from the original code's `THEORY.md` (2026-10-15) with its function names changed to the new ones.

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

The factor \(1/2\) in this forcing is required by the canonical normalization. The code stores the relative velocity \(\boldsymbol V=\boldsymbol P/\mu\), rather than \(\boldsymbol P\), in its orbital state.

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

`initial.eccentric` starts a point-mass osculating ellipse at apocenter. For its specified semimajor axis \(a\) and eccentricity \(e\),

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

`initial.circular` instead solves for an exactly periodic circular state of the retained equations. Let \(\boldsymbol n=(\cos\Omega t,\sin\Omega t,0)\). In the stated STF basis,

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

`diagnostics.surface_displacement` returns two numbers: the maximum over 14 sampled directions, a lower estimate of the angular maximum, and the rigorous bound above for the reconstructed linear surface. If `diagnostics.enclosure_gap` is positive, the two enclosing spheres of radii \(R_A(1+\mathrm{bound}_A)\) do not intersect at that sampled time. This does not establish the validity of linear fluid theory in the stellar interior.

Mode orthogonality also gives the mass-weighted displacement measure

\[
\left[\frac1{M_AR_A^2}\int\rho_A|\boldsymbol\xi_A|^2d^3r\right]^{1/2}
=\left[\frac1{M_AR_A^2}\sum_nu_{An}:u_{An}\right]^{1/2}.
\]

The integration stops when the undeformed spherical surfaces reach \(R=R_1+R_2\). It does not model contact, Roche overflow, disruption, or a collision. A negative enclosure gap is a warning about the surface approximation rather than an implemented collision event.

## Incoming encounters and finite-radius capture

`initial.encounter` uses the point-mass osculating pericenter \(r_p\), relative speed at infinity \(v_\infty\), and finite starting separation \(R_0>r_p\). Its specific relative angular momentum and velocities are

\[
h=\sqrt{r_p^2v_\infty^2+2G(M_1+M_2)r_p},
\qquad V_{\phi,0}=h/R_0,
\]

\[
V_{R,0}=-\sqrt{v_\infty^2+\frac{2G(M_1+M_2)}{R_0}-\frac{h^2}{R_0^2}}.
\]

The initial vectors are \(\boldsymbol R_0=(R_0,0,0)\) and \(\boldsymbol V_0=(V_{R,0},V_{\phi,0},0)\). Initially \(u=p=0\), so \(E_{{\rm modes},0}=E_{{\rm int},0}=0\) and \(H=\mu v_\infty^2/2\). Finite-radius unexcited data differ from the response accumulated on an incoming orbit from infinity. Increasing \(R_0\) tests this preparation dependence. The actual pericenter is measured by the coupled evolution and need not equal \(r_p\).

The first outgoing weak-coupling state is called captured when its osculating orbital energy is negative with a resolved margin. `capture.classify` requires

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

At fixed total energy and those mode energies, the orbital energy over endpoint phases is therefore bounded above by \(E_{\rm orb,out}+E_{\rm int,out}+B_{\rm out}\), with the numerical error margin added (`CaptureResult.endpoint_upper_bound`). This bound permits all mode configurations with the specified per-star energies and need not be attained by phase changes of a particular evolved mode mixture. The main example passes this stronger endpoint check as well. This bound does not hold the mode energies fixed during a subsequent physical encounter, and is not a permanent-capture criterion.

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

The numerical GYRE frequency in cycles per day provides an independent conversion through \(\omega_{\rm phys}=2\pi\,\mathrm{freq}/(86400\,\mathrm s)\). `bintides` reads the GYRE models through `pertde.star.Star` and converts them with `units.CodeUnits`. `TidalBody.omega` is in \(1/t_0\), and `TidalBody.U_bind` defines the positive background binding-energy scale \(E_{{\rm bind},A}=U_AGM_A^2/R_A\). A mode energy divided by this scale is a diagnostic, not a calibrated disruption criterion.

`io.save` writes the sampled states to an NPZ file and the run record to a companion JSON file. Diagnostics are not stored; they are recomputed from the states. The record includes `Binary.spec()`: each star's mass and radius and the mode data actually used (radial orders, frequencies, \(N\), \(D\), surface eigenfunctions). A nonlinear spec also records a coefficient content hash; callers must supply matching coefficient arrays to rebuild it. Density maps need the GYRE model itself, which `from_spec` reloads by default and checks against the record.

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

For the supplied capture example (measured with the original code), reconstructing the displacement gradient from the saved states gives a maximum sampled principal strain of approximately \(0.19\), concentrated in the outer layers. This is a finite spatial and temporal sampling estimate, not a bound over the full continuous fluid. The example demonstrates capture within the retained linear model. Its physical accuracy requires comparison with nonlinear fluid dynamics, independently of its small integration errors.

No damping coefficient is used. If a term \(-2\gamma_{An}p_{An}\) were added, it would remove mode energy at rate \(-2\gamma_{An}p_{An}:p_{An}\) and mode angular momentum at rate \(-2\gamma_{An}\boldsymbol J_{An}\). Heat and background spin reservoirs would be required to track the conserved quantities of that enlarged system. Gravitational-wave losses and relativistic orbital corrections would require their own consistent dynamics and balance laws.

# Part II: Weakly nonlinear tides

Part I is the linear model. Part II keeps the same canonical variables and the same orbital structure and adds the next two orders of the stellar response. Every coefficient below is a Taylor coefficient of one energy functional, and every equation of motion follows from one Hamiltonian; the code implements these formulas and nothing else. Section II.12 lists how each statement is checked.

## II.1 Energy functional and mode expansion

A star is a perfect, adiabatic, self-gravitating fluid. A material element at equilibrium position \(\boldsymbol x\) moves to \(\boldsymbol x+\boldsymbol\xi(\boldsymbol x)\), keeping its entropy and composition. With \(A_{ij}=\partial_j\xi_i\) and \(J=\det(1+A)\), the potential energy of the displaced star is

\[
\mathcal V[\boldsymbol\xi]=\int\rho_0\,e\!\left(\frac{\rho_0}{J}\right)d^3x
-\frac G2\iint\frac{\rho_0\rho_0'\,d^3x\,d^3x'}{|\boldsymbol d+\Delta\boldsymbol\xi|},
\qquad \boldsymbol d=\boldsymbol x-\boldsymbol x',\quad \Delta\boldsymbol\xi=\boldsymbol\xi(\boldsymbol x)-\boldsymbol\xi(\boldsymbol x').
\]

The kinetic energy \(\tfrac12\int\rho_0|\dot{\boldsymbol\xi}|^2\) is exactly quadratic. The displacement is expanded on the retained \(\ell=2\) modes,

\[
\boldsymbol\xi=\sum_{n,\alpha}u_{n\alpha}\boldsymbol\Psi_{n\alpha},
\qquad
\boldsymbol\Psi_{n\alpha}=f_n(r)\,Y_\alpha\,\hat{\boldsymbol r}+h_n(r)\,\nabla_\Omega Y_\alpha,
\qquad
Y_\alpha=\sqrt{\tfrac{15}{8\pi}}\;\hat{\boldsymbol r}\cdot B_\alpha\cdot\hat{\boldsymbol r},
\]

with real unit-normalised harmonics \(Y_\alpha\) and the canonical radial functions

\[
f_n=\frac{\operatorname{sgn}(D_n)\,\xi_{r,n}}{\sqrt{MN_n}},\qquad h_n=\frac{\operatorname{sgn}(D_n)\,\xi_{h,n}}{\sqrt{MN_n}}.
\]

These are the physical displacement per unit canonical amplitude of Part I (the factor \(R\) cancels), so \(\int\rho_0\boldsymbol\Psi_{n\alpha}\cdot\boldsymbol\Psi_{m\beta}\,d^3x=\delta_{nm}\delta_{\alpha\beta}\) and the kinetic energy is \(\tfrac12\sum p:p\). The truncation to retained modes is a Galerkin restriction of \(\mathcal V\): the modes omitted (other radial orders, \(\ell=0,4\)) are set to zero, not eliminated.

Expanding \(\mathcal V\) in \(u\) gives \(\mathcal V_2+\mathcal V_3+\mathcal V_4+O(u^5)\). Only the quadratic part is used by Part I, where \(\mathcal V_2=\tfrac12\sum\omega_n^2u_n:u_n\) because the \(\boldsymbol\Psi\) are eigenmodes; the code checks that its own second-order evaluation reproduces this (II.11).

## II.2 Hamiltonian and equations of motion

The mass quadrupole of the displaced star is exactly quadratic in \(\boldsymbol\xi\), \(Q_{ij}=\int\rho_0\,(x+\xi)_{\langle i}(x+\xi)_{j\rangle}d^3x\). With the angular identity of II.4,

\[
Q_A=\sum_nc_{An}U_{An}+\sum_{nm}\beta_{Anm}\operatorname{STF}(U_{An}U_{Am}),
\qquad U_{An}=\sum_\alpha u_{An\alpha}B_\alpha,
\qquad \operatorname{STF}(X)=\tfrac12(X+X^{\sf T})-\tfrac13\operatorname{tr}X\,\mathbb 1 .
\]

There is no extra factor \(1/2\) in this definition of \(\beta\). The Hamiltonian is Part I's with \(Q_A\) replaced by this physical quadrupole and the intrinsic potential completed to fourth order:

\[
H=\frac{\boldsymbol P^2}{2\mu}-\frac{GM_1M_2}{R}
+\sum_A\Big[\tfrac12\sum_np_{An}:p_{An}+V_A(u_A)\Big]+\frac12\sum_AQ_A:E_A,
\]

\[
V_A=\tfrac12\sum_n\omega_{An}^2u_{An}:u_{An}+V_{3,A}+V_{4,A}.
\]

The equations of motion are \(\dot u=p\), \(\dot{\boldsymbol R}=\boldsymbol P/\mu\) and

\[
\dot p_{An\alpha}=-\frac{\partial V_A}{\partial u_{An\alpha}}-\frac12c_{An}E_{A\alpha}
-\sum_m\beta_{Anm}\operatorname{tr}\!\big(E_AB_\alpha U_{Am}\big),
\]

with the orbital force of Part I evaluated with the physical \(Q_A\), at fixed \(u\). The quadrupole–quadrupole term of Part I remains outside the model. Because \(V_3\), \(V_4\) and \(Q_A\) transform covariantly under rotations, the angular momentum keeps its Part I form \(\boldsymbol J=\mu\boldsymbol R\times\boldsymbol V+2\sum\epsilon_{kij}U_{i\ell}P_{j\ell}\), and \(H\) and \(\boldsymbol J\) are conserved exactly by the flow.

## II.3 Invariant structure of the cubic and quartic terms

Each order is a rotation-invariant polynomial in the five-component mode tensors (``bintides/invariants.py``). Three STF tensors have one invariant, so

\[
V_3=\frac16\sum_{nmp}k_{nmp}\operatorname{tr}(U_nU_mU_p)=\frac16\sum k_{nmp}T_{\alpha\beta\gamma}u_{n\alpha}u_{m\beta}u_{p\gamma},
\qquad T_{\alpha\beta\gamma}=\operatorname{tr}(B_\alpha B_\beta B_\gamma),
\]

with \(k\) fully symmetric; \(k_{nmp}=\sqrt6\,\partial^3\mathcal V/\partial u_{n0}\partial u_{m0}\partial u_{p0}\) since \(T_{000}=1/\sqrt6\). Four STF tensors have the six trace structures \(\operatorname{tr}(AB)\operatorname{tr}(CD)\) (three pairings) and \(\operatorname{tr}(ABCD)\) (three orders), with the single polarised Cayley–Hamilton relation

\[
\operatorname{tr}(ABCD)+\operatorname{tr}(ABDC)+\operatorname{tr}(ACBD)=\tfrac12\big[\operatorname{tr}(AB)\operatorname{tr}(CD)+\operatorname{tr}(AC)\operatorname{tr}(BD)+\operatorname{tr}(AD)\operatorname{tr}(BC)\big],
\]

so they span the five invariants. The quartic potential is

\[
V_4=\frac1{24}\sum_{nmpq}\Big[a_{nmpq}\operatorname{tr}(U_nU_m)\operatorname{tr}(U_pU_q)+b_{nmpq}\operatorname{tr}(U_nU_mU_pU_q)\Big]
\]

over ordered labels. Its canonical form makes \(a\) symmetric under \(n\leftrightarrow m\), \(p\leftrightarrow q\), \((nm)\leftrightarrow(pq)\), \(b\) symmetric under the dihedral group of the trace, and moves the fully symmetric part \(b_S\) of \(b\) into \(a\) as \(a\to a+\tfrac12b_S\). The channels per sorted label multiset are 1, 1, 3, 3, 5 for \(nnnn\), \(nnnm\), \(nnmm\), \(nnmp\), \(nmpq\), \(\binom{N+3}4+N^2(N^2-1)/6\) in all. For one multiplet \(V_4=\tfrac1{24}a_{0000}(u\cdot u)^2\), because \(\operatorname{tr}U^4=\tfrac12(\operatorname{tr}U^2)^2\) for traceless symmetric \(3\times3\) matrices. Two coefficient sets are compared only after canonicalisation or through \(V_4\) at random amplitudes.

## II.4 Coefficients from the energy functional

**Pressure.** Write \(F(J)=\rho_0e(\rho_0/J)\), the internal energy per unit unperturbed volume, and \(t_k=\operatorname{tr}(A^k)\). For adiabatic changes \(de=-p\,d(1/\rho)\), so with \(\Gamma_1=(\partial\ln p/\partial\ln\rho)_{s,X}\), \(\Gamma_1'=(\partial\Gamma_1/\partial\ln\rho)_{s,X}\) and \(\Gamma_1''=(\partial^2\Gamma_1/\partial(\ln\rho)^2)_{s,X}\),

\[
F'(1)=-p_0,\quad F''(1)=\Gamma_1p_0,\quad F'''(1)=-p_0\big[\Gamma_1(\Gamma_1+1)+\Gamma_1'\big],
\]

\[
F''''(1)=p_0\big[\Gamma_1(\Gamma_1+1)(\Gamma_1+2)+3(\Gamma_1+1)\Gamma_1'+\Gamma_1''\big].
\]

These are thermodynamic derivatives at fixed entropy and composition, not derivatives along the stellar profile. The determinant is exactly \(J=1+t_1+\tfrac12(t_1^2-t_2)+\tfrac16(t_1^3-3t_1t_2+2t_3)\), with no quartic term. Expanding \(F(J)\) gives

\[
U_2=\frac12\int p_0\big[(\Gamma_1-1)t_1^2+t_2\big]d^3x,
\]

\[
U_3=-\frac16\int p_0\Big\{\big[(\Gamma_1-1)^2+\Gamma_1'\big]t_1^3+3(\Gamma_1-1)t_1t_2+2t_3\Big\}d^3x,
\]

\[
U_4=\frac1{24}\int p_0\Big\{\big[\Gamma_1(\Gamma_1^2-3\Gamma_1+3)+3(\Gamma_1-1)\Gamma_1'+\Gamma_1''\big]t_1^4
+6\big[\Gamma_1(\Gamma_1-2)+\Gamma_1'\big]t_1^2t_2+3\Gamma_1t_2^2+8\Gamma_1t_1t_3\Big\}d^3x.
\]

\(U_3\) is linear in \(\Gamma_1'\) and \(U_4\) linear in \((\Gamma_1',\Gamma_1'')\); the code keeps those pieces apart (``Couplings.parts``). With \(A=\sum u_{n\alpha}\nabla\boldsymbol\Psi_{n\alpha}\), the gradient of one mode term is a sum of four radial functions, \(f'\), \(h'\), \(f/r\) and \(h/r\), times fixed angular matrices, so each coefficient is a radial integral of products of these functions times an angular integral of products of the matrices. The angular integrand is a polynomial on the sphere and is integrated exactly; the radial integral is done segment by segment between density interfaces.

**Self-gravity, and why the sum \(U_k+W_k\) is not evaluated directly.** Expanding the pair kernel \(W=-\tfrac G2\iint\rho_0\rho_0'/|\boldsymbol d+\Delta\boldsymbol\xi|\) in \(\Delta\boldsymbol\xi=\boldsymbol\xi(\boldsymbol x)-\boldsymbol\xi(\boldsymbol x')\) gives absolutely integrable terms with no derivatives of \(\rho_0\). The sum \(U_k+W_k\) is exact, but for g modes it is a small difference of large terms: at second order for g10 of MAMS1Msun, \(U_2\approx-56\,\omega^2\) and \(W_2\approx+57\,\omega^2\). Any inconsistency between the pressure, gravity and eigenfunction data is amplified accordingly. The code therefore uses the equivalent form of II.8, in which the large terms cancel analytically, point by point. The pair kernel survives as an independent check through the reference package's single-multiplet values (tests).

**Quadratic quadrupole.** The angular identity

\[
\int d\Omega\,\operatorname{STF}\!\Big(\big[a\,(\hat s^{\sf T}B\hat s)\hat s+b\,\nabla_\Omega(\hat s^{\sf T}B\hat s)\big]\otimes\big[c\,(\hat s^{\sf T}C\hat s)\hat s+d\,\nabla_\Omega(\hat s^{\sf T}C\hat s)\big]\Big)
=\frac{8\pi}{105}\big[4ac+6(ad+bc)+30bd\big]\operatorname{STF}(BC)
\]

turns \(\int\rho_0\,\xi_{\langle i}\xi_{j\rangle}\) into

\[
\beta_{nm}=\frac17\int_0^R\rho_0r^2\big[4f_nf_m+6(f_nh_m+h_nf_m)+30h_nh_m\big]dr.
\]

## II.5 Eigenfunction derivatives from the oscillation equations

The pressure terms need \(f'\) and \(h'\). Finite differences of the eigenfunctions are poor exactly where it matters: for g modes \(\nabla\cdot\boldsymbol\xi\) is a small difference of large terms. They are therefore taken from the adiabatic oscillation equations that the eigenfunctions solve, using the background in GYRE's variables: \(V=V_2x^2\), \(c_1\), \(A_s\), \(\Gamma_1\), with \(p_0=GM\rho_0/(Rc_1V_2)\), \(g=GM_r/r^2\) and \(d\ln\rho_0/d\ln r=-V/\Gamma_1-A_s\). With

\[
\Phi'=-\frac{4\pi G}5\left[\frac{\mathcal A(r)}{r^3}+r^2\mathcal B(r)\right],\qquad
\mathcal A=\int_0^r\rho_0s^3(2f+6h)\,ds,\qquad \mathcal B=\int_r^R\rho_0s^{-2}(6h-3f)\,ds,
\]

the derivative-free solution of Poisson's equation (it includes the surface sheet automatically),

\[
p'=\rho_0(\omega^2rh-\Phi'),\qquad \delta p=p'-\rho_0gf,\qquad
\nabla\cdot\boldsymbol\xi\to d=-\frac{\delta p}{\Gamma_1p_0},
\]

\[
f'=d-\frac{2f-6h}r,\qquad h'=\frac{f-h}r+\frac{A_s\,\delta p}{\rho_0\omega^2r^2}.
\]

The first is the continuity equation \(\nabla\cdot\boldsymbol\xi=f'+2f/r-6h/r\). The second combines the horizontal and radial momentum equations. In a convective region (\(A_s=0\)) it reduces to \(h'=(f-h)/r\). The finite-difference values are kept as a diagnostic of the eigenfunction accuracy.

## II.6 Validity, truncation and the tidal-gauge cancellation

The expansion is in displacement gradients. It is valid only while \(|V_3|\) and \(|V_4|\) are small compared with \(V_2\), the material strain is small, and \(J\) stays near one. The implemented validity stop monitors only \(\max(\eta_3,\eta_4)\); per-mode force ratios are reported diagnostics. Material strain and \(J\) are not currently evaluated by this nonlinear pipeline.

There are two further limits:

1. **The truncation is a restriction, not an elimination.** For a long-wavelength tide acting on short-wavelength modes, the large three-mode couplings largely cancel against four-mode terms and against omitted modes in a complete basis (Wu & Goldreich 2001; Weinberg et al. 2012; Venumadhav, Zimmerman & Hirata 2014). An \(\ell=2\)-only truncation keeps the large pieces. A positive static Hessian through the peak field and mode-set convergence are required validation checks; the code does not establish them automatically.
2. **A cubic truncation is unbounded below.** A positive quartic restores a finite minimum. This statement concerns the stellar polynomial only; it does not extend the expansion's validity to large strain.

## II.6a What the 1 M☉ couplings show about truncation

The quartic self-couplings of MAMS1Msun grow steeply with radial order. Examples: \(a_{nnnn}=1.2\times10^7\) (f), \(6.6\times10^{10}\) (g10), \(1.6\times10^{13}\) (p10). They agree with the reference package's single-multiplet values to better than \(10^{-3}\); at fourth order the two formulations coincide.

For g modes they are dominated by the internal-energy term \(\tfrac12\Gamma_1p_0\,j_2^2\), where \(j_2=\tfrac12(t_1^2-t_2)\approx-\tfrac12\operatorname{tr}A^2\). This is the second-order compression forced by the large horizontal motion of a nearly incompressible mode. In a complete basis, the \(\ell=0,2,4\) acoustic response to second order (fast compared with the g modes) relieves this compression. A truncation to \(\ell=2\) cannot.

At the linear static tide of an equal-mass 1 M☉ twin, the quartic force on g10 relative to its restoring force is:

| separation | quartic force / restoring force (g10) |
|---|---|
| \(7R_*\) | 3 |
| \(4R_*\) | 90 |
| \(3R_*\) | 500 |

The quartic static branch then no longer exists. The cubic forces stay below 0.3 for every mode down to \(3R_*\), and the cubic static response differs from the linear one by \(2\times10^{-3}\) at \(7R_*\) and 4% at \(2.5R_*\).

The direct retained-\(\ell=2\) quartic model is exploratory and meaningful only within its declared EOS closure and validity monitor. It is not a substitute for a dynamically retained or consistently eliminated second-order response.

**Diagnosis (2026-10-21).** For single multiplets along \(u=B_0\), \(\tfrac12\Gamma_1p_0j_2^2\) is 100.3% of \(a_{nnnn}\) for g10 and 100.9% for g5. The other pieces cancel the excess: \(\Gamma_1p_0t_1j_3\), \(F'''\), \(F''''\), background and self-gravity together make up at most 0.4%. The pieces of \(A\) that build \(j_2\) are cross terms of radial and horizontal displacement: \((f/r)(h/r)\), \(h'f/r\) and \(f'h/r\). In energy, 55% of \(j_2\) has angular degree \(L=0\), 39% \(L=4\) and 6% \(L=2\) (g10). No \(\ell=2\) mode can cancel the \(L=0\) and \(L=4\) parts.

As a trial, add a second-order flow \(\boldsymbol\eta\) with \(\nabla\cdot\boldsymbol\eta=-j_2\): horizontal for \(L=2,4\), radial for \(L=0\). Evaluate \(V_4[\xi]+3L_3(\xi,\xi,\eta)+V_2[\eta]\) (local terms; the self-gravity of \(\eta\) is not included). The quartic then drops by a factor of:

| mode | factor | \((\omega r/c_s)^2\), \(j_2\)-weighted |
|---|---|---|
| g10 | \(4\times10^4\) | \(2\times10^{-4}\) |
| g5 | \(5\times10^3\) | \(1.6\times10^{-3}\) |
| g2 | \(800\) | \(7.6\times10^{-3}\) |
| f | \(35\) | \(0.16\) |

The p modes are unchanged; their quartic is \(F''''t_1^4/24\), real compression. At the linear static tide of the 1 M☉ twin with all 21 modes, \(V_4/V_2\) goes from \(+0.27\) to \(-8\times10^{-4}\) at \(4R_*\), and from \(+9.5\times10^{-3}\) to \(-2.9\times10^{-5}\) at \(7R_*\). The cubic gives \(V_3/V_2=-2.8\times10^{-3}\) and \(-5.1\times10^{-4}\) there.

Scripts: the session scratchpad's ``quartic_why.py`` and ``quartic_why_static.py``.

## II.8 The form actually evaluated

Hydrostatic equilibrium \(\nabla p_0=-\rho_0g\hat{\boldsymbol n}\) and mass conservation turn the energy into

\[
\mathcal V=\int R(J)\,d^3x+\int\rho_0\,\mathcal B(\boldsymbol\xi)\,d^3x+W[\delta\rho],
\]

where the three pieces are:

- \(R(J)=F(J)-F(1)-F'(1)(J-1)\), the internal energy without its linear part;
- \(\mathcal B=\Phi_0(|\boldsymbol x+\boldsymbol\xi|)-\Phi_0(r)-g\,\hat{\boldsymbol n}\cdot\boldsymbol\Omega\), the background-gravity energy minus the pressure work;
- \(W[\delta\rho]=-\tfrac G2\iint\delta\rho\,\delta\rho'/|\boldsymbol x-\boldsymbol x'|\), the self-energy of the Eulerian density change.

Here \(J-1=\nabla\cdot\boldsymbol\Omega\) exactly, by the Piola identity. The steps are:

- \(\int\rho_0[\Phi_0(\boldsymbol x+\boldsymbol\xi)-\Phi_0]=\int\Phi_0\,\delta\rho\) splits the total gravitational energy into background and self parts.
- \(-\int p_0(J-1)=\int\nabla p_0\cdot\boldsymbol\Omega=-\int\rho_0g\,\hat{\boldsymbol n}\cdot\boldsymbol\Omega\), up to a surface term \(\propto p_0(R)\) that is dropped.

The pressure-work vector and the radial shift are, with \(\boldsymbol x_r=\boldsymbol\xi/r\), \(a=\hat{\boldsymbol n}\cdot\boldsymbol x_r\) and \(b_2=|\boldsymbol x_r|^2-a^2\):

\[
\hat{\boldsymbol n}\cdot\boldsymbol\Omega_2=\tfrac r2\big(a\,t_1-\hat{\boldsymbol n}^{\sf T}A\boldsymbol x_r\big),\qquad
\hat{\boldsymbol n}\cdot\boldsymbol\Omega_3=\tfrac r3\big(j_2a-t_1\hat{\boldsymbol n}^{\sf T}A\boldsymbol x_r+\hat{\boldsymbol n}^{\sf T}A^2\boldsymbol x_r\big),\qquad \boldsymbol\Omega_4=0,
\]

\[
|\boldsymbol x+\boldsymbol\xi|-r=ra+\tfrac r2b_2-\tfrac r2ab_2+r\big(\tfrac12a^2b_2-\tfrac18b_2^2\big)+O(\xi^5),
\]

where \(j_2=\tfrac12(t_1^2-t_2)\) and \(j_3=\det A\). The first expression follows from \(\boldsymbol\Omega_2=\tfrac12(\boldsymbol\xi\,t_1-A\boldsymbol\xi)\) and \(\boldsymbol\Omega_3=\tfrac13\boldsymbol\xi^{\sf T}\operatorname{cof}A\). The radial derivatives of \(\Phi_0\) are

\[
\Phi_0''=4\pi G\rho_0-\frac{2g}r,\qquad
\Phi_0'''=4\pi G\rho_0'-\frac{2\Phi_0''}r+\frac{2g}{r^2},\qquad
\Phi_0''''=4\pi G\rho_0''-\frac{2\Phi_0'''}r+\frac{4\Phi_0''}{r^2}-\frac{4g}{r^3}.
\]

The local densities, written as a radial weight times a polynomial (``bintides/matching/local.py``, ``FORMS``), are:

| order | internal energy \(R\) | \(\rho_0\mathcal B\) |
|---|---|---|
| 2 | \(\Gamma_1p_0\cdot\tfrac12t_1^2\) | \(\rho_0gr\big[\tfrac12b_2-\tfrac12(at_1-\hat n^{\sf T}A x_r)\big]+\rho_0\Phi_0''r^2\cdot\tfrac12a^2\) |
| 3 | \(F''\,t_1j_2+F'''\,t_1^3/6\) | \(\rho_0gr\big[-\tfrac12ab_2-\tfrac13(j_2a-t_1\hat n^{\sf T}Ax_r+\hat n^{\sf T}A^2x_r)\big]+\rho_0\Phi_0''r^2\tfrac12ab_2+\rho_0\Phi_0'''r^3\tfrac16a^3\) |
| 4 | \(F''\tfrac12(j_2^2+2t_1j_3)+F'''\tfrac12t_1^2j_2+F''''t_1^4/24\) | \(\rho_0gr(\tfrac12a^2b_2-\tfrac18b_2^2)+\rho_0\Phi_0''r^2\tfrac12(\tfrac14b_2^2-a^2b_2)+\rho_0\Phi_0'''r^3\tfrac14a^2b_2+\rho_0\Phi_0''''r^4\tfrac1{24}a^4\) |

The \(\rho_0''\) of \(\Phi_0''''\) is integrated by parts along each ray, using \(\partial_r\xi_r=\hat{\boldsymbol n}^{\sf T}A\hat{\boldsymbol n}\):

\[
\frac{4\pi G}{24}\int\rho_0\rho_0''\xi_r^4=-\frac{4\pi G}{24}\int\big[\rho_0'(2\rho_0/r+\rho_0')\xi_r^4+4\rho_0\rho_0'\xi_r^3\,\hat{\boldsymbol n}^{\sf T}A\hat{\boldsymbol n}\big]
+\frac{4\pi G}{24}R^2\rho_0\rho_0'\Big|_R\oint\xi_r^4\,d\Omega .
\]

Only \(\rho_0'\) remains. It is taken from GYRE's \(A_s\), the buoyancy the modes were computed with, and the part of each coupling that contains it is stored separately (``gravity_drho``).

At second order the large horizontal terms \(\tfrac12(g/r)|\boldsymbol\xi_h|^2\) of \(\Phi_0(|\boldsymbol x+\boldsymbol\xi|)\) and of \(g\,\hat{\boldsymbol n}\cdot\boldsymbol\Omega_2\) cancel identically, leaving \(\int\rho_0r^2[(4\pi G\rho_0-4g/r)f_nf_m+(6g/r)(f_nh_m+h_nf_m)]\,dr\). At higher orders the same cancellation happens inside each polynomial, before any integration.

**Assembly.** Each mode field is \(\sum_tR^n_t(r)E^\alpha_t(\hat n)\), with radial factors \(R=(f',h',f/r,h/r)\) and angular pairs \(E_t=(M_t,v_t)\), where \(v_3=Y\hat{\boldsymbol n}\) and \(v_4=\boldsymbol G\). A coupling is then the sum over type tuples of a radial integral times the angular integral of the symmetric multilinear form of the polynomial. That form is obtained by exact polarisation,

\[
L(z_1,\dots,z_k)=\frac1{k!\,2^{k-1}}\sum_{\epsilon_2..\epsilon_k=\pm1}\epsilon_2\cdots\epsilon_k\,P(z_1+\textstyle\sum_i\epsilon_iz_i).
\]

The angular factor is projected on the invariant structures of II.3, and the remainder of that projection is a check of rotation invariance. The relabelling into \((a,b)\) is the same as for a dense tensor.

## II.9 Self-gravity of the density change

By mass conservation, \(\int\delta\rho\,\psi=\sum_j\tfrac1{j!}\int\rho_0\,\boldsymbol\xi^{\otimes j}\!:\!\nabla^j\psi\) for any smooth \(\psi\). The density change therefore enters only through moments that need derivatives of the test function alone. With \(\psi=\psi_k(r)Y_{LM}\), where \(\psi_k\) are quintic B-splines restricted to regular functions (\(\psi^{(m)}(0)=0\) for \(m<L\), and \(\psi'(0)=0\) for \(L=0\)), these moments are the Galerkin loads \(b^{LM}_k\), and

\[
W=-2\pi G\sum_{LM}b^{LM\sf T}S_L^{-1}b^{LM},\qquad
S_L=\int_0^R\big[\psi_k'\psi_l'+L(L+1)\psi_k\psi_l/r^2\big]r^2dr+(L+1)R\,\psi_k(R)\psi_l(R).
\]

The last term of \(S_L\) is the exterior field. \(W\) is the minimum of \(\tfrac1{8\pi G}\int|\nabla\Phi|^2+\int\delta\rho\,\Phi\) over the spline space, so it approaches the exact value from above, with an error quadratic in the error of the potential. Splitting the loads by order in \(\xi\), \(b=b_1+b_2+b_3\), gives

\[
W_2=-2\pi G\,b_1S^{-1}b_1,\qquad W_3=-4\pi G\,b_1S^{-1}b_2,\qquad W_4=-2\pi G\,(b_2S^{-1}b_2+2\,b_1S^{-1}b_3).
\]

Two \(\ell=2\) fields couple only to \(L=0,2,4\), by parity. The Cartesian derivatives \(\nabla^j(\psi Y_{LM})=\sum_i\psi^{(i)}r^{i-j}E^{(j)}_{i,M}\) come from exact polynomial algebra on the sphere. By Wigner–Eckart each pair load is one radial number times a fixed coupling \(C^{LM}_{\alpha\beta}\propto\oint Y_\alpha Y_\beta Y_{LM}\); the code checks this rather than assuming it.

## II.10 Radial quadrature

The integrands are products of up to four eigenfunctions. Quantities whose derivatives are known are interpolated with cubic Hermite polynomials on each grid interval:

- \(f,h\), with slopes \(f',h'\) from II.5;
- \(p_0\), with slope \(-\rho_0g\);
- \(M_r\), with slope \(4\pi r^2\rho_0\);
- \(\rho_0\), with slope from \(A_s\).

\(\Gamma_1\) and the EOS derivatives use a cubic spline on each segment between interfaces. Integrals then use four Gauss–Legendre points per interval. The plain trapezoid rule on GYRE's grid is not accurate enough: for g10, the self-gravity term moved by 30% when the knots were changed. With the Hermite rule, results change by less than \(10^{-6}\,\omega^2\) between two and six points per interval and between knot strides of 2 and 4.

## II.11 Second-order gate and what it measured

The order-2 terms of II.8–II.9 are compared with \(\omega_n^2\delta_{nm}\). So is the variational form \(\int[p'^2/\Gamma_1p_0+\rho_0N^2f^2]+\int\delta\rho\,\Phi'+R^2\rho_0gf^2|_R\), which uses GYRE's \(N^2=gA_s/r\) and is stationary at eigenmodes. For MAMS1Msun with \(n_{pg}=-10\ldots10\):

- the variational form reproduces \(\omega^2\) to better than \(8.5\times10^{-4}\) for every mode, which checks the normalisation, the potential and the units;
- the functional form agrees to better than \(2.2\times10^{-4}\) for p2–p10, but is high by \(5\times10^{-3}\) for f, \(2.6\times10^{-3}\) for p1, and \(0.9\)–\(2.3\times10^{-2}\) for the g modes.

The difference is \(\int\rho_0(g/r)(A_s^{\rm struct}-A_s)f_nf_m\,r^2dr\) to within \(3\times10^{-3}\). Here \(A_s^{\rm struct}=-V/\Gamma_1-d\ln\rho_0/d\ln r\) is the buoyancy of the density profile itself. MESA computes \(A_s\) from EOS gradients, and the two differ by about 1% (2% in the core). The density also integrates to \(1.2\times10^{-4}\) less than \(M_r(R)\).

The energy functional sees only \(\rho_0\), \(p_0\) and \(\Gamma_1\), while the modes were computed with MESA's \(A_s\). The linear Hamiltonian keeps GYRE's \(\omega^2\), so linear results are unchanged. The nonlinear couplings carry this inconsistency, about 1% for g modes, as a model uncertainty. Their \(\rho_0'\)-dependent parts are stored separately so that the sensitivity can be shown. The production matcher requires functional diagonal and normalized off-diagonal errors, and variational diagonal errors, no larger than \(10^{-3}\); it consequently rejects the supplied solar g/f/p1 sets, while the single solar p2 validation mode passes. An override is exploratory and recorded in provenance, not a relaxation inferred by the code. The 28 copied MESA tables provide \(\Gamma_1'\), but not \(\Gamma_1''\), so a MESA-EOS quartic needs new data or a named approximate closure.

## II.11a Dynamics

``Binary(body1, body2, nonlinear=(c1, c2))`` adds \(V_3+V_4\) and \(Q_2\) to the Hamiltonian. The forces are those of II.2, implemented in :mod:`bintides.nonlinear` and :mod:`bintides.system`.

- **Linear limit.** With ``nonlinear=None`` the linear code path is unchanged. With zero couplings the equations agree with it to rounding.
- **Diagnostics.** :func:`~bintides.diagnostics.energies` includes \(V_3+V_4\) in \(E_{\rm modes}\) and \(Q_2\) in \(E_{\rm int}\). :func:`~bintides.diagnostics.energy_rates` uses \(\dot Q=\sum c\,p+2\sum\beta\,{\rm STF}(P_nU_m)\).
- **Static response.** It is a Newton solve continued from zero field. Each step must keep a positive-definite Hessian, otherwise the solve refuses with :class:`~bintides.system.StaticResponseError`. The adiabatic start uses it, with \(p=-H^{-1}\partial_t(\text{force})\).
- **Refusals.** The periodic circular orbit and the capture bound are not available with couplings, and both say so.
- **Validity stop.** ``evolve(..., validity_limit=x)`` stops when \(\max(|V_3|,|V_4|)/V_2>x\).

## II.13 Eliminating the fast second-order flow

**Experimental diagnostic only.** The routines in `matching.elimination` compute
an intrinsic fourth-order energy correction for a restricted gradient-spline
space. They are not assembled into `build_couplings`: eliminating
\(\boldsymbol\eta\) also changes the quadrupole through
\(2\int\rho x_{\langle i}\eta_{j\rangle}\) and requires corresponding
external-field terms, neither of which is implemented. The frequency margin
below is a heuristic sensitivity choice, not a controlled completion of the
stellar response.

The retained \(\ell=2\) modes leave out the flow the star sets up at second order (II.6a). Write \(\boldsymbol\xi=\boldsymbol\xi_1(u)+\boldsymbol\eta\), where \(\boldsymbol\eta=O(u^2)\) lies outside the retained span. The energy to fourth order is

\[
V_4[\xi_1]+3L_3(\xi_1,\xi_1,\eta)+V_2[\eta].
\]

For an exactly self-consistent reconstructed quadratic functional, there is no \(V_2(\xi_1,\eta)\) term because \(\eta\) is mass-orthogonal to the eigenmodes. The experimental calculation neglects the corresponding gate-residual cross term when this ideal identity is not met.

**Which flows are eliminated.** Only fast flows may be eliminated statically. In the anelastic separation, the fast (acoustic) flows are the gradients \(\boldsymbol\eta=\nabla\chi\), because they are mass-orthogonal to every anelastic flow (\(\nabla\cdot\rho_0\boldsymbol\eta=0\)). With \(\chi=\sum_kc_k^{LM}\chi_k(r)Y_{LM}\) for \(L=0,2,4\), quintic B-splines regular at the centre, and \(L=2\) kept mass-orthogonal to the retained modes:

\[
\Delta V_4=\min_c\big[\tfrac12c^{\sf T}Kc+c\cdot F(u)\big].
\]

Here \(K\) is the second-order energy of the flows (local terms plus Galerkin self-gravity). \(F\) is the local cubic cross term plus the self-gravity cross terms \(-4\pi G\,b_1(\eta)S^{-1}b_2(\xi_1,\xi_1)+\int\rho_0(\xi_1\otimes\eta):\nabla\nabla\Phi_1\).

**Wigner–Eckart structure.** By Wigner–Eckart, \(F^{LM}=\sum u_{n\alpha}u_{m\beta}F^L(n,m)C^{LM}_{\alpha\beta}\). So \(\Delta V_4\) has the angular structure \(\sum_MC^{LM}C^{LM}\), the same as the pair self-gravity of II.9.

**Frequency rule.** The static response is accurate only for flows much faster than their driving, which oscillates at up to \(\omega_n+\omega_m\). The flows are therefore expanded in the eigenvectors of \(K\) with respect to their mass matrix, with frequencies \(\omega_e\). A flow is slaved to the pair \((n,m)\) only if \(\omega_e\ge2(\omega_n+\omega_m)\):

\[
\Delta V_4=-\tfrac12\sum_e\omega_e^{-2}\Big(\sum_{nm}s_{e,nm}F_{e,nm}u_nu_m\Big)^2 .
\]

This is a sum of squares, so it only lowers \(V_4\). Slower flows are omitted, like any omitted mode.

**Effect for MAMS1Msun (g10–p10).**

- **g modes.** More than 99.8% of the eliminated response comes from flows faster than \(\omega=50\) (code units), against g-mode pair frequencies below 7. The rule changes nothing for them, and \(a_{nnnn}\) falls by factors of \(10^{-3}\) (g10) to \(6\times10^{-2}\) (g1).
- **f mode.** 92–100% of the response is kept, and \(a\) falls to 8% of its truncated value.
- **p modes.** Their second-order flow sits at their own pair frequencies, where a static response is wrong, so they are not changed.
- **Static tide of the twin.** \(V_4/V_2\) is \(2.6\times10^{-4}\) at \(4R_*\), against \(V_3/V_2=-2.8\times10^{-3}\). The cubic plus quartic static branch exists, with a positive Hessian, down to \(2.2R_*\).

**Checks.**

- The degree-general machinery reproduces GYRE's \(\ell=0\) frequencies to \(10^{-3}\), the \(\ell=4\) f mode to \(1.5\times10^{-3}\) and the \(\ell=4\) p modes to \(1.4\times10^{-4}\). The \(\ell=4\) g modes are off by 1–2%, the \(A_s\) mismatch of II.11.
- The local cross term matches a direct quadrature of \(3L_3\).
- The matrix \(K\) of each degree is positive definite.

## II.12 How each statement is checked

Each statement is checked by tests in ``tests/test_binary_nonlinear_*.py``:

- **Invariants:** the trace structures against explicit Cartesian loops, finite rotations, the channel count as a matrix rank, dense round-trips, and canonical uniqueness.
- **Second order:** the functional and variational forms of II.11 against \(\omega_n^2\delta_{nm}\); the coupling assembly against direct quadrature of the local densities; the Galerkin self-energy against the integral potential of II.5 on a 16-times subdivided grid, and its monotone convergence. This gates which modes may enter.
- **Pressure:** orders 3–4 against exact Taylor coefficients of the discretised \(\int\rho_0e(\rho_0/J)\) with an exact equation of state, along random mode-space directions.
- **Self-gravity:** against an independent Eulerian evaluation on a smooth analytic model for all five channels, ellipsoid energies, and the single-multiplet values of the reference package.
- **Dynamics:** the gradient and Hessian against finite differences; \(\dot H=0\) and \(\dot{\boldsymbol J}=0\) with an independent gradient; rotation, time reversal, body exchange and rescaling; the static second- and third-order response against Newton solves; the amplitude-dependent frequency shift of one multiplet; and unchanged linear goldens when the couplings are zero.
