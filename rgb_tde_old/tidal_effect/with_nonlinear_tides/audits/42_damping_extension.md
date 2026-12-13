# Audit 42 — damping, heat, spin, and radiation reservoirs

**Status: PASS for the present conservative model.** This is an independent derivation of a possible future extension. No damping term was implemented and no dissipative trajectory was simulated. The final paragraph of `THEORY.md` has the correct factors of two. It could be expanded with the reservoir distinction below if dissipative capture is implemented later.

## Inspected model and notation

Inspected `THEORY.md`, the canonical right-hand side and diagnostics in `binary_tides.py`, and the meaning of `gamma` in `build_stellar_models.py`. For each radial multiplet, all five STF components share one positive frequency. Define

\[
H=E_{\rm orb}+E_{\rm modes}+E_{\rm int},\qquad
\boldsymbol J=\boldsymbol J_{\rm orb}+\sum_{A,n}\boldsymbol J_{An},
\]

\[
J_{An,k}=2\epsilon_{kij}u_{An,i\ell}p_{An,j\ell},\qquad
E_{An}=\frac12(p_{An}:p_{An}+\omega_{An}^2u_{An}:u_{An}).
\]

The present `rhs` contains only the conservative restoring and tidal forcing terms. In particular, **`Star.gamma` is the original dimensionless PerTDE disruption threshold, not a damping rate**. A future rate should have a distinct name, for example `damping_rate`, and dimensions of inverse time.

## Exact effect of the proposed inertial-frame drag

Consider adding the hypothetical force

\[
F_{An}=-2\gamma_{An}p_{An},\qquad \gamma_{An}\geq0,
\]

to \(\dot p_{An}\), with one scalar rate for an entire five-component multiplet. The dissipative contributions follow directly from the Hamiltonian and rotational charge,

\[
\left.\dot H\right|_{\rm d}
=\sum_{A,n}p_{An}:F_{An}
=-2\sum_{A,n}\gamma_{An}p_{An}:p_{An},
\]

\[
\left.\dot J_{An,k}\right|_{\rm d}
=2\epsilon_{kij}u_{An,i\ell}F_{An,j\ell}
=-2\gamma_{An}J_{An,k}.
\]

The \(\dot u=p\) contribution to \(\dot{\boldsymbol J}_{An}\) vanishes because it contracts an antisymmetric tensor with \(p_{i\ell}p_{j\ell}\). The isotropic restoring term vanishes for the same reason. Conservative tidal torque still transfers angular momentum between orbit and modes, so it cancels in the total. Thus

\[
\left.\dot{\boldsymbol J}\right|_{\rm d}
=-2\sum_{A,n}\gamma_{An}\boldsymbol J_{An}.
\]

The instantaneous energy-loss rate is \(-2\gamma p:p\), not generally \(-2\gamma E_{An}\). For weakly damped free oscillations the latter is the cycle-averaged relation. The amplitude decay rate is \(\gamma\), while the free multiplet angular momentum decays exactly at rate \(2\gamma\). These statements assume isotropic damping within the degenerate multiplet. Assigning different fixed-frame rates to its five components changes the rotational properties and invalidates the simple scalar decay law.

## Internal dissipation requires two reservoir accounts

Let \(\boldsymbol S_A\) denote the angular momentum deposited in unresolved stellar rotation or mean flows, and let \(E_{{\rm spin},A}(\boldsymbol S_A)\) be a chosen reservoir energy. Define

\[
\boldsymbol\Omega_A=\frac{\partial E_{{\rm spin},A}}{\partial\boldsymbol S_A},\qquad
\dot{\boldsymbol S}_A=2\sum_n\gamma_{An}\boldsymbol J_{An},\qquad
D_A=2\sum_n\gamma_{An}p_{An}:p_{An}.
\]

For a fixed scalar moment of inertia one possible closure is \(E_{{\rm spin},A}=S_A^2/(2I_A)\). Rigid rotation is not implied by mode damping and must be justified if used. With fixed reservoir parameters, consistent thermal bookkeeping is

\[
\boxed{\dot E_{{\rm heat},A}
=D_A-\boldsymbol\Omega_A\cdot\dot{\boldsymbol S}_A.}
\]

Then

\[
\frac{d}{dt}\left(H+\sum_AE_{{\rm spin},A}+E_{{\rm heat},A}\right)=0,
\qquad
\frac{d}{dt}\left(\boldsymbol J+\sum_A\boldsymbol S_A\right)=0.
\]

Depositing all of \(D_A\) into heat while also increasing rotational kinetic energy would double-count energy. At the initial nonrotating state, the spin-work term is zero. For an initially nonrotating star with a short, small-amplitude perturbation, deposited spin is second order in mode amplitude and its rigid-rotation energy is fourth order. That ordering can justify a leading-order heat approximation over a limited interval. It does not justify keeping a growing background spin dynamically inert over long evolution.

An arbitrary inertial drag does not guarantee a positive heat rate after appreciable spin has accumulated. This is a warning that a bookkeeping reservoir alone does not turn the original nonrotating mode model into a physical rotating-star model.

## A positive-heat example, not a complete rotating-star implementation

Define the infinitesimal rotation generator acting on a symmetric tensor by

\[
\mathcal G_{\boldsymbol\Omega}u
=W_{\boldsymbol\Omega}u-uW_{\boldsymbol\Omega},\qquad
W_{\boldsymbol\Omega}\boldsymbol x=\boldsymbol\Omega\times\boldsymbol x.
\]

For the rotational torque functional

\[
\tau_k(u,F)=2\epsilon_{kij}u_{i\ell}F_{j\ell},
\]

the exact identity is

\[
F:\mathcal G_{\boldsymbol\Omega}u=\boldsymbol\Omega\cdot\boldsymbol\tau(u,F).
\]

A phenomenological drag relative to the rotating reservoir would use

\[
w_{An}=p_{An}-\mathcal G_{\boldsymbol\Omega_A}u_{An},\qquad
F_{An}=-2\gamma_{An}w_{An},\qquad
\dot{\boldsymbol S}_A=-\sum_n\boldsymbol\tau(u_{An},F_{An}).
\]

The combined mechanical power is then

\[
\dot H+\sum_A\dot E_{{\rm spin},A}
=\sum_{A,n}F_{An}:w_{An}
=-2\sum_{A,n}\gamma_{An}w_{An}:w_{An},
\]

so setting \(\dot E_{{\rm heat},A}=2\sum_n\gamma_{An}w_{An}:w_{An}\) preserves energy and gives nonnegative heating. This provides a consistency check for a future closure. It does not supply physical damping rates, differential rotation, spin-modified eigenfunctions, Coriolis terms, centrifugal deformation, or structural evolution. Those effects require an enlarged stellar model when relevant.

The physical distinction between wave energy transport, stellar spin-up, and thermal deposition is also discussed in Fuller & Lai, *Dynamical tides in compact white dwarf binaries: tidal synchronization and dissipation* (2012), Sections 4 and 8, [doi:10.1111/j.1365-2966.2011.20320.x](https://doi.org/10.1111/j.1365-2966.2011.20320.x). No white-dwarf damping prescription or numerical rate from that paper is imported here.

## Gravitational-wave escape is a different balance problem

Internal damping transfers energy and angular momentum to material degrees of freedom of the stars. Escaping gravitational waves carry both away from the material system. A radiation-reaction extension must therefore balance the appropriate mechanical and near-zone energy and angular momentum against the outgoing fluxes. It must not deposit those same escaped fluxes into stellar heat and spin reservoirs. Care is required about averaging and near-zone total-derivative terms when imposing instantaneous balance.

At leading mass-quadrupole order the radiation source includes

\[
I^{\rm total}_{ij}
=\mu\left(R_iR_j-\frac13R^2\delta_{ij}\right)+Q_{1,ij}+Q_{2,ij}.
\]

This follows by translating both stellar quadrupoles to the center-of-mass frame. Radiation based on the complete source includes orbital and stellar contributions and their interference. Arbitrary independent constants in \(-2\gamma p\) are not a substitute for a consistently derived orbital and mode radiation-reaction model. The current Newtonian solver includes none of these losses.

## Verification and consequence for the delivered capture

`42_damping_algebra.py` independently constructs random STF tensors without importing the simulator. It checks the rotational power identity, the factor-two angular momentum decay, the inertial-drag reservoir balance, and the positive-heat corotating balance for 1,000 cases using seed 42064. The maximum absolute residual is \(3.41\times10^{-13}\), with the other three below \(1.43\times10^{-14}\). Every corotating heat rate is nonnegative. The script performs algebraic checks only and does not evolve a damped orbit.

The delivered example remains **first-passage conservative tidal capture**. Its negative outgoing orbital energy does not rely on any of the hypothetical damping mechanisms above. Whether later passages unbind it, dissipatively stabilize it, or change its stellar structure remains outside the simulated interval and the implemented model.
