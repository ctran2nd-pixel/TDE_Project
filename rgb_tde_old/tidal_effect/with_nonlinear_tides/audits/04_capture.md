# Audit 04: conservative tidal capture and concrete encounter parameters

Independent numerical checks performed directly against the supplied GYRE/MESA files. No production solver code was used or edited.

## Recommended production demonstration

Use two identical `MAMS0p15Msun` stars, initially without mode excitation, with nominal Kepler pericenter `rp = 3 Rstar`, asymptotic relative speed `vinf = 0.02 sqrt(G Mstar / Rstar)`, and initial center separation `R0 = 60 Rstar`. Integrate past pericenter until the outgoing separation first reaches `60 Rstar`. Retain all 11 supplied modes (one f mode and ten p modes).

Actual stellar data:

- Mstar = 0.15000074462115648 Msun = 2.9826148060470755e32 g.
- Rstar = 0.18512622710448365 Rsun = 1.2879231619658928e10 cm.
- Dynamical time = sqrt(Rstar^3/(G Mstar)) = 327.5921481427975 s.
- Dynamical velocity = 393.1483612374271 km/s; vinf = 7.862967224748542 km/s.
- Nominal pericenter = 0.5553786813134509 Rsun.
- f-mode frequency = 1.4477662970484946 sqrt(G Mstar/Rstar^3).
- Sum of supplied-mode static deformabilities: lambda/(Rstar^5/G) = 0.09751682483967818.

This parameter choice gives a robust, noncontact, small-deformation first-pass capture in an independently coded coupled solver.

## Independent coupled integration

Use G=Mstar=Rstar=1. Thus total mass is 2, reduced mass is 1/2, and energy unit is G Mstar^2/Rstar. The equal stars remain identical by symmetry, so only one copy of the mode coordinates needs to be evolved while their force, energy, and angular momentum contributions are each counted twice.

I used orthonormal planar STF coordinates with basis

B0 = diag(-1,-1,2)/sqrt(6),
B1 = diag(1,-1,0)/sqrt(2),
B2 = (ex ey + ey ex)/sqrt(2).

For each radial mode, canonically normalize x_n = sqrt((8 pi/15) N_n) q_n, absorbing the arbitrary eigenfunction sign into x_n. Define kappa_n = sqrt((32 pi/15) D_n^2/N_n). Then one-star quadrupole is Q = sum_n kappa_n x_n, and the mode equation is

xddot_n + omega_n^2 x_n = -(kappa_n/2) E.

The total quadrupole in the orbital force is 2Q. Integrator: DOP853, rtol=2e-10, atol=1e-12, max_step=0.08 dynamical times. Initial modes and mode velocities are zero.

Results, all in the dimensionless units above unless stated:

| Diagnostic | Value |
|---|---:|
| Incoming orbital energy | +1.0000000000000286e-4 |
| Minimum center separation | 2.9960021775502104 |
| Outgoing orbital energy at R=60 | -5.328688445195226e-4 |
| Outgoing combined mode energy | 6.327941593523758e-4 |
| Outgoing interaction energy | 7.4685167587797e-8 |
| Max absolute total-energy drift | 6.62e-16 |
| Max sampled equatorial surface displacement / Rstar | 0.07649283405522554 |
| Duration of computed encounter | 333.635601981515 tdyn = 30.360112097233298 h |
| Integration steps | 4173 |

The displacement check used the supplied radial AND horizontal surface eigenfunctions, all supplied modes, and 180 azimuthal directions. This is a sampled equatorial maximum, not an asserted rigorous maximum over the full three-dimensional surface.

Post-passage osculating semimajor axis is about 938.3172 Rstar = 0.8078193 AU, with a Kepler period about 484.1825 days. The short encounter computation does not reach apocenter or the next pericenter. Any plotted subsequent osculating Kepler ellipse should explicitly be identified as an extrapolation, not an integrated tide-coupled trajectory.

## Incoming initial data

For relative separation vector (R0,0), define orbital specific angular momentum

h = rp sqrt(vinf^2 + 2G(M1+M2)/rp).

Then set vy=h/R0 and vx=-sqrt(vinf^2+2G(M1+M2)/R0-vy^2). This gives exactly Eorb,in = mu vinf^2/2 > 0 for the point-mass orbital part. The specified rp is a nominal Kepler pericenter; the actual coupled pericenter shifts, as the measured value 2.996002 demonstrates.

Zero modes at finite R0 are a well-defined initial condition, but differ slightly from an encounter with zero modes at past infinity. Another useful finite-start condition is q=-D E/(N omega^2), qdot=-D Edot/(N omega^2), which follows the leading adiabatic tide. In the latter case the full initial energy includes the mode and interaction terms and therefore differs from the nominal orbital energy. Record all three separately.

The error due to zero initial modes cannot be bounded using the initial static tide energy alone: the small omitted prehistory causes a free oscillation which can interfere linearly with the subsequently excited modes.

I directly checked the finite-start effect, with the same nominal rp=3 and vinf=.02, all 11 modes, zero initial modes, and a common outgoing measurement radius R=60:

| Incoming starting separation | Outgoing Eorb | Outgoing Emode,total |
|---|---:|---:|
| 30 | -5.326187574222381e-4 | 6.325440563207562e-4 |
| 60 | -5.328688445197620e-4 | 6.327941593512557e-4 |
| 120 | -5.328074987617955e-4 | 6.327328059696850e-4 |

The 60-to-120 change in outgoing orbital energy is 6.13e-8, about 1.15e-4 of its magnitude. The capture classification is insensitive to this initial-state truncation.

## Honest capture classification

A first-pass capture requires:

1. Positive incoming orbital energy, measured where interaction energy is small.
2. A completed closest approach without stellar contact within the model.
3. Negative outgoing orbital energy measured after the tide-driving episode, where the interaction energy is small compared with the binding energy and the orbital energy has settled to small oscillations around a negative value.
4. Conserved total energy and angular momentum within numerical error for a conservative run.

The interaction energy must be displayed or reported. For the recommended run, |Eint,out/Eorb,out| is about 1.4e-4 and the post-encounter orbital energy is safely negative.

With no damping, the excited modes store the removed orbital energy coherently. They can transfer some energy back on later passages. A successful first passage therefore demonstrates conservative first-pass tidal capture, not permanent survival or circularization. Those require later passages and/or explicitly modeled mode damping with an energy and angular-momentum sink ledger. Do not add damping silently to force capture.

At small separations use at least center separation > R1+R2 as a stop criterion and monitor the actual deformed surface gap. The chosen rp=3 has a large gap and an observed maximum surface displacement less than .077 Rstar, so it avoids contact comfortably at this order. Linearity still needs diagnostics; conservation alone does not validate the stellar perturbation approximation.

## Independent weak-backreaction estimates

For a prescribed parabolic trajectory and initially unexcited identical stars, the asymptotic total mode energy is

DeltaE = (8 pi/15) sum_n (D_n^2/N_n) sum_ij |integral_{-infinity}^{infinity} dt E_ij(t) exp(i omega_n t)|^2

in G=Mstar=Rstar=1 units. The corresponding near-parabolic capture speed threshold is vinf,crit=2 sqrt(DeltaE). I evaluated these integrals using separate cosine/sine Fourier quadratures of the analytic parabolic tide.

| Stellar model | rp/Rstar | DeltaE/(G Mstar^2/Rstar), both stars | vinf,crit / sqrt(G Mstar/Rstar) |
|---|---:|---:|---:|
| MAMS0p15Msun | 2.5 | 4.95203826e-3 | 0.14074144 |
| MAMS0p15Msun | 3.0 | 6.23897448e-4 | 0.04995588 |
| MAMS0p15Msun | 3.5 | 6.02772989e-5 | 0.01552769 |
| MAMS0p15Msun | 4.0 | 4.60879864e-6 | 0.00429362 |
| MAMS0p3Msun | 3.0 | 3.27941305e-4 | 0.03621830 |
| MAMS0p5Msun | 3.0 | 1.53381558e-4 | 0.02476946 |
| MAMS1Msun | 3.0 | 1.84597340e-5 | 0.00859296 |
| MAMS2Msun | 3.0 | 1.82953592e-6 | 0.00270521 |

These are independent perturbative benchmarks, not the fully coupled capture thresholds. They explain why the low-mass supplied model is a convenient clear demonstration. The all-mode coupled energy deposited in the recommended case differs from the parabolic estimate by about 1.4%, consistent with weak orbital feedback and the slightly hyperbolic initial orbit.
