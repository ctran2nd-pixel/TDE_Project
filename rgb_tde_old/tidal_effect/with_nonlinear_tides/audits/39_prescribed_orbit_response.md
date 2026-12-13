# Audit 39: independent prescribed-orbit forced response

**Result: pass.** A time-domain modal integration and an independent finite-time Fourier convolution agree for the prescribed point-mass encounter. The comparison validates the force normalization, the oscillator phase convention, and the canonical mode-energy expression. It does not by itself validate the orbit backreaction force, which is intentionally absent from this comparator.

The check reads the initial position, velocity, and final time from `results/capture_point_mass.npz`. It independently integrates the Newtonian relative orbit with total mass `0.3 M_sun`, using dense DOP853 output. Its driving field is computed directly from Cartesian coordinates and explicit STF projections, without calling `BinaryTideCalculator.rhs` or `tidal_components`. The mode coupling is independently reconstructed from the stellar archive as

\[
c_n=\left(\frac{32\pi}{15}MR_\star^2\frac{D_n^2}{N_n}\right)^{1/2}.
\]

For each mode and each of the five STF components, the forced oscillator is

\[
\ddot u_{na}+\omega_n^2u_{na}=F_{na}(t),
\qquad F_{na}=-\frac{c_n}{2}\mathcal E_a(t).
\]

With exactly zero initial displacement and momentum, an independent solution is

\[
p_{na}(T)+i\omega_nu_{na}(T)
=e^{i\omega_nT}\int_0^T F_{na}(t)e^{-i\omega_nt}\,dt.
\]

The direct modal ODE and composite-Simpson Fourier quadrature both use the exact interval `0 <= t <= 68.1899653957948` in code time units. This is the saved point-mass control's outward crossing of the same finite separation where the encounter started, `R = 60 R_star`. No infinite-time or infinite-separation approximation is used. The reintegrated orbit agrees with all saved control positions to `2.37e-13 R_sun`, and its final radius differs from the specified outbound radius by `-2.15e-13 R_sun`.

The independently integrated prescribed response gives, for one star,

\[
E_f=3.795718069497163\times10^{-5},\qquad
E_{\rm all}=3.7957212967231445\times10^{-5},
\]

in units `G M_sun^2 / R_sun`. The full set consists of the archived f mode and ten p modes. Symmetry gives identical energies for the other star.

| Fourier samples | Relative f-mode energy difference from ODE | Relative f-mode phase-space difference |
|---:|---:|---:|
| 32,769 | 6.57e-14 | 1.77e-13 |
| 65,537 | 1.11e-14 | 1.78e-13 |
| 131,073 | 2.89e-15 | 1.75e-13 |

The phase-space norm is `||(omega delta_u, delta_p)|| / ||(omega u, p)||`, with all five f-mode components retained. The two out-of-plane components vanish for this planar encounter. The near-roundoff energy agreement should be understood as agreement between these two implementations for this smooth prescribed driver, rather than a universal accuracy guarantee for every stellar model or trajectory.

The fully coupled trajectory returns to `R = 60 R_star` at `t = 68.61651923754205`, a different time. Its saved endpoint gives

\[
E_f^{\rm coupled}=3.845445592050542\times10^{-5},\qquad
E_{\rm all}^{\rm coupled}=3.845448807577809\times10^{-5}
\]

per star. These are respectively **1.310095%** and **1.310094%** above the prescribed-orbit values. Both runs have identical finite-start positions, velocities, and zero mode amplitudes. Each is compared at its own outward crossing of the same physical separation, not at a shared array index or an arbitrarily shared timestamp. The extra excitation reflects the altered orbital driving produced by backreaction. The final finite-separation mode energies still include the small response to the remaining external tidal field. They are not asserted to equal asymptotic free-oscillation energies at infinity.

The companion script `39_prescribed_orbit_response.py` reproduces the calculation and writes `39_prescribed_orbit_response.json`, which records the complete f-mode phase-space endpoints, energies of all retained modes, quadrature convergence, and orbit-matching errors. No production solver changes were made.
