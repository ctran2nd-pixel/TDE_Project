# Reviewer 20: bound eccentric binary result

Reviewed `results/binary_initial.npz` and its JSON metadata without changing source or rerunning the integration. This result evolves two identical 0.15 solar-mass stars, each of radius 0.1851262271 solar radii, with all 11 supplied quadrupolar modes (orders 0 through 10). Initial osculating elements are a = 6 stellar radii and e = 0.4, with adiabatic mode initial data. The saved duration is 8 initial Kepler periods, 47.5349144 hours; P0 = 5.94186430 hours. There are 3,601 uniformly spaced output samples.

## Orbit and pericenters

I reconstructed pericenters by fitting a cubic Hermite interpolant to the saved relative position and velocity and solving R(t) dot V(t) = 0 across incoming-to-outgoing crossings. The apsidal angle is the unwrapped polar angle of the relative separation at each minimum. Its advance is the change between successive pericenters minus 2 pi.

| Passage | t/P0 | Separation / stellar radius | Cumulative apsidal advance after first passage, deg |
| --- | ---: | ---: | ---: |
| 1 | 0.500262267 | 3.595258560 | 0 |
| 2 | 1.500766140 | 3.595324077 | 0.706847940 |
| 3 | 2.501210357 | 3.595448369 | 1.416533897 |
| 4 | 3.501561376 | 3.595619382 | 2.130584873 |
| 5 | 4.501793486 | 3.595822124 | 2.849849333 |
| 6 | 5.501890038 | 3.596041159 | 3.574531886 |
| 7 | 6.501843454 | 3.596262541 | 4.304364315 |
| 8 | 7.501654298 | 3.596474924 | 5.038803716 |

The seven individual advances are 0.706848, 0.709686, 0.714051, 0.719264, 0.724683, 0.729832, and 0.734439 degrees. Their mean is 0.719829 degrees per radial cycle. Successive radial periods range from 1.00050387 P0 to 0.99981084 P0.

As an extraction check, I repeated the pericenter determination with a position-only cubic spline. Differences are below 3.3e-11 stellar radii in pericenter separation, 1.5e-10 P0 in timing, and 1.4e-7 degrees in apsidal angle. Thus the measured approximately 0.72-degree advance is well resolved by the saved orbital samples. This is an output-interpolation check; it does not replace integration-tolerance convergence.

The osculating eccentricity ranges from 0.3994574373 to 0.4015795120 and finishes at 0.3994586713. The corresponding osculating semimajor axis ranges from 5.99639834 to 6.00793932 stellar radii. The point-mass orbital energy is negative at every saved time, and eight returning pericenters directly demonstrate that this simulated orbit stays bound over the integration.

For reference, the static Love number inferred from this same mode set is k2 = 0.1462752373. To first perturbative order the adiabatic potential gives

    Delta varpi_ad = 2 pi * 15 * sum_A [k2_A (M_B/M_A) (R_A/a)^5]
                    * (1 + 3 e^2/2 + e^4/8)/(1-e^2)^5
                  = 0.6039248303 degrees per orbit.

The larger and slowly varying dynamical result is compatible with frequency-dependent tidal response and evolving free-mode phases. The static expression alone is not a benchmark that a dynamical-tide run should reproduce exactly.

## Energy and angular momentum exchange

The following energies use G = solar mass = solar radius = 1, with one energy unit equal to 3.793110905e41 joules.

| Quantity | Initial | Final | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Orbital energy | -0.01012822456 | -0.01013419839 | -0.01013430795 | -0.01011484040 |
| Sum of both mode energies | 1.015064071e-7 | 5.301636633e-6 | 8.893231348e-8 | 4.893505437e-5 |
| Interaction energy | -2.024275664e-7 | 5.712768896e-7 | -4.930715103e-5 | 1.115427356e-6 |

The final-minus-initial changes satisfy

    Delta E_orb   = -5.973834683e-6,
    Delta E_modes = +5.200130226e-6,
    Delta E_int   = +7.737044560e-7.

The maximum total-energy drift is 1.963706975e-15, or 1.938826886e-13 of the initial total binding energy. Dividing by the actual peak-to-peak mode-energy variation gives 4.020190124e-11. The JSON field named `energy_error_over_exchange_scale` uses max(initial orbital binding, maximum mode energy), which in this run equals the initial orbital binding; its name should not be interpreted as an error relative to the smaller actual exchange.

The largest increase of total mode energy is 0.4821531% of the initial orbital binding. The orbital energy peak-to-peak excursion is 0.1922109% of that binding. Its endpoint becomes more negative by 0.0589821%.

In angular momentum units of 6.041888816e44 kg m^2/s:

    J_orb,z initially = 0.0396799516321,
    J_orb,z finally   = 0.0396784720524,
    Delta J_orb,z     = -1.479579710e-6,
    Delta J_modes,z   = +1.479579710e-6.

The orbital angular momentum peak-to-peak excursion is 0.0283506% of its initial value, and its endpoint decrease is 0.00372878%. Relative total angular momentum drift is 1.52e-14. Equal stars receive equal mode energies by symmetry.

## Deformation and separation

The largest mode energy per star is 2.360134798e-4 of its stellar binding energy, and the maximum mass-weighted RMS displacement is 0.0123085190 stellar radii. The stored maximum surface-displacement diagnostic is 0.0424567843 stellar radii, evaluated on 14 directions.

I independently reconstructed the surface displacement tensors from the saved mode amplitudes and eigenfunctions. With radial tensor A and horizontal tensor B,

    |xi(n)|^2 / R_star^2 = (n.A.n)^2
                          + 4 [n.B^2.n - (n.B.n)^2].

Sampling 4,096 sphere directions at every saved time, followed by optimization of the strongest direction, gives 0.0430123951 at a saved time. A local cubic time interpolation and direction optimization give an estimated maximum of 0.0430133758 at t/P0 = 7.50865661. The 14-direction diagnostic therefore underestimates this maximum by about 1.3% relative. This refined value is a numerical estimate, not a certified continuous-time global maximum.

The smallest pericenter is 1.79762928 times the sum of the background stellar radii. Inflating each radius by the largest estimated surface displacement still leaves a conservative geometric gap of approximately 0.2794 solar radii. The run ends at its prescribed time limit; the background-surface contact event never triggers.

## Interpretation

The integration demonstrates a bound, noncontact eccentric binary with appreciable, resolved apsidal precession and reversible tidal exchange. Its finite-duration endpoint changes should not be described as dissipative circularization or monotonic inspiral: there is no damping in these equations, and later orbital passages can return energy and angular momentum from the modes.

The osculating elements are those of the instantaneous point-mass Kepler problem inferred from R and V. They give useful diagnostics, but they vary even in a conservative system because the tidal interaction energy and the mode energies are separate dynamical reservoirs. In particular, Delta E_orb = -Delta E_modes is not exact between these finite-separation endpoints; Delta E_int is significant and must be included. The measured pericenter directions characterize the actual coupled trajectory more directly than an assumed fixed Kepler ellipse.
