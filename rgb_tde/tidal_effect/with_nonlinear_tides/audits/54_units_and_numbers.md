# Audit 54: independent unit and final-number audit

Scope: final `results/binary.npz`, `results/capture.npz`, their JSON metadata, `README.md`, `THEORY.md`, and the JSON embedded in `report.html`. No solver code was changed.

## Independent calculation

The calculation used the literal adopted SI constants, without importing conversion constants or diagnostic functions from the solver:

\[
t_0=\sqrt{R_\odot^3/(GM_\odot)},\quad
v_0=\sqrt{GM_\odot/R_\odot},\quad
E_0=GM_\odot^2/R_\odot,\quad
J_0=\sqrt{GM_\odot^3R_\odot}.
\]

| Conversion | Independent value |
|---|---:|
| Time | 1592.858465636675 s |
| Velocity | 436.7619691319684 km/s |
| Energy | 3.79311090499386 × 10^41 J |
| Angular momentum | 6.04188881611826 × 10^44 kg m²/s |

All agree with the implementation and metadata to roundoff. Both main cases have individual stellar masses of 2.9826148060470757 × 10^29 kg and radii of 1.2879231619658928 × 10^8 m. The stellar dynamical time is 327.59214814279744 s.

The global energy unit is distinct from the plotted stellar energy unit:

\[
E_\star=\frac{GM_\star^2}{R_\star}
=\frac{0.15^2}{0.18512622710448365}E_0
=4.61009748306456\times10^{40}\,\mathrm J.
\]

The README and HTML use the correct stellar conversion. No factor-of-two error from two identical stars was found.

For each stored state the audit independently evaluated

\[
E_{\rm orb}=\frac{\mu V^2}{2}-\frac{M_1M_2}{R},\qquad
\boldsymbol e=\frac{\boldsymbol V\times(\boldsymbol R\times\boldsymbol V)}{M_1+M_2}
-\frac{\boldsymbol R}{R}.
\]

The resulting energy and eccentricity arrays match the stored diagnostics exactly at floating-point precision. The endpoint semimajor axis and inferred period were computed from these independently reconstructed quantities.

## Main-case values

| Quantity | Bound binary | First-pass capture |
|---|---:|---:|
| Duration | 47.5349144024 h | 30.3601120972 h |
| Initial orbital energy / E★ | −0.0833333333333 | +0.000100000000000 |
| Final orbital energy / E★ | −0.0833824850433 | −0.000532868844520 |
| Final orbital energy | −3.84401384430 × 10^39 J | −2.45657731893 × 10^37 J |
| Final total mode energy | 2.01096957063 × 10^36 J | 2.91724276132 × 10^37 J |
| First pericenter / R★ | 3.59525856308 | 2.99600217386 |
| Time of first pericenter | 2.97249006431 h | 15.0867959571 h |

The bound case's mean advance, calculated from the unwrapped differences between consecutive event angles, is 0.719850294236 degrees per radial cycle. The reported 0.720-degree value is correct. The eight initial Kepler periods correspond to the reported 47.535 hours.

For the capture endpoint:

\[
a=938.317195951R_\star=0.807819285316\,\mathrm{AU},\qquad
e=0.996799920183,\qquad
P=484.182540771\,\mathrm{days}.
\]

The endpoint osculating period is a point-mass inference. It is not an integrated return time. Both README and HTML state this limitation correctly.

## HTML consistency

The embedded metadata match both JSON files for duration, initial/final orbital energy, unit constants, and pericenter radii. The HTML's full-precision stellar energy unit and endpoint energies match the independently calculated values exactly. Seven-significant-digit animation arrays round the final time by −0.01585 s for the binary and −0.00755 s for the capture. This is display precision only and does not affect metadata or the reported conservation diagnostics.

All numeric values rounded in README agree with the saved runs, including the masses, radii, incoming capture velocity, durations, pericenters, capture energy change, final total mode energy, inferred period, and surface-displacement bound.

## Discrepancies and result

No numerical or dimensional discrepancy found. Minor README presentation defects were reported to the root agent: extra backslashes before closing math delimiters in two unit statements, nested inline math delimiters inside the displayed state vector, and plain parentheses around several intended math fragments. These do not alter scientific content.

Machine-readable independent results are in `54_units_and_numbers.json`.
