# Agent 24 — figures, animation, and interpretation audit

Implemented `PerTDE-binary/make_figures.py`. The generator reads the final
`results/binary.npz`, `capture.npz`, their JSON metadata, and corresponding
point-mass controls. It writes six-panel PNG/PDF overviews and optional
90-frame GIF animations. Reproduction command:

```bash
python make_figures.py --case all --gif
```

## Physical definitions verified

- Both actual center-of-mass trajectories are plotted. The saved coordinate is
  the relative separation `R=z1-z2`, so `z1=M2/(M1+M2) R` and
  `z2=-M1/(M1+M2) R`; the plot origin is the binary center of mass.
- All lengths use the unperturbed radius of star 1. Energy changes and orbital
  energies use the explicit scale `E_star=G M1^2/R1`; graph units are
  `10^-4 E_star`. Energy exchange includes orbital, mode, and interaction energy.
- Binary time is `t/P0`, where `P0` is the initial point-mass osculating Kepler
  period. Capture time is elapsed physical hours from the *coupled* first
  pericenter. The point-mass control retains the same incoming time origin; it
  is not separately shifted to hide timing differences.
- Pericenter surface snapshots are the nearest actual saved samples. Their
  labels use that sample's time and separation, rather than the event-root
  value. A white dashed circle gives the undeformed surface at the current COM.
- Surface contours use the supplied GYRE radial and horizontal eigenfunctions.
  Canonical amplitudes are converted through
  `q_n=sign(D_n) u_n/sqrt[(8pi/15) M Rstar^2 N_n]`.
  With unit surface direction `n`, the displacement is
  `sum_modes [xi_r q_nn n + 2 xi_h (q n-q_nn n)] Rstar`.
  No deformation amplification, unphysical star radius scaling, or density
  inference is applied. This is the linear Lagrangian surface contour.
- Conservation curves display `abs(E_total-E_total[0])/E_star` and
  `norm(J_total-J_total[0])/norm(J_total[0])`. Exact-zero floating-point samples
  are omitted on the log axis. They are not assigned a fabricated positive
  error.
- Binary apsidal advance is measured using the solver's actual pericenter
  event angles, unwrapped and measured relative to the first event. The
  corresponding point-mass control is plotted independently.

## Capture interpretation

The full simulated trajectory spans incoming through outgoing separation
60 Rstar, about 30.36 hours. The energy zoom spans -2 to +2 hours around
pericenter and the animation spans -1.5 to +1.5 hours. The overviews also show
the full time and spatial ranges, so the close-encounter zoom does not hide
the actual simulation duration. The output energy is evaluated at the saved
outbound endpoint; the overview's positive-to-negative orbital energy
transition is compared to an initially identical point-mass encounter.

The total conservative energy remains conserved while the outgoing orbital
energy is negative. The figures label the outcome as first-pass binding.
They explicitly state that subsequent return and permanent capture were not
simulated. No inferred large ellipse, apocenter, orbital return, damping,
merger, or capture permanence is fabricated in a plot or animation.

## Output QA

Both overview PNGs and middle frames of both GIFs were opened and inspected.
The six panels retain readable equation labels, legends, and physical units.
Footer and axis-label spacing was corrected following visual inspection.
Both GIFs contain 90 actual-sample frames and use physical COM and surface
coordinates. The final figures were regenerated after the parent updated the
diagnostic metadata and surface enclosure bound.

Outputs:

- `results/binary_overview.png`, `results/binary_overview.pdf`
- `results/capture_overview.png`, `results/capture_overview.pdf`
- `results/binary_motion.gif`, `results/capture_motion.gif`

Only `make_figures.py` was modified in the code package by this agent.
