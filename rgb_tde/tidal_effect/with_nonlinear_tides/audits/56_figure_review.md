# Agent 56: independent scientific figure review

Scope: `make_figures.py`, saved binary and encounter arrays, both overview PNGs, and motion GIFs. The two PDFs are one-page scientific plots exported from the same Matplotlib figures, not long-form documents.

## Checks that passed

- The plotted center positions are `M2/(M1+M2) * R` and `-M1/(M1+M2) * R`. The numerical mass-weighted center is zero in both delivered runs.
- Lengths use the unperturbed radius of star 1. The energy unit is `G M1^2/R1`, with `G = 1` in the saved simulation arrays. The `10^-4` scale on the energy panels is implemented by multiplying the normalized energy by `10^4`.
- Binary time uses the initial Kepler period. The actual saved duration is 47.5349144 h. The first-pass encounter lasts 30.3601121 h.
- Coupled and point-mass curves use the same initial epoch. Their plotted initial time differences are exactly zero. The encounter control is not independently shifted to its own pericenter.
- Measured apsidal angles are unwrapped and measured relative to their first recorded value. No Kepler extrapolation is used to draw a trajectory.
- Encounter orbital energy crosses the explicit zero line from `+1.000000e-4` to approximately `-5.328688e-4` in stellar energy units. Its point-mass reference remains positive.
- Energy conservation includes orbital, mode, and interaction energies. Angular-momentum error is the norm of the difference in the full conserved vector.
- Surface contours reconstruct the canonical coordinates with the sign of the stellar overlap integral, then use both radial and horizontal eigenfunctions. The amplitude is physical, with no visual multiplication. The contours are equatorial sections of the linear displacement field.
- GIFs use saved samples, with the time and separation printed for each displayed frame. The first encounter GIF only displays the near-passage interval. It does not manufacture a later orbit or return.

## Correction made

The old plotter directly indexed `pericenter_times`, so an encounter stopping at surface contact before a pericenter event crashed. It also assumed every endpoint was outgoing.

Added `pericenter_reference`, which uses a recorded event when available and otherwise uses the saved minimum separation. Every fallback caption explicitly identifies the saved minimum and absence of a pericenter event. Point-mass timing uses the same coupled fallback epoch. Snapshot labels, encounter endpoint labels, first-pass claims, and footer termination text now distinguish an outgoing endpoint from contact or a time limit.

The binary apsidal panel now handles fewer than two recorded pericenters. Its footer reports actual simulated duration in initial Kepler periods and does not manufacture an apsidal measurement. Logarithmic conservation limits remain valid when numerical differences are all zero. The animation heading reports the displayed period span.

## Direct regression exercise

Ran:

```sh
python run_examples.py --case capture --modes f --rp-rstar 2.001 --start-rstar 6 --max-step-dyn 0.5 --output ../audits/56_contact_case
python make_figures.py --case capture --results ../audits/56_contact_case --gif
```

The coupled run terminates at spherical contact after 2112.8437 s, with an empty pericenter-event list and `first_pass_capture = false`. PNG, PDF, and GIF generation all completed. The inspected PNG says that contact was reached, uses a final energy label, and makes no capture claim. This deliberately close test only exercises output robustness. It is not offered as a physically valid linear-tide collision simulation.

## Visual verification

Inspected both delivered overview PNGs at full native resolution. Labels, legends, zero lines, physical units, and first-pass qualifications are readable without clipping. Inspected the contact fallback overview. Inspected the bound GIF midpoint and encounter GIF first, midpoint, and final frames. The stellar shapes, instantaneous cursor, timestamp, and saved trajectory agree.

Regenerated both delivered PNG/PDF/GIF sets with the corrected plotter. `pdfinfo` confirms one page in each PDF, with matching 1152 by 698.4 pt page size. Both GIFs contain 90 frames at 1060 by 560 pixels.

No core equations, simulation arrays, HTML report, or stellar data were modified.
