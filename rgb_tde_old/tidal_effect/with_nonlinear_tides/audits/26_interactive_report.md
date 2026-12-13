# Audit 26 — interactive numerical report

Scope: reproducible visualization and data-to-display validation. This is a focused implementation audit, not an independent end-to-end derivation of the equations of motion.

## Deliverables

- `PerTDE-binary/make_report.py`
- `PerTDE-binary/report.html`, 1.51 MiB at the audited generation

Run `python make_report.py` after regenerating the examples. The script loads `results/binary.npz`, `results/capture.npz`, their JSON metadata, both point-mass controls, and `results/summary.json`. It rejects inconsistent case metadata and summary values for initial and final orbital energy, duration, and stellar identity. The HTML embeds all data and uses no network dependencies.

The report includes two selectable scenarios, playback, pause, a time slider, a speed selector, a pericenter button, optional close encounter framing, physical times, center-of-mass orbits, a point-mass control, stellar material surface curves, energy exchange, and invariant diagnostics. Playback stops at the end of each simulated interval and does not extrapolate a captured return.

## Physical mapping

The orbit coordinates are saved relative positions divided by the first stellar radius. Stellar centers are placed at `M2/(M1+M2) R` and `-M1/(M1+M2) R`.

Surface reconstruction uses the same fixed STF basis as the solver. Canonical coordinates are converted using

\[
q_{n,a}=\frac{\operatorname{sgn}(D_n)u_{n,a}}
{\sqrt{(8\pi/15)MR_\star^2N_n}},
\]

with sign zero set to positive one. The radial and horizontal surface tensors are

\[
A_{ij}=\sum_{n,a}q_{n,a}\xi_{r,n}(1)B^a_{ij},\qquad
B_{ij}=\sum_{n,a}q_{n,a}\xi_{h,n}(1)B^a_{ij}.
\]

The displayed material curve is

\[
\frac{\boldsymbol x}{R_\star}
=\boldsymbol n+(\boldsymbol n\cdot A\boldsymbol n)\boldsymbol n
+2\left[B\boldsymbol n-(\boldsymbol n\cdot B\boldsymbol n)\boldsymbol n\right],
\]

sampled at 129 equally spaced equatorial directions. The two supplied trajectories are planar and have zero out-of-plane STF components, so this is an actual material surface curve in the orbital plane. The code does not amplify displacement. Its two centered surface panels share the same length scale, independent of the separate orbital framing.

Energy units are `E_star = G M1^2/R1`. Orbital energy cards show absolute initial and final values. The bound-binary chart subtracts each component's initial value to reveal exchange. The capture chart shows absolute component energies. Total-energy and angular-momentum errors are recomputed from the complete stored diagnostic arrays, before animation downsampling or rounding. The report does not reuse the formerly ambiguous `energy_error_over_exchange_scale` label.

## Checks performed

- HTML generation succeeds from saved data and produces 2401 animation samples per case.
- Generated JavaScript passes `node --check`.
- Node VM smoke test with minimal DOM and canvas stubs executes the initial draw, scenario change, pericenter control, encounter zoom, and final-frame draw without an exception.
- Embedded array dimensions agree with frame counts and five STF components for each star.
- Equatorial curves have zero out-of-plane displacement for both supplied planar solutions.
- Material displacement stays within the solver's conservative surface displacement bound at every displayed frame.
- Displayed energy rounding differs from source values by at most `4.9914e-9 E_star` for the binary and `4.9962e-11 E_star` for capture. This rounding is confined to animation and curves. Summary metrics retain full stored precision.
- Center-of-mass residual for the supplied equal-mass examples is zero.
- Maximum equatorial displacement over displayed samples is `0.0429742 R_star` for the binary and `0.0764705 R_star` for capture. These are finite angular and temporal samples and are not advertised as global maxima.
- Full-data invariant summary values exactly agree with recomputation from the NPZ arrays at floating-point precision.

The report explicitly states that the capture integration lasts about 1.265 days, the approximately 484-day Kepler period is inferred from outgoing orbital elements, a return was not simulated, and permanent capture is not established in the undamped model.

## Verification limitation

Playwright is installed but its Chromium executable is absent. A real-browser screenshot run could not launch. JavaScript syntax, DOM-control execution, data mapping, and physics reconstruction were checked, but pixel-level browser rendering was not independently inspected in this audit.
