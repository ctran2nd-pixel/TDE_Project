# Agent 45: outgoing capture label and free-mode phase bound

**Result: PASS for the stated first-passage label.** The outgoing binding energy exceeds a phase-independent interaction-energy bound by a factor of **4,229.7**. Changing the free-mode phases at the same outgoing radius and free-oscillator energy cannot reverse the label. This is an endpoint statement and does not establish permanent capture.

Scope: independently read `binary_tides.py`, `run_examples.py`, and the final `results/capture.npz` and `.json`. No solver edits were made. Reproduce the calculation with `python audits/45_capture_phase_margin.py` from the project parent directory, or run the script using its absolute path. The calculation and assertions are in `45_capture_phase_margin.py`, with results in `45_capture_phase_margin.json`.

## Derivation

The canonical STF coordinates in the code obey

\[
E_{\rm modes}=\frac12\sum_{A,n,a}\left[p_{Ana}^2+\omega_{An}^2u_{Ana}^2\right],
\qquad
E_{\rm int}=\frac12\sum_{A,n,a}c_{An}u_{Ana}\mathcal E_{Aa}.
\]

Here the five STF basis tensors are orthonormal and the companion monopole gives

\[
\|\mathcal E_A\|^2=6G^2M_B^2/R^6,
\qquad
\lambda_A=\frac12\sum_n c_{An}^2/\omega_{An}^2.
\]

Apply Cauchy–Schwarz to `omega*u` and `c*E/(2*omega)`, and use \(\sum\omega^2u^2\leq2E_{\rm modes}\). The result is

\[
|E_{\rm int}|\leq B(R)
=\left[E_{\rm modes}\sum_A\lambda_A\|\mathcal E_A\|^2\right]^{1/2}
=\frac{G}{R^3}\left[6E_{\rm modes}\sum_A\lambda_AM_B^2\right]^{1/2}.
\]

This bound allows redistribution of oscillator energy between stars, modes, and STF components. It is therefore more conservative than changing the phases while holding each oscillator's energy fixed. Holding each star's energy fixed gives

\[
B_{\rm star}=\sum_A\|\mathcal E_A\|\sqrt{\lambda_AE_A},
\]

and holding each radial mode's energy fixed gives

\[
B_{\rm mode}=\sum_{A,n}\frac{|c_{An}|}{\omega_{An}}\|\mathcal E_A\|\sqrt{E_{An}/2}.
\]

For each STF oscillator held at its measured energy, the analogous bound is

\[
B_{\rm component}=\sum_{A,n,a}\frac{|c_{An}\mathcal E_{Aa}|}{\omega_{An}}\sqrt{E_{Ana}/2}.
\]

These envelopes relax any additional constraint on mode angular momentum. That relaxation can only enlarge the allowed interaction, so it is safe for excluding a sign reversal.

## Numerical endpoint check

All energies below use the solver unit \(GM_\odot^2/R_\odot\). The output is on the outgoing branch at \(R=60R_\star\).

| Quantity | Value |
|---|---:|
| Orbital energy | \(-6.476418381787252\times10^{-5}\) |
| Free-mode energy, both stars | \(7.690897615155620\times10^{-5}\) |
| Actual interaction energy | \(+9.077137783306172\times10^{-9}\) |
| Total-energy-only phase bound \(B\) | \(1.531166599049898\times10^{-8}\) |
| Per-star bound | \(1.531166599049898\times10^{-8}\) |
| Per-radial-mode bound | \(1.529038443681375\times10^{-8}\) |
| Per-STF-component bound | \(1.147999501319866\times10^{-8}\) |
| \(10\max|H(t)-H(0)|\) | \(3.136732410272125\times10^{-15}\) |
| \(|E_{\rm orb}|/B\) | 4,229.728 |

The direct canonical reconstruction of the actual interaction agrees with the stored diagnostic to \(1.65\times10^{-24}\). The STF-field-norm calculation and the analytic \(6G^2M_B^2/R^6\) formula agree to the printed precision. The script also checks the hierarchy of all four bounds.

At fixed total energy \(H\) and fixed free-mode energy, a phase change changes the orbital energy according to

\[
E'_{\rm orb}=E_{\rm orb}+E_{\rm int}-E'_{\rm int}.
\]

Consequently, allowing every endpoint phase and adding the numerical buffer gives

\[
E'_{\rm orb}\leq E_{\rm orb}+E_{\rm int}+B+10\delta H
=-6.473979501096199\times10^{-5}<0.
\]

The captured label is robust even under this conservative envelope. This statement concerns phases of the already excited outgoing modes. Changing the incoming phases before the encounter could change the energy transfer and is a different experiment.

## Finite-radius and long-term limitations

The current classifier requires outgoing termination and negative orbital energy beyond the actual interaction-energy and numerical-error margin. It passes comfortably. Replacing the actual interaction by a phase bound would not materially change the default result, but the actual interaction alone is not a phase-independent bound for marginal captures. A useful optional metadata field is `outgoing_interaction_phase_bound`. A second field can report `E_orb + E_interaction + phase_bound + numerical_buffer`, explicitly named as a fixed-endpoint-phase upper bound.

The bound scales as \(R^{-3}\) at fixed free-mode energy, but that energy is not exactly constant during the outbound tail. The evolution obeys \(\dot E_{\rm modes}=-\tfrac12\sum_A\dot Q_A:\mathcal E_A\). A single endpoint inequality therefore does not bound all future energy exchange. Extending the outbound integration or varying the measurement radius tests that remaining finite-radius dependence. A formal infinite-radius escape criterion cannot simply be assigned to this already bound outgoing trajectory, which turns around at finite radius.

The conservative model has no damping. A later close passage can return mode energy to the orbit, and mode phases then matter dynamically. A negative orbital energy after the first passage demonstrates first-passage tidal capture within the specified model. It does not demonstrate permanent capture, circularization, or a simulated return. The code correctly sets `permanent_capture_established` to false and labels the inferred return period as an inference.
