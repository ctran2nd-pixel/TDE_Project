# Review 35 — Contact geometry and linear validity

Both final demonstration trajectories have a substantial positive conservative surface-enclosure gap at every saved output time. A local refinement around each smallest saved gap remains positive. This supports the stated absence of contact within the represented linear surface map. It does not establish nonlinear hydrodynamic accuracy or a mathematical bound over all continuous times.

This independent review read `binary_tides.py`, the final `results/binary.npz` and `results/capture.npz`, their metadata, and `data/MAMS0p15Msun.npz`. It reconstructed diagnostics directly, including the radial integral of the physical displacement. It made no solver edits. `35_contact_check.py` reproduces the calculations and writes `35_contact_check.json`.

## Results

The two equal stars have mass `0.15 Msun` and radius `0.1851262271 Rsun`. Quantities specified per star are equal for both components.

| Diagnostic | Bound binary | Capture encounter |
|---|---:|---:|
| Event-located minimum center separation / stellar radius | 3.595258563 | 2.996002174 |
| Minimum saved undeformed-sphere gap, Rsun | 0.295325871 | 0.184386725 |
| Minimum saved deformed-surface enclosure gap, Rsun | 0.276839677 | 0.155243834 |
| Locally refined enclosure gap, Rsun | 0.276839236 | 0.155220700 |
| Largest angular displacement bound per star / radius, saved times | 0.0513683645 | 0.0914835216 |
| Peak mode energy / gravitational binding energy, per star | 0.0002359056 | 0.0008267608 |
| Peak canonical modal RMS displacement / radius | 0.0123077536 | 0.0217585808 |
| Peak directly integrated RMS displacement / radius | 0.0123086191 | 0.0217598230 |

The gravitational binding denominator is the positive `U * G M^2/R` inherited from the stellar model. It is not the net stellar energy after adding internal thermal energy. Small values of the listed energy ratio alone therefore cannot certify resistance to mass loss or disruption.

## Angularly rigorous enclosure

At a fixed evaluated time, let

\[
A_{ij}=\sum_n q_{n,ij}\xi_{r,n}(x_s),\qquad
B_{ij}=\sum_n q_{n,ij}\xi_{h,n}(x_s).
\]

The linear Lagrangian displacement of a surface element is

\[
\frac{\boldsymbol\xi}{R_\star}
=(\boldsymbol n^TA\boldsymbol n)\boldsymbol n
+2\left[B\boldsymbol n-(\boldsymbol n^TB\boldsymbol n)\boldsymbol n\right].
\]

The radial and tangential pieces are orthogonal. The tangential squared norm is four times the variance of the eigenvalues of `B` with weights `n_i^2`. A variance whose values lie between the minimum and maximum eigenvalue is bounded by one quarter of the squared eigenvalue range. Consequently

\[
\frac{|\boldsymbol\xi|}{R_\star}\le b
=\sqrt{\|A\|_{\mathrm{op}}^2+
[\lambda_{\max}(B)-\lambda_{\min}(B)]^2}.
\]

This proves the angular bound used by the code. The recomputed values agree with the saved arrays to floating-point precision. The original 14-direction maximum is a lower estimate of the angular maximum and is not what establishes the enclosure.

Each modeled stellar surface lies inside a sphere of radius `Rstar * (x_s + b)`. The outer model grid has `x_s = 0.9999980020`. Replacing `x_s` by one, as the code does, is slightly more conservative. Positive

\[
g(t)=R(t)-\sum_A R_A[1+b_A(t)]
\]

therefore guarantees separation of the represented displaced surfaces at that evaluated time. A negative value would only mean that this sufficient enclosure test fails. It would not prove actual contact.

## Time resolution and event limitation

The final bound and capture files contain 4801 and 3601 uniformly sampled times, with spacings `35.6512 s` and `30.3601 s`. The bound is rigorous over angle at each of those times. Taking its minimum or maximum over the saved arrays is still a time-sampled operation.

For each case I restarted the same ODE from the saved state four samples before the smallest saved gap and integrated through four samples after it. I used `rtol = 1e-12`, `atol = 2e-15`, a maximum step of `0.002` code time units, and 2001 output times. The resulting output spacings were `0.1426 s` and `0.1214 s`. Both refined minima lie inside the refinement window. The enclosure gap changes by `4.41e-7 Rsun` for the bound case and `2.31e-5 Rsun` for the capture case. These changes are negligible relative to the positive gaps, but the refinement remains a numerical local check rather than a continuous-time theorem.

The integration's terminal event is `R - R1 - R2 = 0`. It detects contact of the undeformed reference spheres. It cannot by itself prevent the integration from crossing contact of an elongated tidal surface. The large positive enclosure gaps make this limitation immaterial for the displayed examples at the checked times. More aggressive encounters require an additional shape-aware event or suitably conservative monitored enclosure condition.

## RMS displacement and the finite stellar grid

The canonical diagnostic assumes exact orthogonality of the radial eigenfunctions. A direct reconstruction instead gives

\[
\frac{1}{M R_\star^2}\int\rho |\boldsymbol\xi|^2\,d^3x
=\frac{8\pi}{15}\sum_{n,m}I_{nm}\,q_n:q_m,
\]

\[
I_{nm}=\frac{R_\star^3}{M}\int\rho x^2
[\xi_{r,n}\xi_{r,m}+6\xi_{h,n}\xi_{h,m}]\,dx.
\]

For exact modes `I_nm = N_n delta_nm`, which reduces to the code's `sum_n u_n:u_n / (M Rstar^2)`. The stored, finite-resolution eigenfunctions have a maximum normalized off-diagonal overlap of `0.00513404`. Their diagonal norms match the stored norms to machine precision. This is a small finite-grid eigenfunction orthogonality error, not a sign or canonical-normalization error.

Using the full measured overlap matrix changes the peak RMS by only `7.03e-5` relative for the bound example and `5.71e-5` for capture. The qualitative deformation claims are unchanged. When precision matters, call the reported code quantity the canonical modal RMS, or use the full grid-integrated diagnostic. Do not imply that the diagonal formula exactly equals the finite-grid reconstruction.

## Interpretation

These checks establish modest deformation and separated modeled surfaces for the supplied examples. Linear fluid theory additionally requires small displacement gradients and an adequate background equilibrium. A small mass-weighted RMS can hide large motions in low-density layers. A modest surface displacement does not bound radial gradients, nonlinear mode coupling, shocks, mass transfer, or changes in stellar structure. The leading quadrupole approximation is a separate spatial truncation, with `Rstar/Rmin` approximately `0.278` and `0.334` in the two cases.

No equilibrium Roche-lobe criterion was used. For this nonrotating, eccentric, dynamically forced encounter, applying a circular synchronous Roche-lobe formula as a definitive disruption or contact boundary would introduce assumptions that the simulation does not satisfy. The results should be described as demonstrations of the stated conservative linear quadrupole model rather than hydrodynamic predictions of survivability.
