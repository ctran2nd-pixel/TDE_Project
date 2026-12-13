# Audit 50: focused input boundaries and event failures

The supplied stellar models and ordinary orbital inputs pass this focused review. Constructor validation nevertheless misses array shapes for manually constructed or modified `Star` objects. NumPy broadcasting can silently alter the physical model. This should be corrected before distributing the public solver API.

## Reproducible checks

Run `python audits/50_input_boundaries.py` from a layout where `audits` and `PerTDE-binary` are sibling directories. The script writes `50_input_boundaries.json` beside itself. It changes no solver code and performs only a short point-mass integration and a radial contact integration.

The probes confirm that the calculator rejects zero, negative, NaN, or infinite stellar mass, radius, mode frequency, and norm. It rejects nonfinite mode overlap. Invalid run duration, sample count, tolerance, maximum step, and outbound radius also produce clear `ValueError` exceptions. An initially touching configuration and a nonfinite velocity are rejected. Invalid encounter geometry and negative speed at infinity are rejected.

Zero selected modes work with zero and adiabatic initial data, the circular initializer, integration, and surface diagnostics. A radial point-mass collision terminates at exactly `R/(R1+R2)=1` at the reported precision. Elliptic initial data whose osculating pericenter lies within contact are allowed when the starting apocenter is outside contact. This is consistent with terminating their evolution at the contact event.

## Findings

1. **Mode-array shape mismatch silently modifies dynamics.** With `s = Star.load()`, `replace(s, D=s.D[:1])` is accepted. The single overlap is broadcast to all 11 modes, changing the coupling vector by `||c_modified-c_original||/||c_original|| = 3.095478157959056`. The resulting derivative and diagnostics remain finite, so conservation alone would not catch the wrong model. A singleton `N` also broadcasts, although the supplied eigenfunction normalization makes its numerical effect negligible in this particular model. A singleton `n_pg` produces incorrect metadata without changing dynamics.

2. **Surface-eigenfunction shape mismatch silently alters diagnostics.** `replace(s, xi_r=s.xi_r[:1])` is accepted and broadcasts one radial eigenfunction across all modes in the surface reconstruction. An empty radial axis produces a late `IndexError`. Nonfinite or wrongly shaped surface data should be rejected before integration.

3. **The binding-energy normalizer is unguarded.** `replace(s, U=0)` produces nonfinite `mode_binding_fraction`, including `0/0` for a zero-amplitude initial state. The dynamics remain well defined, but metadata become unsavable under strict JSON serialization. A finite positive `U` guard fixes this genuine failure mode.

4. **Position and velocity scalar broadcasting silently changes initial data.** `initial_state(5*s.radius, [0,.1,0])` sets all three position components to the supplied scalar. `initial_state([5*s.radius,0,0], [.1])` sets all three velocity components to `.1`. Require explicit three-component vectors to prevent unintended orbits.

## Minimal recommended correction

At calculator construction, require one-dimensional `omega`, `N`, `D`, and `n_pg` arrays of equal length. Require finite `xi_r` and `xi_h` arrays of shape `(n_modes, len(r))`, and matching finite nonempty one-dimensional `r` and `rho` arrays. Preserve `(0, nr)` eigenfunction arrays for the legitimate empty-mode case. Require `U` to be finite and positive. At `initial_state`, require position and velocity shape `(3,)` before assigning their contents.

The review did not change core code. These guards leave every valid supplied stellar model and established simulation unchanged. The JSON records the original failing behavior and should be retained with a note or post-fix rerun when the guard is added.
