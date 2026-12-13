# Audit 46: tidal-field derivative and adiabatic initial momentum

Status: PASS. No solver change is required.

Scope: independent derivation of the external monopolar tidal tensor and its fixed-Cartesian time derivative, followed by numerical checks of `initial_state(..., "adiabatic")`, `tidal_components`, and the instantaneous orbital and mode energy-exchange laws. These checks do not call the solver diagnostics.

## Derivation

For a star whose companion has mass \(M_B\), use the relative separation \(\boldsymbol R\), its velocity \(\boldsymbol V\), and \(r=|\boldsymbol R|\). In the code units \(G=1\), the quadrupolar field is

\[
E_{ij}=M_B\left(\frac{\delta_{ij}}{r^3}-\frac{3R_iR_j}{r^5}\right).
\]

Direct Cartesian differentiation gives

\[
\dot E_{ij}=M_B\left[-\frac{3(\boldsymbol R\cdot\boldsymbol V)\delta_{ij}}{r^5}
-\frac{3(V_iR_j+R_iV_j)}{r^5}
+\frac{15(\boldsymbol R\cdot\boldsymbol V)R_iR_j}{r^7}\right].
\]

Both tensors are symmetric and trace-free. Defining \(\boldsymbol n=\boldsymbol R/r\), \(\dot r=\boldsymbol n\cdot\boldsymbol V\), and \(\dot{\boldsymbol n}=(\boldsymbol V-\dot r\boldsymbol n)/r\), contraction with a constant STF basis tensor \(T^a\) yields

\[
\dot E_a=M_B\left[\frac{9\dot r}{r^4}n_iT^a_{ij}n_j
-\frac{6}{r^3}\dot n_iT^a_{ij}n_j\right].
\]

This is exactly the expression used for `fdot`, with the companion mass applied when forming the initial momentum. There is no missing radial term, angular term, factor of two, or sign.

For the canonical mode coordinates, the adiabatic initial conditions are

\[
u_{na}=-\frac{c_n E_{A(n),a}}{2\omega_n^2},\qquad
p_{na}=\dot u_{na}=-\frac{c_n\dot E_{A(n),a}}{2\omega_n^2}.
\]

The implementation's local variable `pdot` contains this initial momentum, not its derivative. The name is potentially confusing, but the stored state is correct. This initializer prescribes the instantaneous static response and its derivative. It does not claim to be an exact dynamically forced solution for a changing orbit.

For purely radial motion, \(\dot E=-3\dot r E/r\). For purely tangential motion, \(r\) is instantaneously constant, but \(\dot E\) is generally nonzero in the fixed Cartesian frame. With \(\boldsymbol\Omega=\boldsymbol R\times\boldsymbol V/r^2\) and \(W\boldsymbol x=\boldsymbol\Omega\times\boldsymbol x\), the derivative is \(\dot E=WE-EW\). The code uses this fixed-frame derivative. A derivative taken only of rotating-frame components would incorrectly discard the angular contribution.

## Independent numerical checks

The reproducible script `46_tidal_field_derivative.py` uses explicit Cartesian matrices and explicit five-component projections. It does not import the solver's STF basis or reuse `tidal_components` to construct expected values. It tests 240 states, comprising 80 general, 80 radial, and 80 tangential velocities. Orientations are three-dimensional. Companion-to-primary mass ratios span 0.00517 to 183.69. The loaded model retains all 11 modes per star. The masses are varied synthetically for algebraic verification, without treating the modified model as a physical stellar sequence.

| Check | Maximum relative discrepancy |
|---|---:|
| Initial adiabatic displacement against Cartesian tensor | \(5.68\times10^{-16}\) |
| Initial adiabatic momentum against Cartesian derivative | \(7.91\times10^{-16}\) |
| Five-point finite difference of the field against its derivative | \(1.47\times10^{-12}\) |
| Pure-radial derivative identity | \(9.06\times10^{-16}\) |
| Pure-tangential fixed-frame commutator identity | \(8.96\times10^{-16}\) |

An additional explicitly nonplanar position and velocity produce nonzero derivatives in all five STF components. Thus the checks cover the two components that vanish in an orbital-plane-only setup.

The expected derivatives in the energy test follow directly from the separately differentiated tensor:

\[
\dot E_{\rm orb}=-\frac12\sum_A Q_A:\dot E_A,\qquad
\dot E_{\rm modes}=-\frac12\sum_A\dot Q_A:E_A,
\]

\[
\dot E_{\rm int}=\frac12\sum_A(\dot Q_A:E_A+Q_A:\dot E_A).
\]

Arbitrary canonical mode coordinates and momenta were inserted into each state. The actual orbital derivative was computed from the returned acceleration and the derivative of \(-M_1M_2/r\). The actual mode derivative was computed from the returned canonical derivatives. The maximum discrepancies, normalized to the larger instantaneous exchange term, were \(5.52\times10^{-9}\) for orbital work, \(1.16\times10^{-10}\) for mode work, and \(5.52\times10^{-9}\) for their total including interaction energy.

These latter errors reflect floating-point cancellation in the subtraction of point-mass kinetic and potential powers. The worst subtraction condition number is \(8.50\times10^7\). They are not integration errors or evidence of nonconservation. The direct field-derivative and initial-momentum checks agree at the precision shown above.

Run from the audit directory with `python 46_tidal_field_derivative.py`. Detailed per-state results and assertions are in `46_tidal_field_derivative.json`. All assertions pass.
