# Audit 33: omitted quadrupole–quadrupole interaction

**Result:** the omitted quadrupole–quadrupole (QQ) term is small compared with the retained monopole–quadrupole (MQ) interaction on both saved trajectories. This is a truncation-size estimate on the leading-order solution. It is not an error bound on an orbit evolved with the QQ interaction.

Inputs were the finalized `results/binary.npz` and `results/capture.npz`, with 4801 and 3601 saved samples. The independently post-processed quantity was

\[
U_{QQ}=-\frac{G}{4R^5}\left[105Q_{1,nn}Q_{2,nn}-60(Q_1n)\mathbin{\cdot}(Q_2n)+6Q_1\mathbin{:}Q_2\right].
\]

The tensors come from the saved diagnostic arrays. No solver code was changed, no QQ evolution was integrated, and no assumption of alignment was used. All tabulated energies and forces are in the solver units, \(G=M_\odot=R_\odot=1\).

| Quantity | Bound binary | Capture encounter |
|---|---:|---:|
| Maximum \(\lvert U_{QQ}\rvert\) | \(1.08732\times10^{-7}\) | \(6.43379\times10^{-7}\) |
| Maximum \(\lvert U_{MQ}\rvert\) | \(4.93314\times10^{-5}\) | \(1.34427\times10^{-4}\) |
| Ratio of those maxima | 0.2204% | 0.4786% |
| Maximum \(\lvert F_{QQ}\rvert\) | \(8.15578\times10^{-7}\) | \(6.07403\times10^{-6}\) |
| Maximum \(\lvert F_{MQ}\rvert\) | \(2.22083\times10^{-4}\) | \(7.29653\times10^{-4}\) |
| Ratio of force maxima | 0.3672% | 0.8325% |
| Final \(E_{\rm orb}\) | \(-1.01342\times10^{-2}\) | \(-6.47642\times10^{-5}\) |
| Maximum \(\lvert U_{QQ}\rvert/\lvert E_{\rm orb,final}\rvert\) | 0.001073% | 0.9934% |
| Final \(U_{QQ}\) | \(-6.41227\times10^{-12}\) | \(-5.46494\times10^{-14}\) |

These comparisons use absolute maxima over each whole saved trajectory. They do not divide by an instantaneous MQ term as it passes through zero.

At the saved sample closest to the deepest pericenter, the quantities are:

| Quantity | Bound binary | Capture encounter |
|---|---:|---:|
| Saved separation, \(R_\odot\) | 0.665578325 | 0.554639180 |
| Event-measured minimum separation, \(R_\odot\) | 0.665576653 | 0.554638579 |
| \(U_{QQ}\) | \(-6.48826\times10^{-8}\) | \(-5.30811\times10^{-7}\) |
| \(U_{MQ}\) | \(-3.82368\times10^{-5}\) | \(-1.24906\times10^{-4}\) |
| \(\lvert F_{QQ}\rvert\) | \(4.87709\times10^{-7}\) | \(5.23572\times10^{-6}\) |
| \(\lvert F_{MQ}\rvert\) | \(1.72372\times10^{-4}\) | \(6.89072\times10^{-4}\) |
| \(\lvert F_{QQ}\rvert/\lvert F_{MQ}\rvert\) | 0.2829% | 0.7598% |
| Newtonian monopole force | 0.0507907 | 0.0731411 |

The QQ force was evaluated as \(-\nabla_R U_{QQ}\) at fixed quadrupoles, using central differences in Cartesian coordinates. Changing the step from \(10^{-5}R\) to \(10^{-6}R\) changed the maximum vector difference by less than \(8.7\times10^{-10}\) of the peak QQ force. The retained force used for comparison was independently reconstructed as

\[
F_{MQ}=\frac{3G}{R^4}\left[\left(M_2Q_1+M_1Q_2\right)n-\frac52n\,n\mathbin{\cdot}\left(M_2Q_1+M_1Q_2\right)n\right].
\]

The QQ term is quadratic in the induced quadrupoles and lies beyond the retained monopole–quadrupole approximation. Its peak size is about 1% of the capture orbit's final binding energy, while its outgoing instantaneous value is negligible. This supports treating it as a higher-order correction in these examples, but the comparison cannot guarantee a 1% bound on the capture energy. Adding it also changes mode forcing, subsequent mode phases, and the work done on the orbit. Higher stellar multipoles and nonlinear fluid responses are separate omissions and are not estimated here.

If QQ coupling is implemented later, the same single \(U_{QQ}\) must be added to the common Hamiltonian. Both the orbital force and both stars' mode forces must be obtained by differentiation of that Hamiltonian. Replacing the monopole tidal field by the full companion field inside each of the two existing half-couplings, without checking the cross-term multiplicity, risks counting QQ twice.

Reproduction: run `python binary_tides_work/audits/33_quadrupole_quadrupole.py` from the workspace. The script writes `33_quadrupole_quadrupole.json` next to itself. All calculations are post-processing of the actual saved runs.
