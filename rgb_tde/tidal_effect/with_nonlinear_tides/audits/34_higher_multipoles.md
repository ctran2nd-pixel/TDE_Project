# Audit 34: omitted higher multipoles

Scope: independent physics-validity review of the angular truncation, using the current `THEORY.md`, `README.md`, and finalized `results/binary.json` and `results/capture.json`. No solver changes were made.

Result: the equations consistently implement the declared quadrupolar model. The supplied close encounters do not establish quantitative convergence in angular degree. The documentation inspected already states that limitation and does not claim that numerical conservation measures the omitted physics error.

## Geometric expansion in the actual cases

Let a material point in star A have radius r about its own center, and let the companion monopole lie a distance R away in direction d. Subtracting the constant potential and the uniform acceleration from the exact Newtonian potential gives

\[
\Phi_{\rm tide}(r,\theta)=-\frac{GM_B}{R}
\sum_{\ell=2}^{\infty}\left(\frac rR\right)^\ell
P_\ell(\cos\theta),\qquad \cos\theta=\hat r\cdot d.
\]

This series converges for r < R. Its convergence is a statement about the imposed monopole potential, not about linear stellar dynamics, absence of mass transfer, or convergence of a two-star multipole truncation. At the undeformed stellar surface, define epsilon = Rstar/R. Both stars have the same epsilon in the two main examples.

| Quantity at the smallest event-located pericenter | Bound binary | Capture encounter |
|---|---:|---:|
| Rperi/Rstar | 3.5952585631 | 2.9960021739 |
| epsilon | 0.2781441119 | 0.3337781290 |
| epsilon squared | 0.0773641470 | 0.1114078394 |
| Local potential coefficient ratio, l=3 / l=2 | 0.2781441119 | 0.3337781290 |
| Near-side radial-force term ratio, l=3 / l=2 | 0.4172161678 | 0.5006671935 |

The potential coefficient ratio equals epsilon. At the near-side pole, P_l(1)=1, so this is also the exact ratio of the corresponding two potential terms. Differentiating with respect to the material point's r gives a radial-force ratio (3/2)epsilon at that pole. These ratios quantify local geometric forcing at the stellar surface. They are **not** fractional errors in the center-of-mass acceleration, integrated mode energy, capture margin, or stellar displacement. At other angles the Legendre factors matter, and a ratio to an l=2 term can be ill-defined where that term vanishes. Interior forcing has the smaller parameter r/R.

Consequently, neither encounter has an extremely small surface expansion parameter. Keeping only l=2 is a useful leading-order model but is not a demonstrated high-precision physical approximation in these examples.

## Why no numerical energy-error percentage follows

Different angular degrees have different eigenfrequencies and overlap integrals. Those quantities, and the temporal spectrum of the encounter, determine the response. The existing input and retained solver provide l=2 modes only.

As a useful reference for one unperturbed parabolic encounter, the linear first-passage expression is

\[
\Delta E_{A,\ell}=
\frac{GM_A^2}{R_A}\left(\frac{M_B}{M_A}\right)^2
\left(\frac{R_A}{r_p}\right)^{2\ell+2}T_\ell(\eta_A),
\qquad
\eta_A=\sqrt{\frac{M_A}{M_A+M_B}}
\left(\frac{r_p}{R_A}\right)^{3/2}.
\]

Hence its l=3 to l=2 energy ratio contains epsilon squared multiplied by the **unknown** T3/T2. The epsilon-squared entries above cannot be reported as 7.7% and 11.1% energy errors. They are only the geometric factors before the different response functions. The parabolic formula is also not an exact replacement for the current finite-start, self-consistent trajectory or for repeated eccentric bound passages.

Primary reference checked: Lee and Ostriker, *Cross Sections for Tidal Capture Binary Formation and Stellar Merger*, ApJ 310, 176–188 (1986), equations (2.1)–(2.7), [ADS paper PDF](https://adsabs.harvard.edu/pdf/1986ApJ...310..176L). Their calculation explicitly treats quadrupole and octupole excitation separately and supplies distinct mode spectra and response functions. No numerical polytropic correction from that paper has been transferred to the MAMS model here.

The successful f-only versus all-provided-modes comparison addresses radial-mode truncation within l=2. It cannot test omitted l=3 or higher angular degrees. Similarly, exact conservation of the truncated Hamiltonian and small solver tolerance errors do not test angular truncation.

## Equal stars and odd angular degree

Reversing the companion direction changes P_l by (-1)^l. Thus the two identical stars can carry opposite l=3 amplitudes in a common fixed coordinate basis. Their positive quadratic mode energies add. Equal masses do not remove either star's octupolar internal forcing.

An inversion-symmetric identical binary can have a vanishing total odd mass multipole about the binary center of mass. That global symmetry is distinct from vanishing odd-degree distortions about each stellar center. In a planar expansion about a spherical nonrotating star, l=3 also has allowed m=+/-1 and +/-3 forcing components. There is no general symmetry argument for dropping all octupolar modes.

## Required interpretation and next comparison

The current README and THEORY appropriately label the result as first-pass capture within a conservative l=2 model. Their statements that contact diagnostics, small mode energy, and conservation do not prove the physical accuracy of the truncation should remain. No current claim inspected required correction.

A quantitative angular-convergence check would calculate l=3 eigenfunctions and overlaps for the same stellar backgrounds, retain all seven real angular components for each l=3 radial mode, derive their forcing and orbital reaction from a common added interaction, and compare outgoing orbital energy and minimum separation with the l=2 baseline. Including l=4 would then test the next angular truncation. This review does not assume that such a calculation necessarily removes or preserves capture. It establishes that the current data cannot assign that uncertainty.

No Roche-lobe approximation has been used as a rigorous disruption, contact, or validity criterion in this review.
