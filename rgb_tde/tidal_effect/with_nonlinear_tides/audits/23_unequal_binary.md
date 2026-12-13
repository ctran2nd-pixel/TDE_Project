# Audit 23: unequal-mass binary

PASS. Evolved all modes of `MAMS0p15Msun` (11 modes) and `MAMS0p3Msun` (31 modes) for one initial Keplerian period with adiabatic initial conditions, a=2.02016537523 R_sun, e=0.2, P=26.893913041 code units. Repeat after exchanging the stellar labels and reversing the relative position and velocity. Mode blocks were reordered when comparing.

- All state components finite: True.
- Energy drift relative to exchange scale: 4.828e-15.
- Relative total angular-momentum drift: 1.931e-15.
- Minimum sampled separation: 1.61596482615 R_sun, contact separation 0.505041343808 R_sun.
- COM reconstruction max |m1*z1+m2*z2|: 0.000e+00.
- Total linear momentum max: 0.000e+00.
- Exchange symmetry: max position residual 0.000e+00, velocity residual 0.000e+00, reordered mode coordinate residual 0.000e+00, mode momentum residual 0.000e+00.
- Exchange energy residual 0.000e+00; angular-momentum residual 0.000e+00.

COM and total momentum cancellations follow algebraically from the correct mass weights z1=M2 R/(M1+M2), z2=-M1 R/(M1+M2); they verify reconstruction rather than an independently integrated COM degree of freedom.

Source SHA256: `f41882495726d3c4bcd1d200f0600723e16a7529c4f1ab72c2bd2eec0a8da9ff`. No solver changes made. Full data in `23_unequal_binary.json`; reproducible script `23_unequal_binary.py`.
