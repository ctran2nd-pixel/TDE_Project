Audit 05 independently read all 25 supplied stellar models and all 794 listed GYRE modes. The resulting data pass consistency checks after handling missing metadata in the 0.4 solar mass model and retaining repeated radial coordinates at density interfaces. The audit uses direct h5py reads and the supplied data, without pygyre or astropy.

The delivered converter is `PerTDE-binary/build_stellar_models.py`. It has been run successfully and generated 25 compressed models under `PerTDE-binary/data/`. `data/manifest.json` records the unit conventions, SHA-256 hashes of source files, model inventory, overlap normalizations, binding coefficients, gamma values, static spectral sums, and metadata fallbacks. The compressed models total 12.79 MiB.

The GYRE HDF5 summaries store `l`, `n_pg`, `omega`, `freq`, and `E_norm` as datasets. Stellar mass and radius are repeated over mode rows in 24 summaries. The `freq_units` root attribute equals `CYC_PER_DAY` in every summary. Complex-valued arrays and scalar attributes use compound fields `re` and `im`. Reading these through `np.asarray(value)` followed by `value['re'] + 1j*value['im']` correctly handles both arrays and scalars. The details store `l`, `n_pg`, and `omega` as root attributes. Structure and eigenfunction profiles are datasets. All supplied frequency and displacement imaginary parts are exactly zero.

The stored dimensionless GYRE angular frequency obeys

\[
\omega_{\rm physical}
=\omega_{\rm GYRE}\sqrt{GM_\star/R_\star^3},
\qquad
\mathrm{freq}_{\rm CYC\_PER\_DAY}
=\frac{86400}{2\pi}\omega_{\rm physical}.
\]

Inverting this identity from the data yields \(G=6.67430\times10^{-8}\) in CGS for every model to floating-point precision. Therefore the converted frequency in global units \(G=M_\odot=R_\odot=1\) is `omega_GYRE*sqrt(mass_msun/radius_rsun**3)`. No additional factor of \(2\pi\) is applied to `omega`.

The overlaps are computed with each original radial grid \(x=r/R_\star\), including its repeated coordinates,

\[
N_n=\frac{R_\star^3}{M_\star}
\int_0^1\rho x^2(\xi_{r,n}^2+6\xi_{h,n}^2)\,dx,
\qquad
D_n=\frac{R_\star^3}{M_\star}
\int_0^1\rho x^3(\xi_{r,n}+3\xi_{h,n})\,dx.
\]

All 794 modes satisfy \(N_n=1/(4\pi)\) to approximately \(4\times10^{-15}\) relative precision. Their numerical range is `0.07957747154594734` to `0.07957747154594796`. Keeping explicit \(N_n\) in the solver preserves freedom to rescale eigenfunctions. The signs of \(D_n\) should also be retained when reconstructing displacement. The f-mode overlap is positive for the 0.15 solar mass model and negative for the one solar mass model. Its sign reflects eigenfunction phase and does not affect \(D_n^2/N_n\).

With \(\lambda=(16\pi/15)M_\star R_\star^2\sum_n D_n^2/(N_n\omega_{n,\rm physical}^2)\) and the convention \(\lambda=2k_2R_\star^5/(3G)\), the finite-mode static sum is

\[
k_2^{\rm sum}=\frac{8\pi}{5}
\sum_{n\ \mathrm{supplied}}
\frac{D_n^2}{N_n\omega_{n,\rm GYRE}^2}.
\]

This quantity is the response of the retained supplied modes. It does not prove completeness of the stellar spectrum.

| Quantity | MAMS0p15Msun | MAMS1Msun |
|---|---:|---:|
| Mass in g | 2.9826148060470755e32 | 1.9884098706980504e33 |
| Radius in cm | 1.2879231619658928e10 | 7.205979709586208e10 |
| Radius in solar radii | 0.18512622710448365 | 1.0357883728023871 |
| Number of radial samples | 383 | 1133 |
| Number of modes | 11 | 33 |
| f-mode GYRE angular frequency | 1.4477662970484946 | 3.7308927060138912 |
| f-mode global angular frequency | 7.039505725613217 | 3.539209021662047 |
| f-mode angular frequency in rad/s | 0.004419416964833397 | 0.002221923101150989 |
| f-mode period in s | 1421.722674546607 | 2827.8140246729527 |
| f-mode N | 0.07957747154594766 | 0.07957747154594773 |
| f-mode D | 0.06956951620721644 | -0.017094254187980357 |
| All-mode k2 sum | 0.14627523725951727 | 0.013087052991313543 |
| f-mode k2 contribution | 0.14585481178195606 | 0.001326033558601237 |
| g-mode k2 contribution | 0 | 0.010219399039729134 |
| p-mode k2 contribution | 0.00042042547756120807 | 0.0015416203929831728 |
| Positive binding coefficient U | 0.8529797154262052 | 1.7158557346310985 |
| Original gamma interpolation | 0.34952658027001804 | 0.8611576446738216 |

For the 0.15 solar mass model, the f mode provides 99.71% of the retained static response. For the one solar mass model, it provides 10.13%. Thus a solar-mass f-mode-only demonstration would have a substantially different static deformability from the supplied full model. The converter preserves every supplied mode.

The input exceptions and the implemented handling are as follows.

- `MAMS0p4Msun/summary.h5` omits `M_star` and `R_star`. The MESA format-101 header supplies exactly \(M=7.9536394827922018\times10^{32}\,\mathrm{g}\) and \(R=2.7437065782190845\times10^{10}\,\mathrm{cm}\). The converter verifies the same header agrees with GYRE metadata for all other stars.
- The 0.4 solar mass detail files also omit `M_r`. The converter uses \(M_r=M_\star x^3/c_1\). This identity is checked against `M_r` in every other stellar model.
- The 1.4, 1.6, 1.8, 2, and 7.5 solar mass models have duplicate radial positions with different density values. There are 1, 4, 10, 1, and 1 such intervals respectively. Every grid is nondecreasing. These paired values are retained to integrate correctly on either side of the interface. A strict `diff(x)>0` check or global interpolation would reject or alter valid source data.
- Modes are read in the order listed by `summary['n_pg']`. The 0.5, 0.7, and 0.85 solar mass summaries omit orders 10 and 11. Models from 5 to 8 solar masses omit orders 12 and 13. The 0.15 solar mass model lists orders 0 through 10 and has no supplied g modes. No missing orders are synthesized.
- The original gamma lookup divides the CGS mass by `1.9884e33`. The converter retains that exact lookup, while its global mass unit uses the requested `1.988409870698051e33` g. The resulting small offset is recorded explicitly in the manifest.

For every listed mode, its detail frequency exactly equals the corresponding summary frequency. Its radial grid and density exactly equal those of the f-mode reference for the same star. All eigenfunctions are finite. The trapezoidal density integrals recover the supplied masses with relative errors between approximately \(-1.18\times10^{-4}\) and \(3.0\times10^{-5}\). The original grids are preserved.

The converted arrays use `r=x`, `rho` in solar masses per solar radius cubed, and eigenfunction arrays of shape `(n_modes,n_radial)`. Recomputing \(N\) and \(D\) from the saved arrays of the 0.15, 0.4, and one solar mass models reproduces the CGS conversion results with absolute differences no larger than \(4.2\times10^{-17}\).

The independent raw audit script and values are saved as `05_scan_data.py` and `05_data_values.json`. That script initially labels repeated radial coordinates as nonmonotone, while its output and subsequent inspection establish that all such intervals are exact duplicates. The production converter implements the correct nondecreasing-grid check.
