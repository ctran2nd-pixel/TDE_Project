# Figures

Every finished figure in the project lives here, as PNG (300 dpi) and PDF.
The plotting scripts write here directly; the numbers behind each figure
(plotted rows, caption, provenance) stay in `results/`.

| Figure | What it shows | Data | Made by |
|---|---|---|---|
| `giant_models/hr_diagram_giants` | HR diagram. Gray: density of 46,030 randomly sampled Gaia DR3 stars (parallax/error > 10; Teff from GSP-Phot, L from FLAME, both model-based Gaia estimates; the vertical streak near log Teff = 4.18 is a known GSP-Phot temperature pile-up, not real stars). Colored: MESA tracks of the 1, 3, 5, 8 Msun giant runs from the zero-age main sequence (first step with nuclear luminosity > 99% of L), dots where each run stopped, dashed lines of constant radius 10 and 40 Rsun; the 10^1.6 Rsun stops coincide with the 40 Rsun ones. White diamonds: the 28 MAMS models (0.15–8 Msun, X_c(H) = 0.35), joined in order of mass; those runs saved only first and last steps, so their main-sequence tracks are not drawn. The 0.15–0.7 Msun MAMS models are 16–990 Gyr old, older than the Universe, hence hotter than the Gaia M dwarfs | `results/hr_background/`, `results/redgiant_runs/20261116T090931Z/runs/cases/*/LOGS/history.data`, `results/mams_profiles/*/LOGS/history.data` | `scripts/redgiant_runs/pipeline/plot_hr.py fetch` (once), then `plot` |
| `giant_l2_spectra/l2_spectra_1M10R_8M40R` | l=2 tidal-overlap strength of every mode found for the 1 Msun, 10 Rsun giant (99 modes, 1.835 ≤ ω ≤ 1.872) and the 8 Msun, 40 Rsun giant (4,939 modes, 1 ≤ ω ≤ 80) | `results/gyre_results/red_giant/raw/spectra_1M10R_8M40R/` | `plot_l2_spectra.py --campaign` |
| `giant_l2_spectra/l2_spectra_5M40R` | the same for the 5 Msun, 40 Rsun giant: 9,831 modes, full band 1 ≤ ω ≤ 80 (all 13 windows) | `results/gyre_results/red_giant/raw/spectra_5M40R/` | `plot_l2_spectra.py --batch --cases 5M_40R` |
| `giant_tde/critical_pericentre_1M10R_8M40R` | peak tidal energy over γ·(binding energy) versus pericentre, Newtonian and Schwarzschild, 10^6 Msun black hole; where it crosses 1 is the critical pericentre | `results/giant_pertde/critical_radius_1M10R_8M40R/` | `giant_pertde.py plot` |

Frequency is ω = σ / sqrt(G M / R³). The spectrum ordinate s = |Q|²/C₂ is the
overlap strength of each mode, not the energy deposited on an orbit.

## Caveats

- The spectra cover a finite frequency band; modes outside it are missing.
- The γ threshold in the critical-pericentre figure was calibrated on
  main-sequence stars, not giants.
- GYRE ran with its default `dx_min`. The saved 1M_10R and 8M_40R grids stay
  above that floor; the 5M_40R run saved no grids to check.

## Regenerate

From the repository root:

```bash
python scripts/run_gyre/pipeline/plot_l2_spectra.py \
  --campaign results/gyre_results/red_giant/raw/campaign_1M10R_8M40R \
  --output results/gyre_results/red_giant/raw/spectra_1M10R_8M40R_NEW
python scripts/run_gyre/pipeline/plot_l2_spectra.py \
  --batch results/gyre_results/red_giant/raw/batch_5M40R --cases 5M_40R \
  --output results/gyre_results/red_giant/raw/spectra_5M40R_NEW
python scripts/giant_pertde/pipeline/giant_pertde.py plot \
  --input results/giant_pertde/critical_radius_1M10R_8M40R \
  --output results/giant_pertde/critical_radius_1M10R_8M40R_NEW_metadata
```

Each `--output` must be a new directory. The PNG/PDF overwrite the file of
the same name here; pass `--figure-dir` to write them elsewhere.
