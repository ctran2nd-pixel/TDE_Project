# Results

Generated output. Git ignores it except `gyre_results/`. Each folder
matches a workflow in `scripts/`. Figures are in `figures/`.

| Folder | Contents | Produced by |
|---|---|---|
| `gyre_results/` | every GYRE calculation of the project: `mams/` (28 main-sequence models, l = 0, 2, 4) and `red_giant/` (one `modes.csv` per star for 1M_10R, 8M_40R, 5M_40R, and the raw GYRE runs in `red_giant/raw/`); see its README | `scripts/run_gyre`, `tidal_effect/with_nonlinear_tides/make_gyre_data.py` |
| `mams_profiles/MAMS<mass>Msun/` | 28 middle-age main-sequence MESA runs (0.15–8 Msun), rerun 2026-10-17, with `pulse_extras.dat`; each `.mesa` links to `mesa/mams/models/` | `scripts/mams_profiles` |
| `redgiant_runs/20261116T090931Z/` | the MESA runs that produced the 9 giant models in `mesa/red_giant/models/` | `scripts/redgiant_runs` |
| `giant_pertde/critical_radius_1M10R_8M40R/` | perTDE energy scans and critical pericentres (`critical_radii.csv`) for 1M_10R and 8M_40R | `scripts/giant_pertde` |
| `hr_background/` | random Gaia DR3 sample (Teff, L) behind the HR diagram, with its query, date and checksum | `scripts/redgiant_runs/pipeline/plot_hr.py fetch` |

## Notes

- Saved JSON records contain the absolute paths that existed when each run
  was made. The loaders resolve files inside the folder you pass, so moved
  or renamed folders still load.
- Byte-identical copies (frozen MESA/GYRE binaries, libraries, input
  models) are stored once; the other copies are relative symlinks to that
  file. To turn a link back into a normal file:
  `cp --remove-destination "$(readlink -f FILE)" FILE`.
- Removed on 2026-11-23: `mesa_diagnostics/` (finished low-mass MESA/GYRE
  pilot) and its code `scripts/mesa_diagnostics/`.
- Moved on 2026-11-23: `run_gyre/*` to `gyre_results/red_giant/`, and the
  main-sequence GYRE data from `tidal_effect/with_nonlinear_tides/data/gyre`
  to `gyre_results/mams/`.
- Removed on 2026-11-19: all 3M_40R mode calculations and diagnostics (they
  used a GYRE grid floor too coarse for that star), superseded attempts, and
  the l=3–8 searches.
