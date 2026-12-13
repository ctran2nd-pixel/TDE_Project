# GYRE results

Every GYRE calculation of the project lives here. New GYRE runs should be
written here too (`run_gyre.py` and the Makefile default to this folder).
Frequencies are dimensionless, ω = σ / sqrt(G M / R³), unless a file says
otherwise.

```text
gyre_results/
├── mams/<star>/                 28 main-sequence models, l = 0, 2, 4
└── red_giant/
    ├── 1M_10R/modes.csv         final l = 2 mode table, 99 modes
    ├── 8M_40R/modes.csv         4,939 modes
    ├── 5M_40R/modes.csv         9,831 modes
    └── raw/                     the GYRE runs these tables come from
        ├── campaign_1M10R_8M40R/
        ├── batch_5M40R/
        └── spectra_1M10R_8M40R/, spectra_5M40R/
```

## Main sequence: `mams/<star>/`

28 middle-age main-sequence models, 0.15–8 Msun. Each folder has
`summary.h5` + `detail.l2.n±k.h5` (l = 2, the layout pertde and bintides
read), `summary.l0.h5`/`detail.l0.*`, `summary.l4.h5`/`detail.l4.*`, the GYRE
inputs `gyre.l*.in` and logs, and a copy of the model `<star>.mesa`.
`mams/mesa_sources.json` records the sha256 of the MESA inputs
(`mesa/mams/models/<star>/`); `runs.json` is the GYRE run log. Made by
`tidal_effect/with_nonlinear_tides/make_gyre_data.py`.

## Red giants: start with `red_giant/<star>/modes.csv`

One row per retained l = 2 mode, ordered by frequency:

| Column | Meaning |
|---|---|
| `omega` | dimensionless angular frequency |
| `D2_over_N` | perTDE overlap ratio D_n²/N_n = \|Q_normalized\|²/4, the only mode input of the energy calculation |
| `strength_fraction` | \|Q_normalized\|²/C₂, share of the source-grid forcing norm (not tidal energy) |
| `n_pg` | GYRE radial order; it can repeat in giants |
| `gyre_id` | GYRE mode id within `source_run` |
| `source_run` | the GYRE run the mode comes from, relative to `red_giant/` |

`modes.json` next to it records the MESA model and its sha256, M, R, the
binding energy, how D²/N was obtained, and the table's sha256. 1M_10R uses
the finest-grid (w_osc = 80) high-order overlaps; 8M_40R and 5M_40R use GYRE's
native Q and E. All bands are finite: these are not complete catalogues.

`scripts/giant_pertde/pipeline/giant_pertde.py run` reads these tables and
the models in `mesa/red_giant/models/`. `giant_pertde.py export-modes`
rebuilds them from the mode lists and reports in `raw/` (no eigenfunctions
needed); the rebuilt tables are byte-identical to the saved ones.

## Red giants: `raw/`

| Folder | Contents | Made by |
|---|---|---|
| `raw/campaign_1M10R_8M40R/` | 1M_10R and 8M_40R search, run 2026-11-17. `full_seeds/` main-peak runs (1M_10R peak, 8M_40R peak and its Rayleigh variant), `full_discovery/8M_40R_l2_1to80/band_00…07` (8M_40R full band 1 ≤ ω ≤ 80), `full_refinement/1M_10R_l2_peak1_w80` (1M_10R finest grid), `scouts/` (approximate locators), and the campaign plans and status records | `scripts/run_gyre/pipeline/mode_campaign.py` |
| `raw/batch_5M40R/` | 5M_40R full band 1 ≤ ω ≤ 80 in 13 windows `windows/5M_40R/w0000…w0012`, run 2026-11-18 (mode lists only) | `scripts/run_gyre/pipeline/full_l2_batch.py` |
| `raw/spectra_1M10R_8M40R/`, `raw/spectra_5M40R/` | data, caption and provenance of the figures in `figures/giant_l2_spectra/` | `scripts/run_gyre/pipeline/plot_l2_spectra.py` |

Layout of one raw GYRE run:

```text
manifest.json            inputs (model/EOS hashes), frequency band, GYRE settings, Slurm settings
frozen/                  copies of the model, EOS table, GYRE program and scripts used
tasks/l2_baseline/       standard settings: gyre.in, gyre.log, status.json, summary.h5, detail.*.h5
tasks/l2_dense_scan/     twice the frequency-scan points (only where it was run)
tasks/l2_dense_grid/     twice the scan points and spatial resolution (only where it was run)
baseline_report.json     processed mode table (frequency, normalized Q, strength fraction, root flags)
convergence_report.json  baseline versus the dense tasks
```

Red-giant eigenfunction files are named `detail.id<ID>.l2.n<n_pg>.h5`: in
giants radial orders can repeat, and only the ID is unique. Pilot runs,
conditioning tests and never-run task shells were deleted on 2026-11-23.

## What is in Git

Everything here is tracked except, for the red giants, the eigenfunction
files `detail*.h5` (11 GB) and the copied GYRE program files in `frozen/`.
The main-sequence eigenfunctions are tracked.

Saved JSON records keep the absolute paths of the time they were made
(`results/run_gyre/...`, `tidal_effect/with_nonlinear_tides/data/gyre/...`,
`red_giant_l8/20261117T073939Z`, ...); the loaders resolve files inside the
folder you pass, so the moved folders still load.
