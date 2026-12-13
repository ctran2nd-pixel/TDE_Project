# MESA and GYRE stellar models

This repository builds stellar models with MESA and computes their adiabatic
oscillation modes with GYRE, for use in tidal-disruption (TDE) calculations.
It contains five workflows, each with its own folder in `scripts/` and
`results/`, plus the tidal-response codes in `tidal_effect/`:

| Workflow | Code | What it does |
|---|---|---|
| Main-sequence models | `scripts/mams_profiles/` | middle-age main-sequence (MAMS) MESA models for any list of masses |
| Giant models | `scripts/redgiant_runs/` | MESA giants stopped at a chosen radius |
| GYRE modes | `scripts/run_gyre/` | GYRE runs for any MESA pulsation model, including the giant l=2 mode searches |
| Giant TDE thresholds | `scripts/giant_pertde/` | critical pericentres of the giants with the `tidal_effect/pertde` code |
| Tidal response codes | `tidal_effect/` | `pertde` (tidal disruption energy) and `bintides` (binary dynamical tides, linear and nonlinear); see [its README](tidal_effect/README.md) |
| TDECalculator handoff | `scripts/run_gyre/` (`tde_bridge.py`) | adapter from a GYRE run to the collaborator's `TDECalculator.py` |

A fast carbon-oxygen white-dwarf MESA case is in `mesa/white_dwarf/`.

**Where to find things**

- Figures: [`figures/`](figures/README.md), with a table of what each shows.
- GYRE results: [`results/gyre_results/`](results/gyre_results/README.md), every GYRE calculation in one place.
- Other results: [`results/README.md`](results/README.md) lists every results folder.
- Stellar models: [`mesa/mams/models`](mesa/mams/models/catalog.json) (28
  main-sequence) and [`mesa/red_giant/models`](mesa/red_giant/models/catalog.json)
  (9 giants). Each catalog records paths, hashes, central abundances and the
  original run.

## Layout

```text
README.md, requirements.txt, Makefile
figures/                           every finished figure (PNG + PDF) and its index
mesa/                              MESA work directories (inlists, src/, make/)
  mams/                            main-sequence template and models/<case>/
  red_giant/                       radius-selected template, inlists/ and models/<case>/
  white_dwarf/                     fast CO white-dwarf case
  gyre_export_snippet.inlist       controls that make MESA write a GYRE model
scripts/                           code: scripts/<workflow>/{pipeline,notebook,tests}
  mams_profiles/                   main-sequence grid: prepare, run or submit
  redgiant_runs/                   radius-selected giant runs
  run_gyre/
    pipeline/gyre_pipeline.py      reusable GYRE runner
    pipeline/run_gyre.py           command-line entry point
    pipeline/mode_campaign.py      giant mode scouts, searches and convergence checks
    pipeline/full_l2_batch.py      full-band l=2 search split into windows
    pipeline/mode_chunks.py        split one search into padded chunks
    pipeline/plot_l2_spectra.py    giant l=2 spectrum figures
    pipeline/tde_bridge.py         GYRE-to-TDECalculator file adapter
    pipeline/prepare_tde.py        command line for the adapter
    pipeline/build_tde_notebook.py generator of the handoff notebook
    notebook/run_gyre.ipynb        guided GYRE run
    notebook/GYRE_mode_campaign.ipynb   giant l=2 mode searches
    notebook/GYRE_to_TDECalculator.ipynb   handoff interface
    notebook/model_grid/           earlier ZAMS/MAMS/TAMS runs (records only)
  giant_pertde/                    giant critical pericentres
results/                           generated output (ignored by Git except its README and gyre_results/)
  gyre_results/                    every GYRE calculation: mams/ (main sequence), red_giant/
tidal_effect/                      pertde + bintides codes, tests, goldens and figures
                                   (reads results/gyre_results/mams and mesa/mams/models);
                                   its results/ and movies stay local (ignored by Git)
```

The 37 canonical MESA models are in Git: `mesa/mams/models/<case>/` and
`mesa/red_giant/models/<case>/` each hold the GYRE input (`.mesa`), the MESA
profile, `pulse_extras.dat` and the inlist used. Other generated results stay
out of Git: they are reproducible products, and large grids belong in a GitHub
Release or a data archive.

The nine giants are 1, 3, 5 and 8 Msun at 40 Rsun and at log R = 1.6, plus
1 Msun at 10 Rsun. The two 3-Msun models have exhausted central helium
(post-core-helium-exhaustion / early AGB); the others have hydrogen-depleted,
helium-rich centers. The [giant notebook](scripts/redgiant_runs/notebook/redgiant_runs.ipynb)
explains the input controls and run preparation.

The giant l=2 mode searches are in
[GYRE_mode_campaign.ipynb](scripts/run_gyre/notebook/GYRE_mode_campaign.ipynb)
(GYRE 7.2.1, band-matrix solver). Saved searches cover 1M_10R, 8M_40R and
5M_40R. Pressure-isolated scouts only locate frequency windows; they are not
accepted modes. A completed GYRE run alone does not make a complete or
accurate TDE mode catalog. The l=3–8 searches and all 3M_40R mode
calculations were deleted; the 3M_40R searches used GYRE's default
`dx_min`, which was shown to be too coarse for that star.

## Setup

### 1. Clone

```bash
git clone git@github.com:ZihanZhou26/mesa_tutorial.git
cd mesa_tutorial
```

The repository is private; the owner grants access in the GitHub settings.

### 2. MESA

Install MESA and the MESA SDK by following the
[official guide](https://docs.mesastar.org/en/latest/installation.html), then
point `MESA_DIR` at the source tree and start the SDK:

```bash
export MESA_DIR=/absolute/path/to/mesa
source "$MESASDK_ROOT/bin/mesasdk_init.sh"   # or your SDK's own command
test -d "$MESA_DIR/star"
```

The models were built with:

| Workflow | MESA | Compiler and SDK |
|---|---|---|
| main-sequence models | version identifier `6d0b0f2` | `gfortran 13.1.0`, SDK `x86_64-linux-23.7.3`, `CRMATH` |
| white-dwarf case | release `r24.08.1` | matching SDK |

A different release may rename controls or change numerical details; compare
its defaults with the inlists before running.

The MAMS and white-dwarf work directories provide these scripts:

| Script | Action |
|---|---|
| `./mk` | compile `src/` against MESA and produce the local `star` executable |
| `./rn` | run, reading `inlist` (which points to the other inlists) |
| `./re [photo]` | restart from a snapshot in `photos/` (latest if none given) |
| `./clean` | remove compiled files and `star` |

The radius-selected template provides `./mk`; use the red-giant launcher to
prepare separate case directories and submit runs. Recompile after changing
`src/` or switching MESA installations; inlist edits take effect on the next run.

### 3. GYRE

Install GYRE from the
[GYRE quick start](https://gyre.readthedocs.io/en/stable/user-guide/quick-start.html)
and expose it:

```bash
export GYRE_DIR=/path/to/gyre
```

The pipeline looks for the executable in this order: `--gyre-executable`,
`$GYRE_DIR/bin/gyre`, then `gyre` on `$PATH`. The saved results in
`results/gyre_results/` were computed with GYRE 7.2.1.

### 4. Python

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Python 3.9 or newer. Run every command below from the repository root.

## 1. Main-sequence (MAMS) models

### What the models are

The initial hydrogen fraction follows from the adopted helium and metal
fractions,

$$
X_{\mathrm{initial}} = 1-Y-Z = 1-0.2703-0.0142 = 0.7155 .
$$

Evolution starts on the pre-main sequence and stops when the central hydrogen
fraction satisfies $X_{\mathrm{c}}(\mathrm{H}^1) < 0.35$, about half its
initial value; this is the project's operational definition of *middle-age
main sequence*. MESA checks the condition after a timestep, so the final value
can lie slightly below 0.35.

The physics template is `mesa/mams/inlist_project`:

| Setting | Value | Meaning |
|---|---:|---|
| Initial model | pre-main sequence | MESA constructs and relaxes a pre-main-sequence model |
| Nuclear network | `mesa_49.net` | 49-isotope network |
| Initial mass | set per run | stellar mass in solar masses |
| Initial helium | `Y = 0.2703` | helium mass fraction |
| Initial metallicity | `Z = 0.0142` | metal mass fraction |
| Type-1 opacity metallicity | `Zbase = 0.0142` | kept equal to `Z` |
| Mixing length | `Cox`, `alpha = 2.0` | MLT formulation and parameter |
| Overshoot | `f = 0.0001`, `f0 = 0.0005` | exponential overshoot |
| Mesh coefficient | `1.0` | spatial resolution |
| Brunt-Väisälä smoothing | `0` cells | unsmoothed profile |
| Termination | central H-1 below `0.35` | MAMS definition |
| Pulse output | `GYRE`, with center point and composition double points | oscillation-ready model |

### Compile once

```bash
cd mesa/mams && ./mk && cd ../..
```

The pipeline links every run directory to this `mesa/mams/star`.

### Generate a grid

Open `scripts/mams_profiles/notebook/mams_profiles.ipynb` and edit the
parameter cell:

```python
MASSES_MSUN = [1.0, 1.5, 2.0]
INITIAL_Y = 0.2703
INITIAL_Z = 0.0142
CENTRAL_H1_LIMIT = 0.35
PARTITION = "typhon"
WALLTIME = "7-00:00:00"
CPUS_PER_TASK = 1
OVERWRITE = False
PREPARE_RUNS = True
RUN_LOCAL = False
SUBMIT_SLURM = False
```

Labels replace the decimal point with `p`: `0.15` → `MAMS0p15Msun`,
`1.0` → `MAMS1Msun`, `3.01` → `MAMS3p01Msun`. The preview cell shows only the
settings the pipeline changes; check them before creating directories.
Preparing creates one isolated directory per mass:

```text
results/mams_profiles/
├── manifest.json
└── MAMS1Msun/
    ├── inlist, inlist_project, inlist_pgstar
    ├── metadata.json
    ├── run.sh
    ├── submit.slurm
    └── star -> ../../../mesa/mams/star
```

Re-running with identical settings reuses a directory; different settings for
an existing label raise an error. `OVERWRITE = True` replaces that directory
and everything in it, so set it back to `False` afterwards.

To run, set `RUN_LOCAL = True` (sequential, can be slow for low masses) or
`SUBMIT_SLURM = True` (one independent job per mass; adjust `PARTITION`,
`WALLTIME` and `CPUS_PER_TASK`). MESA is normally single-task, so start with
one CPU. The same steps from the command line:

```bash
python3 scripts/mams_profiles/pipeline/mams_pipeline.py --masses 0.8 1.0 1.2              # prepare only
python3 scripts/mams_profiles/pipeline/mams_pipeline.py --masses 0.8 1.0 1.2 --run-local
python3 scripts/mams_profiles/pipeline/mams_pipeline.py --masses 0.8 1.0 1.2 \
  --partition typhon --walltime 7-00:00:00 --cpus-per-task 1 --submit-slurm
python3 scripts/mams_profiles/pipeline/mams_pipeline.py --help
```

Monitor Slurm jobs with `squeue -u "$USER"`,
`sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode` and `scancel JOB_ID`.

### Generated files

| Path | Purpose |
|---|---|
| `inlist_project` | exact mass-specific controls |
| `metadata.json` | physical and scheduler parameters |
| `run.sh`, `submit.slurm` | local launcher and Slurm job |
| `LOGS/history.data`, `LOGS/profile*.data` | evolution history and profiles |
| `photos/` | restart snapshots |
| `MAMS<mass>Msun.profile` | final MESA profile (named globals, then zone-by-zone structure); see below for the extra columns |
| `MAMS<mass>Msun.mesa` | final GYRE-format model (first line: points, mass in g, radius in cm, luminosity in erg/s, format version) |
| `pulse_extras.dat` | EOS data for nonlinear tides on exactly the points of the `.mesa` file (below) |

**Output for nonlinear tides.** The cubic pressure coupling of nonlinear tides
needs the adiabatic EOS derivative
$(\partial\Gamma_1/\partial\ln\rho)_s = (\partial\Gamma_1/\partial\ln\rho)_T
+ (\partial\Gamma_1/\partial\ln T)_\rho\,(\Gamma_3-1)$, which the GYRE file lacks.
`mesa/mams/src/run_star_extras.f90` writes it without changing the evolution:

- extra profile columns in every cell: `dGamma1_dlnRho_s`, its two partials
  `dGamma1_dlnRho_T` and `dGamma1_dlnT_Rho`, `gamma1`, `gamma3`, `grad_ad`,
  `chiRho`, `chiT`, `Peos`, and the mass fraction of every isotope;
- `pulse_extras.dat`: the derivative, its partials, $\Gamma_3-1$ and the H-1,
  He-3, He-4 and remaining mass fractions on the `.mesa` points, mapped there
  by MESA's own pulse-data routine. Its `r`, `rho` and `Gamma_1` columns repeat
  the `.mesa` file's and match them exactly.

A finished run has both final files, and its `mesa.out` contains
`termination code: xa_central_lower_limit`. The final notebook section shows
this status for every mass.

`mesa/mams/models/<label>/` holds the 28 production MAMS model bundles
(0.15–8 M_sun, plus 1.5, 3.01 and 5.1 M_sun). The first eight (0.15, 0.3, 0.4,
0.5, 0.7, 1, 3 and 8 M_sun) used `mesh_delta_coeff = 2.0`, the rest the
template's `1.0`; with those values the pipeline reproduces every file byte for
byte. The full reruns of all 28 (2026-10-17, with `pulse_extras.dat` and the
extended profiles) are in `results/mams_profiles/`, which Git ignores; each
run's `.mesa` there is a link to the identical canonical file in
`mesa/mams/models/`.

### Change the grid

- **Mass:** edit `MASSES_MSUN`; filenames and directories follow.
- **Composition:** edit `INITIAL_Y` and `INITIAL_Z` together. The pipeline
  keeps `initial_z` and `Zbase` equal and checks $1-Y-Z>0$. Choose a central
  hydrogen limit below the new initial fraction, and record the abundance
  mixture, since $Z$ alone leaves it unspecified.
- **Mesh:** `--mesh-delta-coeff` (the `mesh_delta_coeff` field of
  `MAMSConfig`) sets MESA's resolution; larger is coarser.
- **Age:** `CENTRAL_H1_LIMIT` sets the stopping point; for example `0.60`
  (early), `0.35` (MAMS), `0.05` (late main sequence). These are operational
  labels; a precise ZAMS or TAMS needs its own physical criterion.
- **Convection, overshoot, network:** edit `mesa/mams/inlist_project`
  (`new_net_name`, `mixing_length_alpha`, `MLT_option`, `overshoot_f`,
  `overshoot_f0`), use a new output root, and commit the change.

Post-main-sequence, helium-burning and compact-object models need different
initial models, networks, mass loss and termination conditions; build them as
separate work directories under `mesa/`.

## 2. White-dwarf case

`mesa/white_dwarf/` is a runnable MESA `r24.08.1` work directory. It starts
from the bundled `co_core.mod` checkpoint, produced from the standard
`Z = 0.02`, approximately `3.1 M_sun` progenitor (stored mass about
`3.0784 M_sun` before envelope removal), so it skips the pre-main-sequence,
main-sequence, core-helium-burning and C/O-core stages. It runs two stages:

1. `inlist_remove_env`: remove the AGB envelope and write `co_wd.mod`;
2. `inlist_settle`: enable element diffusion and write `final.mod`.

```bash
export MESA_DIR=/path/to/mesa-r24.08.1
cd mesa/white_dwarf
./mk
./rn
```

`./mk` is required: it builds `star` with this case's
`src/run_star_extras.f90`, which holds the envelope-removal logic. The run
writes `remove_env.log` with `LOGS_remove_env/`, `settle.log` with
`LOGS_settle/`, `co_wd.mod` (young white dwarf) and `final.mod` (settled white
dwarf); follow a stage with `tail -f remove_env.log`. Earlier output is moved
into a timestamped `archive/` first. Changing `initial_mass` or `initial_z`
does not change the progenitor: that needs a matching checkpoint from a
separate, longer run.

## 3. GYRE oscillations

### Export a pulsation model

GYRE needs a **GYRE-format pulsation file** (`.mesa`), not a MESA
`profile*.data`. Add the controls in `mesa/gyre_export_snippet.inlist` to the
MESA inlist; the essential one is `pulse_data_format = 'GYRE'`. The MAMS
template already does this. Pass the path to any GYRE-format model, including
one of the canonical MESA bundles.

### Run

```bash
python scripts/run_gyre/pipeline/run_gyre.py mesa/red_giant/models/1M_10R/1M_10R.mesa \
  --output-dir results/gyre_results/1M_10R --dry-run  # remove --dry-run to run GYRE
make dry-run MODEL=mesa/mams/models/MAMS1Msun/MAMS1Msun.mesa
make run MODEL=mesa/mams/models/MAMS1Msun/MAMS1Msun.mesa
```

The defaults match the quadrupole modes used in the TDE project: `l = 2`,
`n_pg = -20 … 20`, dimensionless angular frequency `0.1 … 20` on a
2000-point inverse grid, frequencies reported in cycles per day, adiabatic and
nonrotating with a vacuum outer boundary. All are options (`--help`); for
example, several degrees in microhertz:

```bash
python scripts/run_gyre/pipeline/run_gyre.py mesa/mams/models/MAMS1Msun/MAMS1Msun.mesa \
  --l 0 1 2 --freq-min 10 --freq-max 5000 --freq-units UHZ \
  --grid-type LINEAR --n-freq 4000 --output-dir results/gyre_results/my_star_multi_l
```

An existing output directory is replaced only with `--overwrite`. Each run
directory holds:

```text
input_model.mesa       copy of the input model, so gyre.in stays portable
gyre.in                complete generated namelist
gyre.log               solver output
summary.h5             one row per mode
detail.id*.l*.n*.h5    radial eigenfunctions, with collision-free mode IDs
modes.csv              readable mode catalogue
run_metadata.json      paths, settings, checksum, status
```

The HDF5 files follow GYRE's
[output format](https://gyre.readthedocs.io/en/stable/ref-guide/output-files/file-formats.html).

### Notebooks

- `notebook/run_gyre.ipynb` validates a model, shows the namelist, optionally
  runs GYRE (`RUN_GYRE = False` by default), and plots the eigenfunctions of a
  chosen mode.
- `notebook/GYRE_mode_campaign.ipynb` covers the giant l=2 mode searches,
  their convergence checks and the spectrum figures in
  `figures/giant_l2_spectra/`. It reads saved results and launches no jobs.
- `notebook/model_grid/` keeps the earlier ZAMS, MAMS and TAMS runs at 1, 3, 5
  and 8 M_sun and Z = 0.0001, 0.0142, 0.03, with their saved outputs, and
  `comparison_graphs.ipynb`. They are records: their model paths point to the
  machine they were run on.

## 4. TDECalculator handoff

The collaborator's unmodified `TDECalculator.py` reads `summary.h5`, assumes
every row is a quadrupole mode, and opens files named `detail.l2.n+0.h5`,
`detail.l2.n-1.h5`, …, whereas GYRE runs here use ID-bearing names such as
`detail.id17.l2.n+0.h5`. The bridge selects `l = 2`, requires a unique f mode
(`n_pg = 0`), rejects duplicate radial orders, checks the fields and the common
radial grid, and writes a fresh compatibility directory with
`tde_bridge_manifest.json`. It never modifies the GYRE run or overwrites a
staging directory.

```bash
python scripts/run_gyre/pipeline/prepare_tde.py inspect results/gyre_results/my_star
python scripts/run_gyre/pipeline/prepare_tde.py prepare results/gyre_results/my_star \
  --output-dir results/tde_stage/my_star_subset --n-pg-min -10 --n-pg-max 10 --dry-run
python scripts/run_gyre/pipeline/prepare_tde.py prepare results/gyre_results/my_star \
  --output-dir results/tde_stage/my_star
python scripts/run_gyre/pipeline/build_tde_notebook.py      # then open notebook/GYRE_to_TDECalculator.ipynb
python -m pytest scripts/run_gyre/tests -q                  # synthetic-HDF5 tests of the bridge
```

- **Transfer:** `copy` is the portable default; `--transfer-mode hardlink` or
  `symlink` saves space but depends on the source filesystem.
- **Frequencies:** the bridge passes the dimensionless `summary['omega']`
  that the calculator consumes, not the display `freq`.
- **Subsets:** `--n-pg-min`/`--n-pg-max` are inclusive, recorded exploratory
  filters; a subset still needs the f mode and does not mean the omitted modes
  are negligible.
- **Units:** the consumed fields are cgs (`M_star`, `M_r` in g; `R_star` in
  cm; `rho` in g cm^-3; `x = r/R_star`). The bridge checks that the f-mode
  surface `M_r` matches `M_star` to 1e-6 and does not infer units from labels.
- **Running TDECalculator:** the notebook stages in a temporary directory and
  runs the calculation only with `RUN_TDE = True`. The TDE clone must contain
  both `TDECalculator.py` and `M-gamma.txt`, and needs SciPy and `pygyre`.
  While constructing the calculator the bridge changes the working directory
  to that clone (for its relative `M-gamma.txt` lookup) and then restores it,
  so do not call it from several threads at once.
- **Scope:** staging validates a file interface, not every TDE assumption.
  `M-gamma.txt` is calibrated on MAMS models, so confirm or recompute it before
  interpreting red-giant results. Dense red-giant mode spectra cost roughly
  O(`N^2 × n_modes`) in the calculator; check convergence in both the GYRE scan
  and the calculator's `N` time samples. The manifest records the staged
  inputs only, not the calculator's result.

## Giant models in perTDE

The [critical-pericentre notebook](scripts/giant_pertde/notebook/giant_critical_radius.ipynb)
uses the retained full-equation `1M_10R` and `8M_40R` quadrupole spectra with
the existing `tidal_effect/pertde` energy-response engine. Its
[implementation](scripts/giant_pertde/pipeline/giant_pertde.py) is a thin
layer over perTDE, read top to bottom in four sections (star, one encounter,
scan, run). It reads `results/gyre_results/red_giant/<case>/modes.csv`, the
canonical MESA models and an `M-gamma.txt` table; `giant_plot.py` draws the
figure and `export_modes.py` rebuilds the mode tables from the raw GYRE runs.
Saved scan: `results/giant_pertde/critical_radius_1M10R_8M40R/`
(`critical_radii.csv`); figure:
`figures/giant_tde/critical_pericentre_1M10R_8M40R.png`.

This energy-only interface uses `D²/N = |Q_normalized|²/4` and the full MESA
structure for gravitational binding energy. It does not fabricate missing
eigenfunctions or produce debris/fallback results. An FFT evaluates the same
causal trapezoidal convolution as the existing calculator, with time-step and
integration-duration checks recorded separately.

The reported critical pericentre solves `max_t E_Q = gamma |U_bind|`; it differs
from the orbital radius at the first threshold crossing. These are conditional
estimates: the retained frequency windows are incomplete, and the mass-only
gamma table was calibrated on main-sequence stars. Its applicability to giant
disruption or envelope stripping has not been established. Output includes
illustrative gamma sensitivity, source hashes, and numerical diagnostics.

## Troubleshooting

**MESA**

- *`MESA_DIR` is unset:* export it (add it to your shell startup file) and
  recompile with `./mk`.
- *`star` is missing or not executable:* run `./mk` in that work directory
  with the SDK active and read the first compiler error.
- *Unknown inlist control:* a different MESA release; compare
  `$MESA_DIR/star/defaults/` and the changelog, or use the versions above.
- *A prepared directory exists with different settings:* read its
  `metadata.json`, keep useful output, then use a new `OUTPUT_ROOT` or one
  intentional `OVERWRITE = True`.
- *A Slurm job exits immediately:* read `slurm-JOB_ID.err` and `mesa.err`;
  compute nodes must see the same repository path, MESA installation,
  libraries and environment as the login node (add module commands to
  `submit.slurm` if needed).
- *No final files:* read the end of `mesa.out`, then `mesa.err` and
  `LOGS/history.data` (timestep limit, convergence failure, unknown control,
  missing data). Keep the failed directory as evidence.
- *PGSTAR display errors on a batch node:* set the window flags in
  `mesa/mams/inlist_pgstar` to `.false.` and prepare the runs again.

**GYRE**

- *Model rejected:* MESA must write it with `pulse_data_format = 'GYRE'`;
  renaming a profile does not convert it.
- *No modes found:* widen the frequency interval, raise `--n-freq`, or switch
  between `LINEAR` and `INVERSE`.
- *Too many cores:* pass `--threads 1` (the default) or an explicit count.
- *Unclear frequency range:* start from the dynamical frequency with a broad
  scan, then refine.
- *Rotation or nonadiabatic physics:* not covered; extend `&rot` or
  `&nad_output` deliberately.

## Reproducibility checklist

For every shared grid, record: the Git commit; the MESA version, SDK and
compiler; all masses; $Y$, $Z$ and the abundance mixture; the termination
limit; network, convection and overshoot settings; any change to
`run_star_extras.f90`; local or scheduler execution; the GYRE version and
options; and the `manifest.json`, `metadata.json` and `run_metadata.json`
files.

## References

- [MESA documentation](https://docs.mesastar.org/) ·
  [installing](https://docs.mesastar.org/en/latest/installation.html) ·
  [running](https://docs.mesastar.org/en/latest/using_mesa/running.html)
- [GYRE documentation](https://gyre.readthedocs.io/)
