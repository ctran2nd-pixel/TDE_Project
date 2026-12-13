# Historical implementation quick start

For current work, use the maintained [`bintides` workflow](../README.md) and
its [comparison notebook](../scripts/nonlinear_twin_run/notebook/twin_run.ipynb).
The commands below reproduce the earlier `binary_tides` reference package.

For the nonlinear upgrade, read `docs/nonlinear-quickstart.md` and run
`python -m examples.nonlinear_comparison --modes f --case all`.
The older commands below reproduce the preserved linear examples.

Use Python 3.10 or newer. Run commands from this directory.

```bash
python -m pip install -r requirements.txt
python -m examples.minimal_binary
```

Read `examples/minimal_binary.py` first, then `binary_tides/system.py`.
The full module map is in `README.md`.

Reproduce both examples and their point-mass controls:

```bash
python run_examples.py --case all
```

Save a separate run with `--output results_new`. Use `--help` for model and
orbital parameters. All 25 converted stellar models are already included.

Run the tests:

```bash
python -m unittest discover -s tests -v
```

Rebuild figures or the interactive report:

```bash
python make_figures.py --gif
python make_report.py
```

Render density videos with FFmpeg and libx264 installed on PATH:

```bash
python render_density_movies.py --root . --case binary
python render_density_movies.py --root . --case capture
```

Add `--preview` for still frames. The physics of reconstruction is in
`visualization/density.py`, separate from the screen layout and encoder.
