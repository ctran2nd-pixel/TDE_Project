#!/usr/bin/env python3
"""Hertzsprung-Russell diagram of the radius-selected giant MESA runs.

Background: the density of a random sample of Gaia DR3 stars with
parallax_over_error > 10, using GSP-Phot effective temperatures and FLAME
luminosities (both model-based Gaia estimates). Foreground: one MESA
evolutionary track per mass (from the 40 Rsun run), starting at the zero-age
main sequence, with the stopping point of every run marked (the 10^1.6 Rsun
stops coincide with the 40 Rsun stops to within 0.01 dex). Dashed lines are
constant radius, L = 4 pi R^2 sigma Teff^4, for the 10 and 40 Rsun targets.
White diamonds: the 28 middle-age main-sequence (MAMS) models of
results/mams_profiles, joined in order of mass; those runs saved only their
first and last steps, so only the X_c(H) = 0.35 models are shown.

The ZAMS is taken as the first history row where nuclear luminosity exceeds
99% of the surface luminosity; the pre-main-sequence part is not drawn.
Requires NumPy and Matplotlib (repository requirements.txt); the fetch step
needs internet access to the ESA Gaia archive. From the repository root::

    python scripts/redgiant_runs/pipeline/plot_hr.py fetch   # once, about 3 MB
    python scripts/redgiant_runs/pipeline/plot_hr.py plot
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CASES_DIR = ROOT / 'results/redgiant_runs/20261116T090931Z/runs/cases'
MAMS_DIR = ROOT / 'results/mams_profiles'
BACKGROUND_DIR = ROOT / 'results/hr_background'
BACKGROUND_CSV = BACKGROUND_DIR / 'gaia_dr3_flame_sample.csv'
FIGURE_DIR = ROOT / 'figures/giant_models'
TEFF_SUN = 5772.0  # K, IAU 2015 nominal solar effective temperature
GAIA_TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'
SYNC_ROW_LIMIT = 50000
# random_index is uniform over 0..~1.8e9, so this keeps ~0.06% of Gaia sources;
# the result (~46k rows) must stay below the archive's 50,000-row sync limit
GAIA_QUERY = (
    'SELECT gs.source_id, ap.teff_gspphot, ap.lum_flame, gs.parallax '
    'FROM gaiadr3.gaia_source AS gs '
    'JOIN gaiadr3.astrophysical_parameters AS ap ON gs.source_id = ap.source_id '
    'WHERE gs.parallax_over_error > 10 AND gs.random_index < 1000000 '
    'AND ap.lum_flame IS NOT NULL AND ap.teff_gspphot IS NOT NULL'
)

STYLE = {
    'font.size': 16, 'axes.labelsize': 20, 'xtick.labelsize': 16,
    'ytick.labelsize': 16, 'legend.fontsize': 14, 'lines.linewidth': 2.2,
    'lines.markersize': 6, 'figure.dpi': 150, 'savefig.dpi': 300,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': 'stix',
    'font.family': 'STIXGeneral', 'text.usetex': False,
}

# mass -> (color, stage of the 40 Rsun endpoint, from mesa/red_giant/models)
MASSES = {
    1: ('#0072B2', 'red-giant branch'),
    3: ('#009E73', 'early AGB'),
    5: ('#E69F00', 'base of red-giant branch'),
    8: ('#D55E00', 'Hertzsprung gap'),
}
# runs whose stopping points are marked; the 10^1.6 Rsun stops lie within
# 0.01 dex of the 40 Rsun stops and are drawn underneath them
TARGETS = ('logR1p6', '40R', '10R')
XLIM, YLIM = (4.45, 3.45), (-2.9, 4.2)


def fetch_gaia_sample(output=BACKGROUND_CSV, timeout=600):
    """Download the Gaia DR3 sample once; record the query and checksum next to it."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'{output} exists; delete it to download again')
    data = urllib.parse.urlencode({'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv',
                                   'QUERY': GAIA_QUERY}).encode()
    with urllib.request.urlopen(urllib.request.Request(GAIA_TAP, data=data), timeout=timeout) as response:
        body = response.read()
    header = body.split(b'\n', 1)[0].strip().decode()
    rows = body.count(b'\n') - 1
    if rows >= SYNC_ROW_LIMIT:
        raise ValueError(f'{rows} rows: the sync limit truncated the sample; lower the random_index cut')
    if header != 'source_id,teff_gspphot,lum_flame,parallax':
        raise ValueError(f'Unexpected Gaia response header: {header[:200]}')
    temporary = output.with_suffix('.tmp')
    temporary.write_bytes(body)
    temporary.rename(output)
    record = {'source': GAIA_TAP, 'query': GAIA_QUERY, 'retrieved_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'rows': rows, 'sha256': hashlib.sha256(body).hexdigest(),
              'columns': {'teff_gspphot': 'K, Gaia GSP-Phot effective temperature',
                          'lum_flame': 'Lsun, Gaia FLAME luminosity', 'parallax': 'mas'}}
    output.with_name(output.stem + '_query.json').write_text(json.dumps(record, indent=2) + '\n')
    return output, record['rows']


def load_background(path=BACKGROUND_CSV):
    """Return log10 Teff and log10 L/Lsun of the Gaia sample (rows with positive values)."""
    data = np.genfromtxt(path, delimiter=',', names=True)
    teff, lum = data['teff_gspphot'], data['lum_flame']
    keep = np.isfinite(teff) & np.isfinite(lum) & (teff > 0) & (lum > 0)
    return np.log10(teff[keep]), np.log10(lum[keep]), int((~keep).sum())


def load_history(case_dir):
    """Return log10 Teff, log10 L/Lsun and the ZAMS row index of one MESA run."""
    data = np.genfromtxt(Path(case_dir) / 'LOGS/history.data', skip_header=5, names=True)
    log_teff, log_l = data['log_Teff'], data['log_L']
    nuclear = 10.0**data['log_LH'] + 10.0**data['log_LHe']
    burning = np.flatnonzero(nuclear / 10.0**log_l > 0.99)
    if burning.size == 0:
        raise ValueError(f'{case_dir}: no row with L_nuc/L > 0.99')
    if not (np.all(np.isfinite(log_teff)) and np.all(np.isfinite(log_l))):
        raise ValueError(f'{case_dir}: nonfinite Teff or L in history')
    return log_teff, log_l, int(burning[0])


def load_mams(mams_dir=MAMS_DIR):
    """Return (mass, log10 Teff, log10 L/Lsun) of every MAMS model, sorted by mass.

    The MAMS runs used history_interval = 0, so their history holds only the
    first and last steps; the last row is the X_c(H) = 0.35 model."""
    rows = []
    for run in Path(mams_dir).glob('MAMS*Msun'):
        data = np.genfromtxt(run / 'LOGS/history.data', skip_header=5, names=True)
        mass = float(run.name[4:-4].replace('p', '.'))
        rows.append((mass, float(data['log_Teff'][-1]), float(data['log_L'][-1])))
    if not rows:
        raise FileNotFoundError(f'No MAMS*Msun runs in {mams_dir}')
    return np.array(sorted(rows))


def draw_background(ax, log_teff, log_l, bins=240):
    """Gray log-density of background stars; empty bins stay white."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    counts, xedges, yedges = np.histogram2d(log_teff, log_l, bins=bins,
                                            range=[sorted(XLIM), sorted(YLIM)])
    counts = np.ma.masked_equal(counts.T, 0)
    cmap = LinearSegmentedColormap.from_list('background', ['#dddddd', '#4d4d4d'])
    ax.pcolormesh(xedges, yedges, counts, cmap=cmap, norm=LogNorm(vmin=1, vmax=counts.max()),
                  shading='flat', rasterized=True, zorder=0)


def plot_hr(cases_dir=CASES_DIR, background=BACKGROUND_CSV, mams_dir=MAMS_DIR, ax=None):
    """Draw the background and MAMS models (if given) and the tracks; return (figure, axes)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    cases_dir = Path(cases_dir)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 7.0), constrained_layout=True)
    else:
        fig = ax.figure
    if background is not None:
        bg_teff, bg_l, dropped = load_background(background)
        draw_background(ax, bg_teff, bg_l)
        background_legend = ax.legend(handles=[Patch(facecolor='#9a9a9a', label=f'Gaia DR3 stars ({bg_teff.size:,})')],
                                      loc='center left', frameon=True, framealpha=0.92)
        ax.add_artist(background_legend)
        ax.text(3.685, -1.75, 'main sequence', rotation=56, fontsize=15, color='0.25', ha='center', va='center')
        ax.text(3.60, 0.85, 'red giants', fontsize=15, color='0.25', ha='center', va='center')
    for mass, (color, stage) in MASSES.items():
        log_teff, log_l, zams = load_history(cases_dir / f'{mass}M_40R')
        ax.plot(log_teff[zams:], log_l[zams:], color=color, zorder=2)
        for suffix in TARGETS:
            case = cases_dir / f'{mass}M_{suffix}'
            if not case.is_dir():
                continue
            end_teff, end_l, _ = load_history(case)
            ax.plot(end_teff[-1], end_l[-1], marker='o', markersize=10, color=color,
                    markeredgecolor='black', markeredgewidth=1.0, linestyle='none', zorder=4)
    teff_grid = np.linspace(3.4, 4.5, 200)
    for radius in (10, 40):
        ax.plot(teff_grid, 2 * np.log10(radius) + 4 * (teff_grid - np.log10(TEFF_SUN)),
                color='0.45', linestyle='--', linewidth=1.4, zorder=1)
        ax.text(3.49, 2 * np.log10(radius) + 4 * (3.49 - np.log10(TEFF_SUN)) - 0.25, rf'${radius}\,R_\odot$',
                color='0.3', fontsize=15, ha='center', va='top')
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
    ax.set_xlabel(r'$\log_{10}(T_{\rm eff}/{\rm K})$')
    ax.set_ylabel(r'$\log_{10}(L/L_\odot)$')
    handles = [Line2D([], [], color=c, label=rf'${m}\,M_\odot$: {stage}') for m, (c, stage) in MASSES.items()]
    handles.append(Line2D([], [], marker='o', color='white', markeredgecolor='black', markerfacecolor='0.7',
                          markersize=10, linestyle='none', label='where a run stopped'))
    if mams_dir is not None:
        mams = load_mams(mams_dir)
        ax.plot(mams[:, 1], mams[:, 2], color='0.1', linewidth=1.2, zorder=3)
        ax.plot(mams[:, 1], mams[:, 2], marker='D', markersize=6, markerfacecolor='white',
                markeredgecolor='black', markeredgewidth=1.0, linestyle='none', zorder=5)
        ax.annotate(rf'${mams[0, 0]:g}\,M_\odot$', (mams[0, 1], mams[0, 2]), xytext=(10, -4),
                    textcoords='offset points', fontsize=14, ha='left', va='top')
        handles.append(Line2D([], [], color='0.1', linewidth=1.2, marker='D', markersize=6,
                              markerfacecolor='white', markeredgecolor='black',
                              label=rf'{len(mams)} MAMS models, $X_c({{\rm H}})=0.35$'))
    ax.legend(handles=handles, loc='lower left', frameon=True, framealpha=0.92,
              title='MESA runs: stage at the 40-$R_\\odot$ stop', title_fontsize=14)
    return fig, ax


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fetch', help='download the Gaia DR3 background sample')
    f.add_argument('--output', type=Path, default=BACKGROUND_CSV)
    p = sub.add_parser('plot', help='draw the HR diagram')
    p.add_argument('--cases', type=Path, default=CASES_DIR, help='campaign cases directory')
    p.add_argument('--background', type=Path, default=BACKGROUND_CSV, help='Gaia sample CSV')
    p.add_argument('--no-background', action='store_true', help='omit the Gaia background')
    p.add_argument('--mams', type=Path, default=MAMS_DIR, help='directory of MAMS*Msun runs')
    p.add_argument('--no-mams', action='store_true', help='omit the main-sequence (MAMS) models')
    p.add_argument('--figure-dir', type=Path, default=FIGURE_DIR, help='where PNG/PDF are written')
    args = parser.parse_args()
    if args.command == 'fetch':
        path, rows = fetch_gaia_sample(args.output)
        print(f'Saved {rows} rows to {path}')
        return
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.use('Agg')
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig, _ = plot_hr(args.cases, None if args.no_background else args.background,
                         None if args.no_mams else args.mams)
        for ext in ('pdf', 'png'):
            fig.savefig(args.figure_dir / f'hr_diagram_giants.{ext}', bbox_inches='tight')
    plt.close(fig)
    print('Figures:', args.figure_dir / 'hr_diagram_giants.png', args.figure_dir / 'hr_diagram_giants.pdf')


if __name__ == '__main__':
    main()
