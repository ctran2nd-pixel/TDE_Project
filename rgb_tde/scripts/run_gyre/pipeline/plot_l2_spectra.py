#!/usr/bin/env python3
"""Plot the retained giant l=2 tidal-overlap spectra from saved reports.

Dependencies are declared in the repository requirements.txt. Frequencies are
dimensionless angular frequencies, omega = sigma / sqrt(G M_star / R_star**3).
The ordinate s=|Q_normalized|**2/C_2 is an unweighted forcing-norm fraction,
not the energy deposited on a TDE orbit. No smoothing or binning is applied.

Figures (PNG/PDF) go to figures/giant_l2_spectra/ and are named after the
stars shown; plotted rows, caption and provenance go to a fresh --output.
Examples, from the repository root::

    python scripts/run_gyre/pipeline/plot_l2_spectra.py \
      --campaign results/gyre_results/red_giant/raw/campaign_1M10R_8M40R \
      --output results/gyre_results/red_giant/raw/spectra_1M10R_8M40R_NEW
    python scripts/run_gyre/pipeline/plot_l2_spectra.py \
      --batch results/gyre_results/red_giant/raw/batch_5M40R --cases 5M_40R \
      --output results/gyre_results/red_giant/raw/spectra_5M40R_NEW
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

FIGURE_DIR = Path(__file__).resolve().parents[3] / 'figures' / 'giant_l2_spectra'

STYLE = {
    'font.size': 16, 'axes.labelsize': 20, 'xtick.labelsize': 15,
    'ytick.labelsize': 15, 'legend.fontsize': 14, 'legend.title_fontsize': 16,
    'mathtext.fontset': 'stix', 'font.family': 'STIXGeneral',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_spectra(campaign):
    """Load one finest-grid result and a union of disjoint discovery intervals.

    Window ownership uses [lower, upper), with the final upper boundary included.
    This removes duplicated window coverage, not roots sharing native n_pg labels.
    Paths recorded in older reports are resolved within the supplied campaign.
    """
    root = Path(campaign).expanduser().resolve()
    sources = {}

    def read(path):
        path = Path(path)
        sources[str(path.relative_to(root))] = sha256(path)
        return json.loads(path.read_text())

    def run_path(recorded):
        path = Path(recorded)
        if path.is_absolute():
            parts = path.parts
            candidates = [i for i, p in enumerate(parts)
                          if p in ('full_seeds', 'full_discovery', 'full_refinement')]
            if len(candidates) != 1:
                raise ValueError(f'Unrecognized recorded run path: {path}')
            path = Path(*parts[candidates[0]:])
        result = (root / path).resolve()
        if not result.is_relative_to(root):
            raise ValueError('Run path escapes the selected campaign')
        return result

    def manifest(run, expected_digest):
        path = run / 'manifest.json'
        if sha256(path) != expected_digest:
            raise ValueError(f'Manifest changed: {path}')
        value = read(path)
        if value['degrees'] != [2] or value.get('scout_p_isolated') or value['m'] != 0:
            raise ValueError('Expected full-equation nonrotating l=2 data')
        return value

    comparison = read(root / 'full_refinement/1M_10R_l2_peak1_w80/w40_w80_comparison.json')
    right = comparison['right']
    small_run = run_path(right['campaign'])
    small_manifest = manifest(small_run, right['manifest_sha256'])
    if comparison['unmatched_right'] or comparison['unmatched_left']:
        raise ValueError('Comparison has unmatched roots; explicit spectrum assembly required')
    small = []
    for match in comparison['matched']:
        mode = match['right']
        if mode['l'] != 2:
            raise ValueError('Unexpected degree in refined spectrum')
        small.append({'omega': mode['omega'], 'strength_fraction': match['high_order_right']['strength_fraction'],
                      'native_n_pg': mode['n_pg'], 'native_id': mode['id'],
                      'source_window': str(small_run.relative_to(root))})

    plan = read(root / 'full_discovery_plan.json')
    if plan['degree'] != 2 or plan['frequency_units'] != 'NONE':
        raise ValueError('Unexpected discovery degree or frequency units')
    big, intervals, model_hashes = [], [], set()

    def append_window(run, bounds, include_upper):
        report = read(run / 'baseline_report.json')
        m = manifest(run, report['manifest_sha256'])
        model_hashes.add(m['model_sha256'])
        lo, hi = bounds
        intervals.append((lo, hi))
        for mode in report['modes']:
            if mode['l'] != 2 or mode['m'] != 0:
                raise ValueError('Unexpected degree or azimuthal order')
            omega = mode['omega']
            if lo <= omega and (omega < hi or (include_upper and omega <= hi)):
                big.append({'omega': omega, 'strength_fraction': mode['native_strength_fraction'],
                            'native_n_pg': mode['n_pg'], 'native_id': mode['id'],
                            'source_window': str(run.relative_to(root))})

    upper = plan['coverage'][1]
    for task in plan['tasks']:
        append_window(run_path(task['directory']), task['nominal_window'], task['nominal_window'][1] == upper)
    for recorded in plan['included_existing_windows']:
        run = run_path(recorded)
        report = read(run / 'baseline_report.json')
        bounds = report['bounds']
        append_window(run, (bounds['minimum'], bounds['maximum']), bounds['maximum'] == upper)
    intervals.sort()
    if len(model_hashes) != 1 or not np.allclose([intervals[0][0], intervals[-1][1]], plan['coverage'], rtol=0, atol=1e-12):
        raise ValueError('Discovery models or overall interval coverage differ')
    if any(abs(left[1] - right[0]) > 1e-12 for left, right in zip(intervals, intervals[1:])):
        raise ValueError('Discovery ownership intervals overlap or have a gap')

    spectra = [
        {'case': '1M_10R', 'label': r'$1\,M_\odot,\ 10\,R_\odot;\ \ell=2$',
         'method': 'High-order overlaps; narrow search window', 'rows': small,
         'bounds': [small_manifest['frequency']['minimum'], small_manifest['frequency']['maximum']], 'xscale': 'linear'},
        {'case': '8M_40R', 'label': r'$8\,M_\odot,\ 40\,R_\odot;\ \ell=2$',
         'method': 'Native GYRE Q/E proxy; searched band only', 'rows': big,
         'bounds': plan['coverage'], 'xscale': 'log'},
    ]
    counts = read(root / 'l2_mode_count.json')
    cutoff = float(counts['individual_strength_fraction_floor'])
    expected = {m['case']: m for m in counts['models']}
    for spectrum in spectra:
        spectrum['rows'].sort(key=lambda row: row['omega'])
        omega = np.array([row['omega'] for row in spectrum['rows']])
        strength = np.array([row['strength_fraction'] for row in spectrum['rows']])
        if not len(omega) or not np.all(np.isfinite(omega)) or np.any(omega <= 0) or np.any(np.diff(omega) <= 0):
            raise ValueError('Invalid or duplicate frequencies; no roots were silently dropped')
        if not np.all(np.isfinite(strength)) or np.any(strength <= 0):
            raise ValueError('Nonpositive/nonfinite strengths require an explicit log-axis policy')
        selected = int(np.count_nonzero(strength >= cutoff))
        if len(omega) != expected[spectrum['case']]['distinct_roots'] or selected != expected[spectrum['case']]['provisional_candidates']:
            raise ValueError('Spectrum and saved mode-count snapshot disagree')
        spectrum.update(omega=omega, strength=strength, selected=selected)
    provenance = {'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'campaign': str(root),
                  'source_sha256': sources, 'cutoff': cutoff,
                  'frequency': 'dimensionless angular sigma / sqrt(G M_star / R_star^3)',
                  'ordinate': '|Q_normalized|^2/C_2; unweighted, not tidal energy',
                  'transformations': 'frequency ownership deduplication; sorted discrete points; no smoothing/binning',
                  'log_axis_exclusions': 0, 'accepted': False,
                  'limitation': 'Finite bands; two different overlap evaluation methods; no complete or perTDE-energy-converged catalogue.'}
    return spectra, provenance


def plot_spectra(spectra, cutoff=1e-6):
    """Return a two-panel figure; neither global style nor source data is changed."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, NullLocator, ScalarFormatter, MaxNLocator

    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('The plotted cutoff must be finite and positive')
    exponent = int(np.floor(np.log10(cutoff)))
    coefficient = cutoff / 10. ** exponent
    cutoff_text = (rf'10^{{{exponent}}}' if coefficient == 1 else
                   rf'{coefficient:g}\times10^{{{exponent}}}')
    floor = 10. ** np.floor(np.log10(min(float(np.min(s['strength'])) for s in spectra)))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(10.5, 9.5), sharey=True, constrained_layout=True)
        for i, (ax, spectrum) in enumerate(zip(axes, spectra)):
            omega, strength = spectrum['omega'], spectrum['strength']
            selected = strength >= cutoff
            size = 27 if len(omega) < 200 else 11
            ax.scatter(omega[~selected], strength[~selected], s=size, marker='x',
                       color='#8C8C8C', linewidths=0.8, zorder=2)
            ax.scatter(omega[selected], strength[selected], s=size, marker='o',
                       color='#0072B2', edgecolors='none', zorder=3)
            ax.axhline(cutoff, color='#333333', linestyle='--', linewidth=1.8, zorder=1)
            ax.set(xscale=spectrum['xscale'], yscale='log', xlim=spectrum['bounds'], ylim=(floor, 3.0),
                   xlabel=r'Frequency, $\hat\omega=\sigma/\sqrt{GM_\star/R_\star^3}$',
                   ylabel=r'Overlap strength, $s_n=|Q_{2n}|^2/C_2$')
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
            ax.yaxis.set_minor_locator(NullLocator())
            if spectrum['xscale'] == 'log':
                ax.set_xticks([1, 2, 5, 10, 20, 40, 80])
                ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.xaxis.set_minor_locator(NullLocator())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(5))
                ax.ticklabel_format(axis='x', useOffset=False)
            ax.grid(axis='y', color='0.85', linewidth=0.6)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            handles = [Line2D([], [], color='#0072B2', marker='o', linestyle='none', markersize=6,
                              label=f'Above cutoff: {spectrum["selected"]:,}'),
                       Line2D([], [], color='#8C8C8C', marker='x', linestyle='none', markersize=6,
                              label=f'Below cutoff: {len(omega)-spectrum["selected"]:,}'),
                       Line2D([], [], color='#333333', linestyle='--', linewidth=1.8,
                              label=rf'$s_{{\rm cut}}={cutoff_text}$')]
            ax.legend(handles=handles, title=spectrum['label'], loc='upper left',
                      bbox_to_anchor=(1.015, 1), borderaxespad=0, frameon=True,
                      framealpha=0.95, edgecolor='0.88')
            ax.text(0.018, 0.96, f'({chr(97+i)})', transform=ax.transAxes, va='top', fontsize=17)
            ax.text(1.025, 0.56, spectrum['method'].replace('; ', ';\n'),
                    transform=ax.transAxes, va='top', fontsize=14)
    return fig, axes


def export_spectra(spectra, provenance, output, figure_dir=None):
    """Export the exact plotted rows and source hashes to a fresh directory.

    PNG/PDF go to `figure_dir` (default: `output`)."""
    import matplotlib.pyplot as plt
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    figure_dir = output if figure_dir is None else Path(figure_dir).expanduser().resolve()
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plot_spectra(spectra, provenance['cutoff'])
    stem = figure_stem(spectra)
    with plt.rc_context(STYLE):
        for extension in ('png', 'pdf'):
            fig.savefig(figure_dir / f'{stem}.{extension}', dpi=300)
    plt.close(fig)
    provenance = dict(provenance, figures=[str(figure_dir / f'{stem}.{ext}') for ext in ('png', 'pdf')])
    for spectrum in spectra:
        with (output / f'{spectrum["case"]}_l2_spectrum.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(spectrum['rows'][0]))
            writer.writeheader(); writer.writerows(spectrum['rows'])
    record = dict(provenance, script_sha256=sha256(__file__), numpy_version=np.__version__,
                  matplotlib_version=matplotlib.__version__,
                  spectra=[{'case': s['case'], 'bounds': s['bounds'], 'xscale': s['xscale'],
                            'method': s['method'], 'modes': len(s['rows']), 'above_cutoff': s['selected'],
                            'unweighted_fraction_sum': float(s['strength'].sum())} for s in spectra])
    (output / 'provenance.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    (output / 'caption.txt').write_text(
        'Discrete l=2 tidal-overlap spectra for the nominal 1-Msun/10-Rsun and 8-Msun/40-Rsun models. '
        'The ordinate is s=|Q_normalized|^2/C_2, not tidal energy. Blue circles meet s>=1e-6; '
        'gray crosses lie below it. All 99 and 4939 distinct modes in the assembled windows are shown. '
        'The upper panel uses finest-grid high-order overlap reconstruction and a narrow linear frequency axis; '
        'the lower panel uses native GYRE Q/E proxies over 1<=omega<=80 on a logarithmic frequency axis. '
        'Repeated refinements and overlapping window coverage are excluded. No smoothing, binning or zero replacement is used. '
        'Unsearched frequencies and final perTDE tidal-energy convergence remain unresolved. The slight excess of the lower '
        'unweighted fraction sum above unity is numerical uncertainty, not a completeness certificate.\n')
    return output



def load_batch_spectra(batch_directory, cases=None):
    """Capture verified completed reports and the accompanying local-state snapshot.

    Ownership is by saved frequency interval, never by native radial order.
    Each report and its inputs are rehashed after the single status read so
    windows finishing later cannot silently enter this figure. `cases` limits
    the figure to the named stars (default: every star in the batch).
    """
    import importlib.util
    import sys
    here=Path(__file__).resolve().parent
    if str(here) not in sys.path: sys.path.insert(0,str(here))
    import full_l2_batch as full
    root=Path(batch_directory).expanduser().resolve()
    snapshot=full.status(root,cases)
    batch=full.load_batch(root); plan=json.loads((root/'plan.json').read_text())
    sources={}
    def record(path):
        path=Path(path); sources[str(path.relative_to(root))]=sha256(path)
    for path in (root/'batch.json',root/'batch.sha256',root/'plan.json'):
        record(path)
    for rel in batch['runner_sha256']: record(root/rel)
    spectra=[]
    for label,group in batch['groups'].items():
        if cases is not None and label not in cases: continue
        by_id={w['window_id']:w for w in plan['windows'][label]}
        statuses={w['window_id']:w for w in snapshot['groups'][label]['windows']}
        rows=[]; coverage=[]; report_count=0; source_count=0
        for item in group['items']:
            w=by_id[item['window_id']]; state=statuses[item['window_id']]
            if state.get('report_error'): raise ValueError(f"Report error in {label}/{item['window_id']}: {state['report_error']}")
            ready=state['owned_root_count'] is not None
            category=('empty' if ready and state['state']=='empty_unvalidated' else 'finished' if ready else
                      'failed' if state['state'] in ('failed','failed_to_run') else
                      'running' if state['state'] in ('running','finished_unvalidated','empty_unvalidated') else 'pending')
            coverage.append({'window_id':item['window_id'],'lower':w['ownership_min'], 'upper':w['ownership_max'],
                             'local_state':state['state'],'display_state':category})
            if not ready: continue
            window=full.item_directory(root,item['campaign']); case=window/'tasks'/item['task']; path=case/'window_report.json'
            expected=(case/'window_report.sha256').read_text().strip()
            report_bytes=path.read_bytes()
            if hashlib.sha256(report_bytes).hexdigest()!=expected: raise ValueError(f'Window report changed: {path}')
            report=json.loads(report_bytes); status_path=case/'status.json'; raw_status=status_path.read_bytes(); task_status=json.loads(raw_status)
            if report.get('accepted') is not False or report.get('manifest_sha256')!=item['manifest_sha256']:
                raise ValueError('Report provenance mismatch')
            if task_status.get('exit_code')!=0 or task_status.get('state') not in ('finished_unvalidated','empty_unvalidated'):
                raise ValueError('Completed status changed during capture')
            for field,filename in (('log_sha256','gyre.log'),('summary_sha256','summary.h5')):
                if field in task_status:
                    f=case/filename
                    if sha256(f)!=task_status[field]: raise ValueError(f'Input changed: {f}')
                    record(f)
            for f in (path,case/'window_report.sha256',status_path,window/'manifest.json'): record(f)
            source_count+=len(report.get('modes',[])); report_count+=1; owned=[]
            for mode in report.get('modes',[]):
                x=mode['omega']
                if w['ownership_min']<=x and (x<w['ownership_max'] or (w['ownership_max_inclusive'] and x<=w['ownership_max'])):
                    owned.append({'omega':x,'strength_fraction':mode['native_strength_fraction'],
                                  'native_n_pg':mode['n_pg'],'native_id':mode['id'],
                                  'root_quality_flag':mode['root_quality_flag'],'chi':mode['chi'],
                                  'n_iter':mode['n_iter'],'source_window':item['window_id']})
            if len(owned)!=state['owned_root_count']: raise ValueError('Window ownership changed during capture')
            rows.extend(owned)
        rows.sort(key=lambda r:r['omega'])
        if not rows: raise ValueError(f'No completed owned roots for {label}')
        omega=np.array([r['omega'] for r in rows],float); strength=np.array([r['strength_fraction'] for r in rows],float)
        mask=np.isfinite(omega)&np.isfinite(strength)&(omega>0)&(strength>0)
        if not np.any(mask): raise ValueError(f'No log-compatible roots for {label}')
        for row,show in zip(rows,mask): row['plotted']=bool(show)
        finished=[(c['lower'],c['upper']) for c in coverage if c['display_state'] in ('finished','empty')]
        xbounds=[min(a for a,b in finished),max(b for a,b in finished)]
        spectra.append({'case':label,'rows':rows,'omega':omega,'strength':strength,'plot_mask':mask,'coverage':coverage,
                        'bounds':xbounds,'source_roots_in_padded_windows':source_count,'report_count':report_count,
                        'excluded':int((~mask).sum()),'selected':int(np.count_nonzero(mask&(strength>=1e-6))),
                        'flagged':sum(bool(r['root_quality_flag']) for r in rows)})
    provenance={'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'batch':str(root),'source_sha256':sources,
                'status_snapshot':snapshot,'cutoff':1e-6,'accepted':False,
                'frequency':'dimensionless angular sigma / sqrt(G M_star / R_star^3)',
                'ordinate':'native 4*pi*|Q|^2/(E*C2); source-grid C2 proxy, not tidal energy',
                'ownership':'half-open disjoint frequency windows, last upper endpoint inclusive; no radial-order deduplication',
                'limitation':'Incomplete finite-band baseline, unresolved root/order warnings and numerical convergence; local states can lag Slurm failures.'}
    return spectra,provenance


def plot_batch_spectra(spectra,cutoff=1e-6):
    """One zoomed spectrum per star with a full-band local-coverage strip and shared y range."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import LogLocator,NullLocator,MaxNLocator,ScalarFormatter
    valid=np.concatenate([s['strength'][s['plot_mask']] for s in spectra])
    ymin=10.**np.floor(np.log10(valid.min())); ymax=10.**np.ceil(np.log10(max(valid.max(),cutoff*10)))
    n=len(spectra)
    with plt.rc_context(STYLE):
        fig=plt.figure(figsize=(12,5.6*n),constrained_layout=True)
        grid=fig.add_gridspec(2*n,1,height_ratios=[.24,1]*n,hspace=.07)
        for i,s in enumerate(spectra):
            strip=fig.add_subplot(grid[2*i]); ax=fig.add_subplot(grid[2*i+1])
            for c in s['coverage']:
                color={'finished':'#0072B2','running':'#E69F00','pending':'#D0D0D0','failed':'#D62728','empty':'#A47BB4'}[c['display_state']]
                strip.axvspan(c['lower'],c['upper'],color=color,linewidth=0)
            strip.set_xscale('log');strip.set_xlim(1,80);strip.set_ylim(0,1);strip.set_yticks([])
            strip.set_xticks([1,2,5,10,20,40,80]);strip.xaxis.set_major_formatter(ScalarFormatter());strip.xaxis.set_minor_locator(NullLocator())
            strip.tick_params(axis='x',labelsize=13,pad=1)
            strip.set_ylabel('Band',fontsize=14,labelpad=4)
            if i==0:
                strip.legend(handles=[Patch(facecolor=color,label=label) for color,label in
                    [('#0072B2','Reported'),('#E69F00','Running / report pending'),('#D0D0D0','Pending'),('#D62728','Failed'),('#A47BB4','Empty search')]],
                    loc='lower left',bbox_to_anchor=(0,1.02),ncol=5,fontsize=12,frameon=False,columnspacing=1.1,handlelength=1.1)
            x,y,mask=s['omega'],s['strength'],s['plot_mask']
            flags=np.array([bool(r['root_quality_flag']) for r in s['rows']])
            weak=mask&(y<cutoff)&~flags; strong=mask&(y>=cutoff)&~flags; flagged=mask&flags
            for c in s['coverage']:
                if c['display_state'] not in ('finished','empty'):
                    shade='#F6DADA' if c['display_state']=='failed' else '#EDEDED'
                    ax.axvspan(c['lower'],c['upper'],color=shade,alpha=.6,linewidth=0,zorder=0)
            ax.scatter(x[weak],y[weak],s=9,color='#999999',marker='.',linewidths=0,zorder=2)
            ax.scatter(x[strong],y[strong],s=9,color='#0072B2',marker='o',linewidths=0,zorder=3)
            if np.any(flagged): ax.scatter(x[flagged],y[flagged],s=48,color='#D62728',marker='x',linewidths=1.8,zorder=5)
            ax.axhline(cutoff,color='#333333',linestyle='--',linewidth=1.5)
            ax.set_yscale('log');ax.set_ylim(ymin,ymax); ax.set_xlim(*s['bounds'])
            ax.yaxis.set_major_locator(LogLocator(base=10,numticks=7));ax.yaxis.set_minor_locator(NullLocator())
            if s['bounds'][1]>10*s['bounds'][0]:
                ticks=[t for t in (1,2,5,10,20,40,80) if s['bounds'][0]<=t<=s['bounds'][1]]
                ax.set_xscale('log');ax.set_xticks(ticks);ax.xaxis.set_major_formatter(ScalarFormatter());ax.xaxis.set_minor_locator(NullLocator())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(6));ax.ticklabel_format(axis='x',useOffset=False)
            ax.grid(axis='y',color='0.88',linewidth=.6)
            ax.set_xlabel(r'Frequency, $\hat\omega=\sigma/\sqrt{GM_\star/R_\star^3}$')
            ax.set_ylabel(r'$s_n=|Q_{2n}|^2/C_2$')
            mass,radius=(part[:-1] for part in s['case'].split('_'))
            ax.text(.98,.97,rf'${mass}\,M_\odot,\ {radius}\,R_\odot;\ \ell=2$'+'\n'+
                    f'{len(s["rows"]):,} roots; {s["report_count"]}/{len(s["coverage"])} windows reported',
                    transform=ax.transAxes,ha='right',va='top',fontsize=15,
                    bbox={'facecolor':'white','edgecolor':'none','alpha':.85})
            if i==0:
                handles=[Line2D([],[],color='#0072B2',marker='o',linestyle='',markersize=6,label=r'$s\geq10^{-6}$'),
                         Line2D([],[],color='#999999',marker='.',linestyle='',markersize=7,label=r'$s<10^{-6}$'),
                         Line2D([],[],color='#D62728',marker='x',linestyle='',markersize=7,label='Root diagnostic flag')]
                ax.legend(handles=handles,fontsize=13,loc='lower left',framealpha=.9)
        fig.text(.52,.995,'',ha='center')
    return fig


def figure_stem(spectra, partial=False):
    """File stem naming the stars shown, e.g. l2_spectra_1M10R_8M40R."""
    return 'l2_spectra_'+'_'.join(s['case'].replace('_','') for s in spectra)+('_partial' if partial else '')


def export_batch_spectra(spectra,provenance,output,figure_dir=None):
    """Write data/provenance to a fresh `output`; PNG/PDF go to `figure_dir` (default `output`)."""
    import matplotlib.pyplot as plt
    import shutil
    output=Path(output).expanduser().resolve();output.mkdir(parents=True,exist_ok=False)
    figure_dir=output if figure_dir is None else Path(figure_dir).expanduser().resolve()
    figure_dir.mkdir(parents=True,exist_ok=True)
    source_dir=output/'source_snapshot';source_dir.mkdir()
    for name in ('plot_l2_spectra.py','full_l2_batch.py','mode_campaign.py','gyre_pipeline.py'):
        shutil.copy2(Path(__file__).resolve().parent/name,source_dir/name)
    source_snapshot={p.name:sha256(p) for p in source_dir.iterdir()}
    fig=plot_batch_spectra(spectra,provenance['cutoff'])
    complete=all(s['report_count']==len(s['coverage']) for s in spectra)
    stem=figure_stem(spectra,partial=not complete)
    with plt.rc_context(STYLE):
        for ext in ('png','pdf'):fig.savefig(figure_dir/f'{stem}.{ext}',dpi=300)
    plt.close(fig)
    provenance=dict(provenance,figures=[str(figure_dir/f'{stem}.{ext}') for ext in ('png','pdf')])
    for spectrum in spectra:
        with (output/f'{spectrum["case"]}_l2_spectrum.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(spectrum['rows'][0]));writer.writeheader();writer.writerows(spectrum['rows'])
    verification={'accepted':False,'cases':{s['case']:{'owned_roots':len(s['rows']),'plotted':int(s['plot_mask'].sum()),
        'nonfinite_or_nonpositive_log_exclusions':s['excluded'],'above_reference':s['selected'],'root_quality_flags':s['flagged'],
        'reported_windows':s['report_count'],'raw_roots_in_padded_reports':s['source_roots_in_padded_windows'],
        'x_display_bounds':s['bounds']} for s in spectra},'warning':'Local-state snapshot; raw order warnings and convergence remain unresolved.'}
    (output/'verification.json').write_text(json.dumps(verification,indent=2,allow_nan=False)+'\n')
    provenance=dict(provenance,script_sha256=sha256(__file__),source_snapshot_sha256=source_snapshot,numpy_version=np.__version__,matplotlib_version=matplotlib.__version__,verification=verification)
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2,allow_nan=False)+'\n')
    (output/'caption.txt').write_text(('Full-equation' if complete else 'Partial full-equation')+' nonrotating l=2 overlap spectra for '+', '.join(s['case'] for s in spectra)+'. '
       + 'Reported windows: ' + ', '.join(f"{s['case']} {s['report_count']}/{len(s['coverage'])}" for s in spectra) + '. '
       + 'Frequency is sigma/sqrt(GM/R^3); s=4pi|Q_native|^2/(E C2) uses the source-grid C2 estimate and is not tidal energy. '
       'Each dot is a retained raw root in the half-open ownership intervals; no radial-order deduplication, smoothing, or binning. '
       'Gray dots fall below 1e-6, blue dots meet it, and red crosses mark root-quality flags. '
       'The thin strips show the full planned band 1–80: blue locally finished and reported, orange running or awaiting report, '
       'gray pending, red failed, purple completed with no roots; scheduler failures may not appear immediately. '
       'Zoom panels span the reported ownership intervals and may include gaps. '
       'Incomplete frequency coverage, native-order warnings, single-pass resolution, and stellar model convergence remain unresolved.\n')
    return output

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--campaign', type=Path)
    source.add_argument('--batch', type=Path)
    parser.add_argument('--output', required=True, type=Path,
                        help='fresh directory for plotted data, caption and provenance')
    parser.add_argument('--figure-dir', type=Path, default=FIGURE_DIR,
                        help=f'where PNG/PDF are written (default: {FIGURE_DIR})')
    parser.add_argument('--cases', nargs='+', help='batch mode only: stars to plot, e.g. 5M_40R')
    args = parser.parse_args()
    matplotlib.use('Agg')
    if args.batch:
        spectra, provenance = load_batch_spectra(args.batch, args.cases)
        output = export_batch_spectra(spectra, provenance, args.output, args.figure_dir)
    else:
        if args.cases: parser.error('--cases applies to --batch only')
        spectra, provenance = load_spectra(args.campaign)
        output = export_spectra(spectra, provenance, args.output, args.figure_dir)
    print(json.dumps({'output': str(output), 'modes': [len(s['rows']) for s in spectra],
                      'above_cutoff': [s['selected'] for s in spectra], 'accepted': False}))


if __name__ == '__main__':
    main()
