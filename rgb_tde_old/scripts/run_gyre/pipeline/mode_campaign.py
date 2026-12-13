#!/usr/bin/env python3
"""Prepare finite-band GYRE mode-search and convergence jobs.

The caller must supply the frequency interval in dimensionless angular units
omega/sqrt(G M/R**3). For an exploratory pilot, e.g.::

    python scripts/run_gyre/pipeline/mode_campaign.py prepare \
      --model mesa/red_giant/models/8M_40R/8M_40R.mesa \
      --eos mesa/red_giant/models/8M_40R/pulse_extras.dat \
      --output results/gyre_results/red_giant/raw/NEW_PILOT \
      --gyre-executable "$GYRE_DIR/bin/gyre" --sdk-root "$MESASDK_ROOT" \
      --freq-min 30 --freq-max 40 --degrees 0 2 8 --n-freq 3000
    python scripts/run_gyre/pipeline/mode_campaign.py submit results/gyre_results/red_giant/raw/NEW_PILOT

A prepared interval is exploratory, not a completeness guarantee. Three
independent jobs per degree compare the scan and spatial resolution; no n_pg
filter is imposed. Every mode is adiabatic, nonrotating and m=0. For the same
nonrotating l the radial eigenfunctions are m-degenerate. GYRE native Q and E
can later be normalized as Q*sqrt(4*pi/E); no selection threshold is assumed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def helpers():
    local = Path(__file__).resolve().parent / 'gyre_pipeline.py'
    return load_module(local, 'mode_campaign_gyre_helpers')


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def render_input(degree, freq_min, freq_max, n_freq, weights, summary_only=False, scout=False,
                 diff_scheme='COLLOC_GL4', matrix_type='BAND', model_filename='../../frozen/input_model.mesa',
                 dx_min=None):
    """GYRE 7.2 full equations by default; p-isolated scout is explicitly labeled."""
    if degree < 0 or not (0 < freq_min < freq_max) or n_freq < 2:
        raise ValueError('Require l >= 0, 0 < frequency_min < frequency_max, and n_freq >= 2')
    if not all(math.isfinite(x) and x > 0 for x in (freq_min, freq_max, *weights)):
        raise ValueError('Frequencies and grid weights must be finite and positive')
    if diff_scheme not in ('COLLOC_GL4','COLLOC_GL6') or matrix_type not in ('BAND','BLOCK'):
        raise ValueError('Require COLLOC_GL4 or COLLOC_GL6 and BAND or BLOCK matrix')
    if any(c in model_filename for c in ("'", '\n', '\r')):
        raise ValueError('Unsafe model filename')
    if dx_min is not None and (not math.isfinite(dx_min) or dx_min <= 0):
        raise ValueError('dx_min must be finite and positive, or None for the GYRE default')
    # Omit the line for None so historical inlists are reproduced byte for byte.
    grid_floor = '' if dx_min is None else f'  dx_min = {dx_min:.17g}\n'
    pi = 0 if scout else 1
    detail = '' if summary_only else """  detail_template = 'detail.id%id.l%l.n%n.h5'
  detail_item_list = 'id,n,l,m,n_pg,n_p,n_g,omega,x,xi_r,xi_h,c_1,As,V_2,Gamma_1,rho,M_r,P,eul_P,lag_P,eul_Phi,deul_Phi,eul_rho'
"""
    return f"""&constants
/
&model
  model_type = 'EVOL'
  file = '{model_filename}'
  file_format = 'MESA'
/
&mode
  l = {degree}
  m = 0
/
&osc
  outer_bound = 'VACUUM'
  variables_set = 'GYRE'
  alpha_pi = {pi}.0
  alpha_gam = 1.0
  alpha_grv = 1.0
/
&rot
/
&num
  diff_scheme = '{diff_scheme}'
  matrix_type = '{matrix_type}'
/
&scan
  grid_type = 'LINEAR'
  freq_min = {freq_min:.17g}
  freq_max = {freq_max:.17g}
  freq_units = 'NONE'
  n_freq = {n_freq}
/
&scan
  grid_type = 'INVERSE'
  freq_min = {freq_min:.17g}
  freq_max = {freq_max:.17g}
  freq_units = 'NONE'
  n_freq = {n_freq}
/
&grid
  w_osc = {weights[0]:.17g}
  w_exp = {weights[1]:.17g}
  w_ctr = {weights[2]:.17g}
{grid_floor}/
&ad_output
  summary_file = 'summary.h5'
  summary_item_list = 'id,n,l,m,n_pg,n_p,n_g,omega,omega_int,freq,E_norm,E,Q,M_star,R_star'
{detail}  freq_units = 'NONE'
/
&nad_output
/
"""


def prepare(output, model, eos, gyre_executable, sdk_root, python, freq_min, freq_max,
            degrees, n_freq=3000, partition='typhon', cpus=8, memory='32G',
            walltime='24:00:00', summary_only=False, scout=False,
            weights=(10.,2.,10.), diff_scheme='COLLOC_GL4', matrix_type='BAND', baseline_only=False,
            dx_min=None):
    """Freeze one input model and the independent scan/grid refinement cases."""
    h = helpers()
    output, model, eos, exe, sdk, python = (Path(x).expanduser().resolve() for x in
        (output, model, eos, gyre_executable, sdk_root, python))
    if not degrees or len(degrees) != len(set(degrees)) or any(not 0 <= ell <= 8 for ell in degrees):
        raise ValueError('degrees must be unique integers in 0..8')
    if cpus < 1 or n_freq < 2 or not partition or not memory or not walltime:
        raise ValueError('Invalid Slurm resources or scan resolution')
    h.validate_model_file(model)
    if not eos.is_file(): raise FileNotFoundError(eos)
    rg = load_module(ROOT/'scripts/redgiant_runs/pipeline/redgiant_runs.py', 'mode_campaign_pairing')
    points = rg.verify_paired_eos(model, eos)
    for path in (exe, sdk/'bin/mesasdk_init.sh', python):
        if not path.is_file(): raise FileNotFoundError(path)
    if not os.access(exe, os.X_OK) or not os.access(python, os.X_OK):
        raise ValueError('GYRE and Python executables must be executable')
    gyre_dir = exe.parent.parent
    libraries = [gyre_dir/'lib/libgyre.so', gyre_dir/'lib/libforum.so']
    for path in libraries:
        if not path.is_file(): raise FileNotFoundError(path)
    # Validate before creating an output directory.
    for ell in degrees:
        render_input(ell, freq_min, freq_max, n_freq, weights, summary_only, scout, diff_scheme, matrix_type,
                     dx_min=dx_min)
    output.mkdir(parents=True, exist_ok=False)
    frozen = output/'frozen'; frozen.mkdir()
    (frozen/'lib').mkdir()
    for src, dst in [(model, frozen/'input_model.mesa'), (eos, frozen/'pulse_extras.dat'),
                     (exe, frozen/'gyre'), (Path(__file__).resolve(), frozen/'mode_campaign.py'),
                     (Path(__file__).resolve().parent/'gyre_pipeline.py', frozen/'gyre_pipeline.py')]:
        shutil.copy2(src, dst)
    for lib in libraries: shutil.copy2(lib, frozen/'lib'/lib.name)
    frozen_hash = {str(p.relative_to(output)): h.file_sha256(p) for p in frozen.rglob('*') if p.is_file()}
    tasks = {}
    for ell in degrees:
        passes = [('baseline', n_freq, weights)]
        if not baseline_only:
            passes.extend([('dense_scan', 2*n_freq, weights),
                           ('dense_grid', 2*n_freq, tuple(2*x for x in weights))])
        for pass_name, samples, grid_weights in passes:
            name = f'l{ell}_{pass_name}'
            case = output/'tasks'/name; case.mkdir(parents=True)
            inlist = case/'gyre.in'
            inlist.write_text(render_input(ell, freq_min, freq_max, samples, grid_weights, summary_only, scout,
                                           diff_scheme, matrix_type, dx_min=dx_min))
            tasks[name] = {'degree': ell, 'pass': pass_name, 'directory': str(case),
                           'n_freq': samples, 'weights': grid_weights, 'inlist_sha256': h.file_sha256(inlist)}
    manifest = {'created_utc': utc(), 'purpose': 'exploratory finite-band convergence pilot; not a complete tidal catalogue',
        'model_source': str(model), 'model_sha256': h.file_sha256(model), 'eos_source': str(eos),
        'eos_sha256': h.file_sha256(eos), 'paired_points': points, 'output': str(output),
        'gyre_executable_source': str(exe), 'gyre_directory': str(gyre_dir), 'sdk_root': str(sdk),
        'python': str(python), 'python_version': sys.version, 'expected_gyre_version': '7.2.1',
        'frequency': {'minimum': freq_min, 'maximum': freq_max, 'units': 'NONE', 'grids': ['LINEAR','INVERSE']},
        'degrees': degrees, 'm': 0, 'diff_scheme':diff_scheme, 'matrix_type':matrix_type, 'scout_p_isolated': scout, 'summary_only': summary_only, 'baseline_only':baseline_only,
        'dx_min': dx_min,
        'effective_dx_min': math.sqrt(sys.float_info.epsilon) if dx_min is None else dx_min,
        'dx_min_source': 'GYRE 7.2.1 double-precision default sqrt(epsilon)' if dx_min is None else 'explicit inlist',
        'run_environment': {'GFORTRAN_UNBUFFERED_PRECONNECTED': 'y'},
        'acceptance': {'frequency_relative': 1e-5, 'frequency_local_gap_fraction': 0.01,
                       'eigenfunction_L2': 1e-3, 'root_chi_provisional': 1e-8, 'root_n_iter_max': 20},
        'slurm': {'partition': partition, 'cpus': cpus, 'memory': memory, 'walltime': walltime},
        'frozen_sha256': frozen_hash, 'tasks': tasks}
    write_json(output/'manifest.json', manifest)
    return manifest


def gyre_log_has_closed_empty_search(path, degree):
    """Recognize one closed, expected-degree zero-root GYRE table."""
    text=Path(path).read_text(errors='replace')
    degrees=re.findall(r'(?m)^\s*l\s*:\s*(\d+)\s*$',text)
    azimuthal=re.findall(r'(?m)^\s*m\s*:\s*([+-]?\d+)\s*$',text)
    if degrees!=[str(degree)] or azimuthal!=['0']: return False
    if len(re.findall(r'(?m)^Root Solving\s*$',text))!=1: return False
    sections=re.findall(r'(?ms)^Root Solving\s*\n(.*?)^\s*Time elapsed\s*:',text)
    if len(sections)!=1: return False
    # A malformed numeric root line must not be mistaken for an empty search.
    return re.search(r'(?m)^\s*\d+\s+[+-]?\d+\s+[+-]?\d+\b',sections[0]) is None


def run_task(output, name):
    """Run one immutable task. Finished means process output exists, not convergence."""
    h = helpers(); output = Path(output).resolve()
    manifest = json.loads((output/'manifest.json').read_text()); task = manifest['tasks'][name]
    case = Path(task['directory']); status_file = case/'status.json'
    if status_file.exists(): raise FileExistsError(status_file)
    for relative, digest in manifest['frozen_sha256'].items():
        if h.file_sha256(output/relative) != digest: raise ValueError(f'Frozen input changed: {relative}')
    if h.file_sha256(case/'gyre.in') != task['inlist_sha256']: raise ValueError('gyre.in changed')
    status = {'state':'running', 'started_utc':utc(), 'job_id':os.environ.get('SLURM_JOB_ID'),
              'hostname':os.uname().nodename, 'task':name}
    write_json(status_file, status)
    env = os.environ.copy()
    env.update(MESASDK_ROOT=manifest['sdk_root'], GYRE_DIR=manifest['gyre_directory'],
               MODE_CAMPAIGN_EXE=str(output/'frozen/gyre'), MODE_CAMPAIGN_LIB=str(output/'frozen/lib'),
               OMP_NUM_THREADS=str(manifest['slurm']['cpus']), OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    env.update(manifest.get('run_environment', {'GFORTRAN_UNBUFFERED_PRECONNECTED': 'y'}))
    try:
        with (case/'gyre.log').open('x') as log:
            run = subprocess.run(['bash','-c', 'source "$MESASDK_ROOT/bin/mesasdk_init.sh" && export LD_LIBRARY_PATH="$MODE_CAMPAIGN_LIB:${LD_LIBRARY_PATH:-}" && exec "$MODE_CAMPAIGN_EXE" gyre.in'], cwd=case, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        status['exit_code'] = run.returncode
        version = h._extract_gyre_version(case/'gyre.log')
        status['gyre_version'] = version
        if run.returncode: raise RuntimeError(f'GYRE exited with status {run.returncode}')
        if not version or not version.startswith(manifest['expected_gyre_version']):
            raise ValueError(f'Unexpected GYRE version: {version}')
        if not (case/'summary.h5').is_file():
            details=list(case.glob('detail.id*.l*.n*.h5'))
            if not details and gyre_log_has_closed_empty_search(case/'gyre.log',task['degree']):
                status.update(state='empty_unvalidated',mode_count=0,detail_count=0,
                              log_sha256=h.file_sha256(case/'gyre.log'),
                              warning='No roots were found; expand or refine before drawing conclusions.')
                status['finished_utc']=utc(); write_json(status_file,status); return status
            raise ValueError('GYRE produced no summary and did not establish a closed empty search')
        summary = h.load_summary(case/'summary.h5')
        required = ('id','l','m','n_pg','n_p','n_g','omega','E','Q')
        missing = [key for key in required if key not in summary]
        if missing: raise ValueError(f'Summary missing {missing}')
        count = len(summary['l']); details = list(case.glob('detail.id*.l*.n*.h5'))
        if count < 1: raise ValueError('No modes in summary')
        if not manifest['summary_only'] and len(details) != count:
            raise ValueError(f'{count} modes but {len(details)} detail files')
        status.update(state='finished_unvalidated', mode_count=count, detail_count=len(details),
                      summary_sha256=h.file_sha256(case/'summary.h5'),
                      log_sha256=h.file_sha256(case/'gyre.log'),
                      detail_sha256={p.name:h.file_sha256(p) for p in sorted(details)})
    except Exception as exc:
        status.update(state='failed', error=str(exc))
    status['finished_utc'] = utc(); write_json(status_file, status)
    return status


def submit(output, tasks=None):
    output = Path(output).resolve(); manifest = json.loads((output/'manifest.json').read_text())
    if tasks is not None and (len(set(tasks))!=len(tasks) or any(name not in manifest['tasks'] for name in tasks)):
        raise ValueError('Task selection contains duplicates or unknown names')
    selected=set(tasks) if tasks is not None else set(manifest['tasks'])
    for name, task in manifest['tasks'].items():
        if name not in selected: continue
        case = Path(task['directory']); marker = case/'submission.json'
        if marker.exists():
            record = json.loads(marker.read_text())
            if record.get('state') == 'submitted':
                print(name, 'already submitted', record.get('sbatch_output'), flush=True); continue
            raise RuntimeError(f'Prior submission uncertain: {marker}')
        with marker.open('x') as f: json.dump({'state':'submitting', 'time_utc':utc()}, f)
        s = manifest['slurm']
        command=['sbatch','--parsable','--job-name=gyre_'+name,'--partition='+s['partition'],
                 '--ntasks=1','--cpus-per-task='+str(s['cpus']),'--mem='+s['memory'],
                 '--time='+s['walltime'],'--output='+str(case/'slurm-%j.out'),
                 '--error='+str(case/'slurm-%j.err'),
                 '--wrap='+shlex.join([manifest['python'],str(output/'frozen/mode_campaign.py'),'run-task',str(output),name])]
        try:
            result=subprocess.run(command, capture_output=True, text=True, check=True)
            record={'state':'submitted','time_utc':utc(),'sbatch_output':result.stdout.strip(),'command':command}
        except (OSError,subprocess.CalledProcessError) as exc:
            write_json(marker,{'state':'submission_failed_or_unknown','time_utc':utc(),'error':str(exc),'command':command})
            raise RuntimeError(f'{name}: investigate uncertain submission before retry') from exc
        write_json(marker,record); print(name,record['sbatch_output'],flush=True)


def inspect(output):
    output=Path(output).resolve(); manifest=json.loads((output/'manifest.json').read_text()); result={}
    for name, task in manifest['tasks'].items():
        case=Path(task['directory']); status=case/'status.json'; submission=case/'submission.json'
        result[name]={'status':json.loads(status.read_text()) if status.exists() else {'state':'not_started'},
                      'submission':json.loads(submission.read_text()) if submission.exists() else None}
    return result


def prepare_scouts(output, catalog, gyre_executable, sdk_root, python,
                   freq_min=0.1, freq_max=80., n_freq=2000, degrees=(2,),
                   weights=(10.,2.,10.), diff_scheme='COLLOC_GL4', partition='typhon',
                   cpus=8, memory='16G', walltime='02:00:00', concurrency=12):
    """Freeze catalog inputs and prepare one summary-only p-isolated task per case/l.

    Scouts deliberately use alpha_pi=0 and are approximate. Their Q values are
    never valid accepted full-mode catalogue values. All bounds are angular,
    dimensionless, and the combined linear/inverse search is finite.
    """
    h=helpers()
    output,catalog,exe,sdk,python=(Path(p).expanduser().resolve() for p in
                                   (output,catalog,gyre_executable,sdk_root,python))
    if not catalog.is_file(): raise FileNotFoundError(catalog)
    if cpus<1 or concurrency<1 or n_freq<2 or not partition or not memory or not walltime:
        raise ValueError('Invalid scout resources')
    if not degrees or len(set(degrees))!=len(degrees) or any(not 2<=ell<=8 for ell in degrees):
        raise ValueError('Scout degrees must be unique integers in 2..8')
    data=json.loads(catalog.read_text()); cases=data['cases']
    if not cases: raise ValueError('Empty model catalog')
    rg=load_module(ROOT/'scripts/redgiant_runs/pipeline/redgiant_runs.py','mode_campaign_scout_pairing')
    sources={}
    for label,entry in sorted(cases.items()):
        if not re.fullmatch(r'[A-Za-z0-9_]+',label): raise ValueError(f'Unsafe case label: {label}')
        model=(ROOT/entry['files']['model']['path']).resolve()
        eos=(ROOT/entry['files']['pulse_extras']['path']).resolve()
        if h.file_sha256(model)!=entry['files']['model']['sha256'] or h.file_sha256(eos)!=entry['files']['pulse_extras']['sha256']:
            raise ValueError(f'{label}: catalog file hash mismatch')
        points=rg.verify_paired_eos(model,eos)
        sources[label]={'model':str(model),'model_sha256':h.file_sha256(model),'eos':str(eos),
                        'eos_sha256':h.file_sha256(eos),'paired_points':points}
    for path in (exe,sdk/'bin/mesasdk_init.sh',python,exe.parent.parent/'lib/libgyre.so',exe.parent.parent/'lib/libforum.so'):
        if not path.is_file(): raise FileNotFoundError(path)
    if not os.access(exe,os.X_OK) or not os.access(python,os.X_OK): raise ValueError('Executable permission required')
    for ell in degrees:
        render_input(ell,freq_min,freq_max,n_freq,weights,True,True,diff_scheme,'BAND')
    output.mkdir(parents=True,exist_ok=False)
    frozen=output/'frozen'; frozen.mkdir(); (frozen/'lib').mkdir(); (frozen/'models').mkdir()
    (output/'logs').mkdir()
    for source,dest in [(catalog,frozen/'catalog.json'),(exe,frozen/'gyre'),
                        (Path(__file__).resolve(),frozen/'mode_campaign.py'),
                        (Path(__file__).resolve().parent/'gyre_pipeline.py',frozen/'gyre_pipeline.py')]:
        shutil.copy2(source,dest)
    for name in ('libgyre.so','libforum.so'): shutil.copy2(exe.parent.parent/'lib'/name,frozen/'lib'/name)
    tasks={}; order=[]
    for label,source in sources.items():
        target=frozen/'models'/label; target.mkdir()
        shutil.copy2(source['model'],target/'input_model.mesa'); shutil.copy2(source['eos'],target/'pulse_extras.dat')
        for ell in degrees:
            name=f'{label}_l{ell}'; case=output/'tasks'/name; case.mkdir(parents=True)
            inlist=case/'gyre.in'; model_filename=f'../../frozen/models/{label}/input_model.mesa'
            inlist.write_text(render_input(ell,freq_min,freq_max,n_freq,weights,True,True,diff_scheme,'BAND',model_filename))
            tasks[name]={'case':label,'degree':ell,'directory':str(case),'inlist_sha256':h.file_sha256(inlist)}
            order.append(name)
    hashes={str(p.relative_to(output)):h.file_sha256(p) for p in frozen.rglob('*') if p.is_file()}
    manifest={'created_utc':utc(),'purpose':'Approximate alpha_pi=0 pressure-isolated scout; not physical accepted modes',
        'output':str(output),'catalog_source':str(catalog),'catalog_sha256':h.file_sha256(catalog),
        'sources':sources,'gyre_executable_source':str(exe),'gyre_directory':str(exe.parent.parent),
        'sdk_root':str(sdk),'python':str(python),'python_version':sys.version,'expected_gyre_version':'7.2.1',
        'frequency':{'minimum':freq_min,'maximum':freq_max,'units':'NONE','grids':['LINEAR','INVERSE'],'n_freq_each':n_freq},
        'degrees':list(degrees),'weights':list(weights),'diff_scheme':diff_scheme,'matrix_type':'BAND',
        'm':0,'scout_p_isolated':True,'summary_only':True,
        'slurm':{'partition':partition,'cpus':cpus,'memory':memory,'walltime':walltime,'concurrency':concurrency},
        'frozen_sha256':hashes,'tasks':tasks,'task_order':order}
    write_json(output/'manifest.json',manifest)
    return manifest


def submit_scouts(output):
    """Submit one bounded-concurrency Slurm array, refusing duplicate submission."""
    output=Path(output).resolve(); manifest=json.loads((output/'manifest.json').read_text())
    if not manifest.get('scout_p_isolated') or not manifest.get('summary_only'):
        raise ValueError('Not a summary-only scout campaign')
    marker=output/'submission.json'
    with marker.open('x') as f: json.dump({'state':'submitting','time_utc':utc()},f)
    s=manifest['slurm']; size=len(manifest['task_order'])
    command=['sbatch','--parsable','--job-name=gyre_scouts','--partition='+s['partition'],
             '--ntasks=1','--cpus-per-task='+str(s['cpus']),'--mem='+s['memory'],
             '--time='+s['walltime'],'--array=0-'+str(size-1)+'%'+str(s['concurrency']),
             '--output='+str(output/'logs/scout-%A_%a.out'),'--error='+str(output/'logs/scout-%A_%a.err'),
             '--wrap='+shlex.join([manifest['python'],str(output/'frozen/mode_campaign.py'),'run-scout-task',str(output)])]
    try:
        result=subprocess.run(command,capture_output=True,text=True,check=True)
        record={'state':'submitted','time_utc':utc(),'sbatch_output':result.stdout.strip(),'command':command}
    except (OSError,subprocess.CalledProcessError) as exc:
        write_json(marker,{'state':'submission_failed_or_unknown','time_utc':utc(),'error':str(exc),'command':command})
        raise RuntimeError(f'Investigate uncertain submission in {marker} before retry') from exc
    write_json(marker,record); print('array',record['sbatch_output'],flush=True)


def run_scout_task(output):
    output=Path(output).resolve(); manifest=json.loads((output/'manifest.json').read_text())
    if not manifest.get('scout_p_isolated') or not manifest.get('summary_only'): raise ValueError('Not a scout campaign')
    index=int(os.environ['SLURM_ARRAY_TASK_ID'])
    if not 0<=index<len(manifest['task_order']): raise ValueError('Array task index out of range')
    return run_task(output,manifest['task_order'][index])


def _real_number(value, name):
    import numpy as np
    z = complex(value)
    if not (math.isfinite(z.real) and math.isfinite(z.imag)) or abs(z.imag) > 1e-10*max(1, abs(z.real)):
        raise ValueError(f'{name} is nonfinite or not real: {value}')
    return float(np.real(value))


def native_overlap_strength(native_q, energy):
    """GYRE 7.2 E=4*pi*I; Q_unitY=Q_native*sqrt(4*pi/E)."""
    e = _real_number(energy, 'E')
    q = complex(native_q)
    if e <= 0 or not math.isfinite(q.real) or not math.isfinite(q.imag):
        raise ValueError('Native Q and E must be finite with E > 0')
    return 4 * math.pi * abs(q)**2 / e


def forcing_norm(model, degree):
    """Unit-Y forcing norm C_l on the saved MESA pulse grid (trapezoid estimate).

    For x=r/R, rho_bar=rho*R**3/M, C_l=l(2l+1) integral rho_bar*x**(2l) dx.
    Repeated x at a composition jump has zero integration width. This is a
    quadrature estimate, not a certified upper bound or a TDE energy integral.
    """
    import numpy as np
    if degree < 1: raise ValueError('Forcing norm requires l >= 1')
    with Path(model).open() as f:
        header = [float(v) for v in next(f).split()]
        rows = np.loadtxt(f)
    if len(header) < 4 or rows.ndim != 2 or len(rows) != int(header[0]) or rows.shape[1] < 7:
        raise ValueError('Malformed MESA pulse model')
    mass, radius = header[1:3]
    if mass <= 0 or radius <= 0: raise ValueError('Invalid pulse mass/radius')
    x, rho = rows[:,1]/radius, rows[:,6]*radius**3/mass
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(rho)) or np.any(np.diff(x)<0) or np.any(rho<0):
        raise ValueError('Invalid model radius or density grid')
    norm = float(degree*(2*degree+1)*np.trapz(rho*x**(2*degree),x))
    if norm <= 0: raise ValueError('Forcing norm is nonpositive')
    return norm


def forcing_norm_detail(detail, model, degree):
    """Estimate C_l on a GYRE detail background grid, independently of the pulse grid."""
    import numpy as np
    with Path(model).open() as f: header=[float(v) for v in next(f).split()]
    mass,radius=header[1:3]
    data=helpers().load_gyre_hdf5(detail)
    x=np.asarray(data['x'],dtype=float); rho=np.asarray(data['rho'],dtype=float)*radius**3/mass
    if degree < 1 or mass <= 0 or radius <= 0 or x.ndim!=1 or rho.shape!=x.shape or not np.all(np.isfinite(x)) or not np.all(np.isfinite(rho)) or np.any(rho<0) or np.any(np.diff(x)<0):
        raise ValueError('Invalid detail grid for forcing norm')
    result=float(degree*(2*degree+1)*np.trapz(rho*x**(2*degree),x))
    if result <= 0: raise ValueError('Invalid detail-grid forcing norm')
    return result


def validate_mode_rows(rows):
    """Reject duplicate l,n_pg keys; report missing interior radial orders."""
    grouped = {}
    seen = set()
    for row in rows:
        key = (int(row['l']), int(row['n_pg']))
        if key in seen: raise ValueError(f'Duplicate mode key {key}')
        seen.add(key)
        if not math.isfinite(float(row['omega'])) or row['omega'] <= 0:
            raise ValueError(f'Invalid frequency for {key}')
        grouped.setdefault(key[0], []).append(row)
    gaps = {}
    for ell, entries in grouped.items():
        entries.sort(key=lambda r: r['omega'])
        orders = [int(r['n_pg']) for r in entries]
        if any(b <= a for a, b in zip(orders,orders[1:])):
            raise ValueError(f'Non-monotonic radial orders in frequency for l={ell}')
        missing = [n for n in range(orders[0],orders[-1]+1)
                   if n not in orders and not (ell == 1 and n == 0)]
        gaps[str(ell)] = missing
    return gaps


def read_root_log(path):
    """Read GYRE 7.2 Root Solving tables; chi==0 is explicitly suspicious."""
    rows=[]; in_table=False
    for line in Path(path).read_text(errors='replace').splitlines():
        if line.strip() == 'Root Solving': in_table=True; continue
        if in_table and line.strip().startswith('Time elapsed'): in_table=False; continue
        if not in_table: continue
        fields=line.split()
        if len(fields)!=9: continue
        try:
            ell,m,npg,np_,ng = map(int,fields[:5])
            re_,im,chi = (float(v.replace('D','E')) for v in fields[5:8])
            niter=int(fields[8])
        except ValueError: continue
        rows.append({'l':ell,'m':m,'n_pg':npg,'n_p':np_,'n_g':ng,'omega':re_,'omega_imag':im,
                     'chi':chi,'n_iter':niter,'quality_flag':(not math.isfinite(chi) or chi == 0 or abs(chi)>1e-8 or niter>20)})
    return rows


def detail_metadata(path):
    """GYRE 7.2 detail attribute id is a grid count, not the filename ID."""
    import h5py
    with h5py.File(path, 'r') as f:
        attrs={k:f.attrs[k] for k in f.attrs}
    def complex_attr(value):
        if getattr(value,'dtype',None) is not None and value.dtype.names:
            return complex(value['re'],value['im'])
        return complex(value)
    for key in ('omega','Q'):
        if key in attrs: attrs[key]=complex_attr(attrs[key])
    return attrs


def phase_cycles_per_cell(x, chi_i):
    """Return interval indices and endpoint-estimated wave cycles per interval.

    The local radial solution is proportional to exp(i*chi_i*ln(x)). Thus
    trapezoidal integration of chi_i over ln(x), divided by 2*pi, gives the
    estimated cycles in a cell. Intervals touching x=0 and zero-width jump
    interfaces are excluded. Invalid interior data raise rather than being
    removed and accidentally bridging a missing interval.
    """
    import numpy as np
    x=np.asarray(x,dtype=float); chi_i=np.asarray(chi_i,dtype=float)
    if (x.ndim!=1 or len(x)<2 or chi_i.shape!=x.shape or
            not np.all(np.isfinite(x)) or not np.all(np.isfinite(chi_i)) or
            np.any(x<0) or np.any(np.diff(x)<0) or np.any(chi_i<0)):
        raise ValueError('Invalid nondecreasing radial grid or nonnegative local wavenumber')
    indices=np.flatnonzero((x[:-1]>0)&(np.diff(x)>0))
    if not len(indices): raise ValueError('No positive-width noncentral intervals')
    cycles=(np.log(x[indices+1])-np.log(x[indices]))*(chi_i[indices]+chi_i[indices+1])/(4*math.pi)
    return indices,cycles


def grid_resolution_metrics(detail_path, w_osc):
    """Diagnose the actual saved grid of one completed full-equation mode.

    Current GYRE detail files omit stellar M/R, so the paired, hash-verified
    frozen MESA header is read from the prepared parent campaign. This helper
    supports nonrotating full-equation l>=2 modes only. For lambda=l(l+1),
    GYRE's mechanical propagation discriminant is

      psi2 = -4*(V/Gamma1)*c1*omega**2
             + (As-V/Gamma1-U+4)**2 + 4*(V/Gamma1)*As + 4*lambda
             - 4*lambda*As/(c1*omega**2),

    where V=V2*x**2 and U=4*pi*rho*(x*R)**3/M_r. Its propagating imaginary
    eigenvalue is chi_i=sqrt(max(-psi2,0))/2. Endpoint/trapezoidal phase cycles
    are compared with 1/w_osc. This approximates GYRE's midpoint refinement
    test; it is not a mode-error bound, quadrature check, or acceptance test.
    Cells with >1/2 cycle can alias endpoint winding counts even when the
    higher-order collocation solver has internal evaluation points.
    """
    import h5py
    import numpy as np
    if not math.isfinite(w_osc) or w_osc<=0: raise ValueError('w_osc must be finite and positive')
    detail=Path(detail_path).expanduser().resolve(); campaign=detail.parents[2]; h=helpers()
    manifest=json.loads((campaign/'manifest.json').read_text())
    matches=[name for name,task in manifest['tasks'].items() if Path(task['directory']).resolve()==detail.parent]
    if len(matches)!=1: raise ValueError('Detail does not belong to a unique prepared task')
    task_name=matches[0]; task=manifest['tasks'][task_name]
    if manifest.get('scout_p_isolated') or manifest.get('summary_only'):
        raise ValueError('Grid diagnosis requires a full-equation detailed campaign')
    if h.file_sha256(detail.parent/'gyre.in')!=task['inlist_sha256']:
        raise ValueError('Task inlist changed')
    physics=root_comparison_physics(manifest,task_name)
    if physics['rot']: raise ValueError('Grid diagnosis currently requires an empty, nonrotating &rot group')
    if not math.isclose(float(task['weights'][0]),w_osc,rel_tol=1e-14):
        raise ValueError('w_osc differs from the saved task weight')
    status=json.loads((detail.parent/'status.json').read_text())
    if status.get('state')!='finished_unvalidated' or status.get('exit_code')!=0:
        raise ValueError('Grid diagnosis requires a completed task')
    detail_hash=h.file_sha256(detail)
    if status.get('detail_sha256',{}).get(detail.name)!=detail_hash:
        raise ValueError('Detail hash changed or detail was not recorded')
    model=campaign/'frozen/input_model.mesa'; model_hash=h.file_sha256(model)
    if model_hash!=manifest['frozen_sha256'].get('frozen/input_model.mesa'):
        raise ValueError('Frozen model changed')
    with model.open() as f: header=[float(v) for v in next(f).split()]
    if len(header)<4 or not all(math.isfinite(v) and v>0 for v in header[1:3]):
        raise ValueError('Invalid frozen stellar mass or radius')
    mass,radius=header[1:3]; attrs=detail_metadata(detail)
    ell=int(attrs['l']); omega=_real_number(attrs['omega'],'detail omega')
    if ell<2 or int(attrs['m'])!=0 or ell!=task['degree'] or omega<=0:
        raise ValueError('Require a positive-frequency nonrotating l>=2 mode')
    required=('x','As','c_1','V_2','Gamma_1','rho','M_r')
    with h5py.File(detail,'r') as f:
        missing=set(required)-set(f)
        if missing: raise ValueError(f'Missing grid fields: {sorted(missing)}')
        data={key:np.asarray(f[key],dtype=float) for key in required}
    x=data['x']; positive=x>0
    if (x.ndim!=1 or len(x)<2 or any(a.shape!=x.shape or not np.all(np.isfinite(a)) for a in data.values()) or
            np.any(x<0) or np.any(np.diff(x)<0) or np.any(data['rho']<0) or
            np.any(data['M_r'][positive]<=0) or np.any(data['c_1']<=0) or np.any(data['Gamma_1']<=0)):
        raise ValueError('Invalid stored radial grid or mechanical coefficients')
    if np.max(data['M_r'])>mass*(1+1e-10): raise ValueError('Detail mass exceeds the paired stellar mass')
    U=np.zeros_like(x); U[positive]=4*math.pi*data['rho'][positive]*(x[positive]*radius)**3/data['M_r'][positive]
    vg=data['V_2']*x*x/data['Gamma_1']; As=data['As']; c1=data['c_1']; lam=ell*(ell+1)
    psi2=-4*vg*c1*omega**2+(As-vg-U+4)**2+4*vg*As+4*lam-4*lam*As/(c1*omega**2)
    chi_i=np.sqrt(np.maximum(-psi2,0))/2
    indices,cycles=phase_cycles_per_cell(x,chi_i); threshold=1/w_osc
    imax=int(np.argmax(cycles)); j=int(indices[imax]); excess=cycles>threshold
    return {'created_utc':utc(),'detail':str(detail),'detail_sha256':detail_hash,
            'manifest_sha256':h.file_sha256(campaign/'manifest.json'),
            'model':str(model),'model_sha256':model_hash,'analysis_module_sha256':h.file_sha256(Path(__file__).resolve()),
            'degree':ell,'omega':omega,'w_osc':w_osc,'grid_points':len(x),'evaluated_intervals':len(indices),
            'excluded_intervals':len(x)-1-len(indices),'excluded_central_intervals':int(np.count_nonzero(x[:-1]==0)),
            'excluded_zero_width_interfaces':int(np.count_nonzero(np.diff(x)==0)),
            'target_cycles_per_cell':threshold,'maximum_cycles_per_cell':float(cycles[imax]),
            'maximum_cell_index_zero_based':j,'maximum_cell_x':[float(x[j]),float(x[j+1])],
            'cells_above_target':int(np.count_nonzero(excess)),
            'cells_above_1p05_target':int(np.count_nonzero(cycles>1.05*threshold)),
            'cells_above_half_cycle':int(np.count_nonzero(cycles>.5)),
            'estimated_total_propagating_cycles':float(np.sum(cycles)),
            'cycle_quantiles':{str(p):float(np.quantile(cycles,p)) for p in (.5,.9,.99,.999)},
            'accepted':False,
            'limitation':'Endpoint local-wave approximation; central and zero-width jump intervals excluded. '
                         'Not a bound on eigenfrequency, eigenfunction or tidal-overlap errors; no MESA-grid convergence claim.'}


def resolution_summary_series(campaign, task_name='l2_baseline'):
    """Read completed full-equation root frequencies and integral diagnostics.

    All summary rows are retained, ordered by frequency rather than matched by
    n_pg. The diagnostic is |omega_int/omega - 1|; GYRE 7.2 computes omega_int
    as sqrt(zeta/E). It measures a native integral consistency residual, not
    an eigenfrequency-error bound or an overlap convergence guarantee.
    """
    import numpy as np
    campaign=Path(campaign).expanduser().resolve(); h=helpers()
    manifest_path=campaign/'manifest.json'; manifest=json.loads(manifest_path.read_text())
    if manifest.get('scout_p_isolated') or manifest['frequency']['units']!='NONE':
        raise ValueError('Require full equations and dimensionless angular frequencies')
    task=manifest['tasks'][task_name]; case=Path(task['directory'])
    status=json.loads((case/'status.json').read_text())
    if status.get('state')!='finished_unvalidated' or status.get('exit_code')!=0:
        raise ValueError('Resolution figure requires a completed task')
    if status.get('gyre_version')!=manifest['expected_gyre_version']:
        raise ValueError('GYRE version differs from the manifest')
    if h.file_sha256(case/'gyre.in')!=task['inlist_sha256']:
        raise ValueError('Task inlist changed')
    physics=root_comparison_physics(manifest,task_name)
    if physics['rot']: raise ValueError('Resolution figure requires an empty, nonrotating &rot group')
    for name,key in (('frozen/input_model.mesa','model_sha256'),('frozen/pulse_extras.dat','eos_sha256')):
        if h.file_sha256(campaign/name)!=manifest[key]:
            raise ValueError(f'Frozen {name} changed')
    summary_path=case/'summary.h5'; digest=h.file_sha256(summary_path)
    if digest!=status['summary_sha256']: raise ValueError('Summary changed')
    data=h.load_summary(summary_path)
    required=('id','l','m','n_pg','n_p','n_g','omega','omega_int')
    if any(key not in data for key in required): raise ValueError('Missing summary frequency diagnostics')
    if any(np.asarray(data[key]).shape!=(status['mode_count'],) for key in required):
        raise ValueError('Summary rows differ from the completed mode count')
    low,high=manifest['frequency']['minimum'],manifest['frequency']['maximum']; rows=[]; ids=set()
    for i in range(status['mode_count']):
        row={key:int(data[key][i]) for key in required[:6]}
        if row['id'] in ids or row['l']!=task['degree'] or row['m']!=0:
            raise ValueError('Unexpected summary identity, degree or azimuthal order')
        ids.add(row['id'])
        omega=_real_number(data['omega'][i],'omega')
        omega_int=_real_number(data['omega_int'][i],'omega_int')
        if not 0<low<=omega<=high or omega_int<=0:
            raise ValueError('Nonpositive frequency or root outside prepared interval')
        row.update(omega=omega,omega_int=omega_int,
                   integral_frequency_residual=abs(omega_int/omega-1))
        rows.append(row)
    if not rows: raise ValueError('No found roots to plot')
    rows.sort(key=lambda row:row['omega'])
    return {'campaign':str(campaign),'task':task_name,'summary':str(summary_path),
            'summary_sha256':digest,'manifest_sha256':h.file_sha256(manifest_path),
            'model_sha256':manifest['model_sha256'],'eos_sha256':manifest['eos_sha256'],
            'degree':task['degree'],'frequency':manifest['frequency'],'weights':task['weights'],
            'effective_dx_min':manifest.get('effective_dx_min',math.sqrt(sys.float_info.epsilon)),
            'physics':physics,'rows':rows,'accepted':False,
            'diagnostic':'abs(omega_int/omega - 1); all completed summary rows retained, no n_pg alignment'}


RESOLUTION_PLOT_STYLE={
    'font.size':16,'axes.labelsize':19,'xtick.labelsize':15,'ytick.labelsize':15,
    'legend.fontsize':14,'lines.linewidth':2.2,'lines.markersize':6,
    'figure.dpi':120,'savefig.dpi':300,'pdf.fonttype':42,'ps.fonttype':42,
    'mathtext.fontset':'stix','font.family':'STIXGeneral','text.usetex':False,
}


def plot_resolution_comparison(series, labels):
    """Plot found-root combs and native integral residuals for the same band.

    Accepts records from resolution_summary_series, returns (figure, axes),
    writes no files and changes no global Matplotlib style. Every found root
    is shown; no root pairing, smoothing, interpolation or n_pg filter is used.
    A logarithmic residual axis requires strictly positive residuals: zeros
    raise explicitly rather than being silently shifted or omitted.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    if not 1<=len(series)<=4 or len(labels)!=len(series):
        raise ValueError('Provide one to four series and one label per series')
    first=series[0]
    for record in series:
        for key in ('model_sha256','eos_sha256','frequency','degree','physics'):
            if record[key]!=first[key]: raise ValueError(f'Cannot compare differing {key}')
        values=np.array([[row['omega'],row['integral_frequency_residual']] for row in record['rows']])
        if (values.ndim!=2 or values.shape[1]!=2 or not np.all(np.isfinite(values)) or
                np.any(values<=0)):
            raise ValueError('Frequency and log-scale residuals must be finite and positive; zero residuals need a linear axis')
    colors=('#D55E00','#009E73','#0072B2','#CC79A7')
    markers=('x','s','o','^'); sizes=(7.,10.,5.,7.)
    with plt.rc_context(RESOLUTION_PLOT_STYLE):
        fig,axes=plt.subplots(2,1,figsize=(10.,7.),sharex=True,constrained_layout=True,
                              gridspec_kw={'height_ratios':[1.,1.3]})
        for i,(record,label) in enumerate(zip(series,labels)):
            omega=np.array([row['omega'] for row in record['rows']])
            residual=np.array([row['integral_frequency_residual'] for row in record['rows']])
            row=len(series)-1-i
            axes[0].vlines(omega,row-.24,row+.24,color=colors[i],linewidth=2.2)
            axes[0].plot(omega,np.full(len(omega),row),linestyle='none',marker=markers[i],
                         markersize=sizes[i],color=colors[i],markerfacecolor='none',markeredgewidth=1.5)
            axes[1].plot(omega,residual,linestyle='none',marker=markers[i],markersize=sizes[i],
                         color=colors[i],markerfacecolor='none',markeredgewidth=1.5,label=label)
        axes[0].set_yticks(range(len(series))); axes[0].set_yticklabels(labels[::-1])
        axes[0].set_ylim(-.6,len(series)-.4)
        axes[0].text(.01,.95,'(a)',ha='left',va='top',transform=axes[0].transAxes,fontsize=15)
        axes[1].text(.01,.05,'(b)',ha='left',va='bottom',transform=axes[1].transAxes,fontsize=15)
        axes[1].set_yscale('log')
        axes[1].set_ylabel(r'$|\hat\omega_{\rm int}/\hat\omega-1|$')
        axes[1].set_xlabel(r'$\hat\omega=\sigma/\sqrt{GM/R^3}$')
        low,high=first['frequency']['minimum'],first['frequency']['maximum']
        padding=.02*(high-low)
        axes[1].set_xlim(low-padding,high+padding)
        axes[1].set_xticks(np.linspace(low,high,5))
        axes[1].ticklabel_format(axis='x',style='plain',useOffset=False)
        axes[1].grid(axis='y',alpha=.2)
        for ax in axes: ax.tick_params(direction='in',top=True,right=True)
    return fig,axes


def completed_log_degrees(path):
    """Only accept a Root Solving section closed with its Time elapsed line."""
    sections=[]; current=None
    for line in Path(path).read_text(errors='replace').splitlines():
        if line.strip()=='Root Solving': current=[]; continue
        if current is not None and line.strip().startswith('Time elapsed'):
            if current: sections.append(set(current))
            current=None; continue
        if current is not None:
            fields=line.split()
            if len(fields)==9:
                try: current.append(int(fields[0]))
                except ValueError: pass
    return set().union(*sections) if sections else set()


def read_partial_modes(directory, degree):
    """Recover completed degree sections from an incomplete GYRE job, explicitly partial."""
    directory=Path(directory)
    if degree not in completed_log_degrees(directory/'gyre.log'):
        raise ValueError(f'{directory}: l={degree} Root Solving section did not finish')
    roots=[r for r in read_root_log(directory/'gyre.log') if r['l']==degree]
    rootmap={}
    for root in roots:
        key=(root['l'],root['n_pg'])
        if key in rootmap: raise ValueError(f'{directory}: duplicate stdout root {key}')
        rootmap[key]=root
    rows=[]
    for path in directory.glob(f'detail.id*.l{degree}.n*.h5'):
        a=detail_metadata(path)
        for key in ('l','m','n_pg','n_p','n_g','omega','E','Q'):
            if key not in a: raise ValueError(f'{path}: missing detail attribute {key}')
        row={key:int(a[key]) for key in ('l','m','n_pg','n_p','n_g')}
        if row['l']!=degree or row['m']!=0: raise ValueError(f'{path}: unexpected degree or m')
        row['omega']=_real_number(a['omega'],'detail omega')
        row['strength']=native_overlap_strength(a['Q'],a['E'])
        row['detail']=str(path); row['partial']=True
        match=re.fullmatch(r'detail\.id(\d+)\.l\d+\.n[+-]?\d+\.h5',path.name)
        if not match: raise ValueError(f'{path}: invalid detail filename')
        row['id']=int(match.group(1))
        key=(row['l'],row['n_pg']); root=rootmap.get(key)
        if root is None or (row['n_p'],row['n_g']) != (root['n_p'],root['n_g']):
            raise ValueError(f'{path}: missing or mismatched stdout root')
        if not math.isclose(row['omega'],root['omega'],rel_tol=5e-8):
            raise ValueError(f'{path}: detail/stdout frequency mismatch')
        row['root']=root; rows.append(row)
    if not rows or len(rows)!=len(rootmap):
        raise ValueError(f'{directory}: incomplete detail/stdout set for l={degree}')
    gaps=validate_mode_rows(rows)
    return rows,gaps


def read_modes(directory, degree=None, allow_partial=False):
    """Load all roots without a mode-order filter and pair each with a detail file."""
    import numpy as np
    directory=Path(directory)
    if not (directory/'summary.h5').is_file():
        if allow_partial and degree is not None:
            return read_partial_modes(directory, degree)
        raise FileNotFoundError(directory/'summary.h5')
    summary=helpers().load_summary(directory/'summary.h5')
    required=('id','l','m','n_pg','n_p','n_g','omega','E','Q')
    missing=[k for k in required if k not in summary]
    if missing: raise ValueError(f'{directory}: missing summary fields: {missing}')
    count=len(summary['l']); rows=[]
    for i in range(count):
        row={k:int(summary[k][i]) for k in ('id','l','m','n_pg','n_p','n_g')}
        if degree is not None and row['l'] != degree: continue
        if row['m'] != 0: raise ValueError('Expected nonrotating m=0')
        row['omega']=_real_number(summary['omega'][i], 'omega')
        row['strength']=native_overlap_strength(summary['Q'][i], summary['E'][i])
        paths=list(directory.glob(f"detail.id{row['id']}.l{row['l']}.n*.h5"))
        if len(paths)!=1: raise ValueError(f"Missing/ambiguous detail file for {(row['l'],row['n_pg'],row['id'])}")
        row['detail']=str(paths[0]); row['partial']=False
        detail=detail_metadata(paths[0])
        for key in ('l','m','n_pg','n_p','n_g'):
            if int(detail[key]) != row[key]: raise ValueError(f'{paths[0]}: detail/summary {key} mismatch')
        if not math.isclose(_real_number(detail['omega'], 'detail omega'),row['omega'],rel_tol=1e-12,abs_tol=1e-14):
            raise ValueError(f'{paths[0]}: detail/summary omega mismatch')
        rows.append(row)
    if not rows: raise ValueError(f'{directory}: empty summary')
    gaps=validate_mode_rows(rows)
    root_rows=read_root_log(directory/'gyre.log')
    roots={}
    for item in root_rows:
        if degree is not None and item['l'] != degree: continue
        key=(item['l'],item['n_pg'])
        if key in roots: raise ValueError(f'{directory}: duplicate stdout root {key}')
        roots[key]=item
    for row in rows:
        key=(row['l'],row['n_pg']); root=roots.get(key)
        if root is None: raise ValueError(f'{directory}: missing stdout root {key}')
        if (row['n_p'],row['n_g']) != (root['n_p'],root['n_g']):
            raise ValueError(f'{directory}: stdout/summary order disagreement {key}')
        row['root']=root
    if len(roots)!=len(rows): raise ValueError(f'{directory}: stdout/summary root counts differ')
    return rows,gaps


@lru_cache(maxsize=8)
def _segments(detail):
    import numpy as np
    data=helpers().load_gyre_hdf5(detail)
    for key in ('x','rho','xi_r','xi_h'):
        if key not in data: raise ValueError(f'{detail}: missing {key}')
    x=np.asarray(data['x'],dtype=float)
    rho=np.asarray(data['rho'],dtype=float)
    xr=np.asarray(data['xi_r'],dtype=complex); xh=np.asarray(data['xi_h'],dtype=complex)
    if x.ndim!=1 or len(x)<2 or any(a.shape!=x.shape for a in (rho,xr,xh)):
        raise ValueError(f'{detail}: incompatible eigenfunction shapes')
    if any(not np.all(np.isfinite(a)) for a in (x,rho,xr,xh)) or np.any(np.diff(x)<0) or np.any(rho<0):
        raise ValueError(f'{detail}: invalid grid, density or eigenfunction')
    cuts=np.flatnonzero(np.diff(x)==0)+1
    segments=[]
    for idx in np.split(np.arange(len(x)),cuts):
        if len(idx)<2: raise ValueError(f'{detail}: degenerate discontinuity segment')
        segments.append((x[idx],rho[idx],xr[idx],xh[idx]))
    return segments


def eigenfunction_distance(path_a, path_b, degree, method='linear'):
    """Mass-weighted phase-invariant L2 distance; preserve one-sided jumps.

    For each continuous segment use the union of its points, interpolate only
    within that segment, and trapezoid-integrate using the mean density on both
    grids. D=sqrt(2-2*abs(<a,b>)/sqrt(<a,a><b,b>)). The arbitrary constant
    R**3 in the weight cancels. Distinct discontinuity layouts are rejected.
    """
    import numpy as np
    if method not in ('linear','pchip'): raise ValueError('Unknown interpolation method')
    if method == 'pchip':
        from scipy.interpolate import PchipInterpolator
    a,b=_segments(path_a),_segments(path_b)
    if len(a)!=len(b): raise ValueError('Eigenfunction discontinuity counts differ')
    aa=0.;bb=0.;ab=0j
    def interp(x,xp,yp):
        if method == 'pchip' and len(xp) >= 3:
            return PchipInterpolator(xp,yp.real)(x)+1j*PchipInterpolator(xp,yp.imag)(x)
        return np.interp(x,xp,yp.real)+1j*np.interp(x,xp,yp.imag)
    for sa,sb in zip(a,b):
        xa,ra,ar,ah=sa; xb,rb,br,bh=sb
        if not np.allclose([xa[0],xa[-1]],[xb[0],xb[-1]],rtol=1e-10,atol=1e-12):
            raise ValueError('Eigenfunction discontinuity positions or domain differ')
        lo=max(xa[0],xb[0]); hi=min(xa[-1],xb[-1])
        xx=np.unique(np.concatenate((xa[(xa>=lo)&(xa<=hi)],xb[(xb>=lo)&(xb<=hi)], [lo,hi])))
        r=(np.interp(xx,xa,ra)+np.interp(xx,xb,rb))/2
        ar,ah,br,bh=interp(xx,xa,ar),interp(xx,xa,ah),interp(xx,xb,br),interp(xx,xb,bh)
        w=r*xx**2; lam=degree*(degree+1)
        aa+=float(np.trapz(w*(abs(ar)**2+lam*abs(ah)**2),xx))
        bb+=float(np.trapz(w*(abs(br)**2+lam*abs(bh)**2),xx))
        ab+=np.trapz(w*(np.conj(ar)*br+lam*np.conj(ah)*bh),xx)
    if aa<=0 or bb<=0: raise ValueError('Zero eigenfunction norm')
    overlap=float(abs(ab)/math.sqrt(aa*bb))
    if overlap>1+1e-10: raise ValueError('Invalid eigenfunction overlap')
    return math.sqrt(max(0.,2-2*min(overlap,1.)))


def cubic_eigenfunction_distance(path_a, path_b, degree, quadrature_order=8):
    """One-sided cubic eigenfunctions with Gauss-Legendre union-grid integration.

    Density uses shape-preserving interpolation to avoid artificial negative
    values, then the mean density of the two representations. The same
    physical density and scalar product are used for both modes. Gauss order
    4 versus 8 quantifies integration sensitivity; neither certifies that a
    MESA background mesh or GYRE eigenfunction is spatially converged.
    """
    import numpy as np
    from scipy.interpolate import CubicSpline, PchipInterpolator
    if quadrature_order not in (4,8): raise ValueError('Quadrature order must be 4 or 8')
    a,b=_segments(path_a),_segments(path_b)
    if len(a)!=len(b): raise ValueError('Eigenfunction discontinuity counts differ')
    nodes,weights=np.polynomial.legendre.leggauss(quadrature_order)
    aa=0.;bb=0.;ab=0j
    for sa,sb in zip(a,b):
        xa,ra,ar,ah=sa; xb,rb,br,bh=sb
        if not np.allclose([xa[0],xa[-1]],[xb[0],xb[-1]],rtol=1e-10,atol=1e-12):
            raise ValueError('Eigenfunction discontinuity positions or domain differ')
        lo=max(xa[0],xb[0]); hi=min(xa[-1],xb[-1])
        union=np.unique(np.concatenate((xa[(xa>=lo)&(xa<=hi)],xb[(xb>=lo)&(xb<=hi)],[lo,hi])))
        if len(union)<2: raise ValueError('Empty eigenfunction segment')
        rho_a=PchipInterpolator(xa,ra); rho_b=PchipInterpolator(xb,rb)
        def interpolator(grid,values):
            if len(grid)<3:
                return lambda xx: np.interp(xx,grid,values.real)+1j*np.interp(xx,grid,values.imag)
            return CubicSpline(grid,values)
        f_ar,f_ah,f_br,f_bh=interpolator(xa,ar),interpolator(xa,ah),interpolator(xb,br),interpolator(xb,bh)
        lam=degree*(degree+1)
        for start in range(0,len(union)-1,4096):
            left=union[start:-1][:4096]; right=union[start+1:][:4096]
            mid=(left+right)/2; half=(right-left)/2
            xx=(mid[:,None]+half[:,None]*nodes).ravel(); qq=(half[:,None]*weights).ravel()
            rho=(rho_a(xx)+rho_b(xx))/2
            ar_,ah_,br_,bh_=f_ar(xx),f_ah(xx),f_br(xx),f_bh(xx)
            w=qq*rho*xx**2
            aa+=float(np.sum(w*(abs(ar_)**2+lam*abs(ah_)**2)))
            bb+=float(np.sum(w*(abs(br_)**2+lam*abs(bh_)**2)))
            ab+=np.sum(w*(np.conj(ar_)*br_+lam*np.conj(ah_)*bh_))
    if aa<=0 or bb<=0: raise ValueError('Zero eigenfunction norm')
    overlap=float(abs(ab)/math.sqrt(aa*bb))
    if overlap>1+1e-10: raise ValueError('Invalid eigenfunction overlap')
    return math.sqrt(max(0.,2-2*min(overlap,1.)))


def high_order_mode_integrals(detail, model, degree, quadrature_order=8):
    """Reconstruct I, Q and C_l on each one-sided GYRE background segment.

    rho_bar=rho*R^3/M; I=integral rho_bar*x^2*(|xi_r|^2+l(l+1)|xi_h|^2)dx;
    Q=l*integral rho_bar*x^(l+1)*(xi_r+(l+1)xi_h)dx. Thus |Q|^2/I
    is the phase-invariant unit-Y overlap strength. Density is PCHIP,
    eigenfunctions are cubic, and Gauss 4/8 tests integration sensitivity.
    """
    import numpy as np
    from scipy.interpolate import CubicSpline,PchipInterpolator
    if degree<1 or quadrature_order not in (4,8): raise ValueError('Require degree >=1 and quadrature order 4 or 8')
    with Path(model).open() as f: header=[float(v) for v in next(f).split()]
    mass,radius=header[1:3]
    if mass<=0 or radius<=0: raise ValueError('Invalid pulse model mass/radius')
    nodes,weights=np.polynomial.legendre.leggauss(quadrature_order)
    inertia=0.; q=0j; norm=0.; lam=degree*(degree+1)
    for x,rho,xr,xh in _segments(detail):
        rho_interp=PchipInterpolator(x,rho*(radius**3/mass))
        if len(x)>=3:
            radial=CubicSpline(x,xr); horizontal=CubicSpline(x,xh)
        else:
            radial=lambda z: np.interp(z,x,xr.real)+1j*np.interp(z,x,xr.imag)
            horizontal=lambda z: np.interp(z,x,xh.real)+1j*np.interp(z,x,xh.imag)
        for start in range(0,len(x)-1,4096):
            left=x[start:-1][:4096]; right=x[start+1:][:4096]
            half=(right-left)/2; mid=(left+right)/2
            xx=(mid[:,None]+half[:,None]*nodes).ravel(); ww=(half[:,None]*weights).ravel()
            rb=rho_interp(xx); r=radial(xx); h=horizontal(xx)
            inertia+=float(np.sum(ww*rb*xx**2*(abs(r)**2+lam*abs(h)**2)))
            q+=degree*np.sum(ww*rb*xx**(degree+1)*(r+(degree+1)*h))
            norm+=float(degree*(2*degree+1)*np.sum(ww*rb*xx**(2*degree)))
    if inertia<=0 or norm<=0 or not all(math.isfinite(v) for v in (inertia,norm,q.real,q.imag)):
        raise ValueError('Invalid high-order tidal integrals')
    strength=float(abs(q)**2/inertia)
    normalized=q/math.sqrt(inertia)
    return {'inertia':inertia,'overlap_numerator_real':float(q.real),'overlap_numerator_imag':float(q.imag),
            'normalized_overlap_real':float(normalized.real),'normalized_overlap_imag':float(normalized.imag),
            'forcing_norm':norm,'strength':strength,'strength_fraction':strength/norm}


def compare_passes(left, right, degree=None, norm=None, model=None):
    """Compare matched physical roots. Missing modes and order gaps remain failures."""
    _segments.cache_clear()  # do not retain arrays across separate assessments
    a,gaps_a=read_modes(left,degree,True); b,gaps_b=read_modes(right,degree,True)
    am={(r['l'],r['n_pg']):r for r in a}; bm={(r['l'],r['n_pg']):r for r in b}
    keys=sorted(am.keys() & bm.keys()); comparison=[]
    by_degree={}
    for r in b: by_degree.setdefault(r['l'],[]).append(r['omega'])
    for values in by_degree.values(): values.sort()
    for key in keys:
        x,y=am[key],bm[key]; delta=abs(x['omega']-y['omega'])
        neighbors=by_degree[key[0]]; idx=neighbors.index(y['omega'])
        gaps=[abs(y['omega']-neighbors[j]) for j in (idx-1,idx+1) if 0<=j<len(neighbors)]
        local=min(gaps) if gaps else None
        distance=eigenfunction_distance(x['detail'],y['detail'],key[0],method='linear')
        distance_pchip=eigenfunction_distance(x['detail'],y['detail'],key[0],method='pchip')
        distance_gauss4=cubic_eigenfunction_distance(x['detail'],y['detail'],key[0],4)
        distance_gauss8=cubic_eigenfunction_distance(x['detail'],y['detail'],key[0],8)
        comparison.append({'l':key[0],'n_pg':key[1],'omega_a':x['omega'],'omega_b':y['omega'],
          'frequency_relative_difference':delta/max(abs(x['omega']),abs(y['omega'])),
          'frequency_difference_over_local_gap':delta/local if local and local>0 else None,
          'shape_distance':distance_gauss8,'shape_distance_gauss4':distance_gauss4,
          'shape_quadrature_difference':abs(distance_gauss8-distance_gauss4),
          'shape_distance_linear':distance,'shape_distance_pchip':distance_pchip,'strength_a':x['strength'],'strength_b':y['strength'],
          'root_flag_a':x['root']['quality_flag'],'root_flag_b':y['root']['quality_flag']})
        if norm is not None and model is not None:
            a4=high_order_mode_integrals(x['detail'],model,key[0],4)
            a8=high_order_mode_integrals(x['detail'],model,key[0],8)
            b4=high_order_mode_integrals(y['detail'],model,key[0],4)
            b8=high_order_mode_integrals(y['detail'],model,key[0],8)
            sa,sb=a8['strength_fraction'],b8['strength_fraction']
            tolerance=1e-4*max(sa,sb,1e-6)
            qa=abs(a8['strength_fraction']-a4['strength_fraction'])
            qb=abs(b8['strength_fraction']-b4['strength_fraction'])
            comparison[-1].update(native_strength_fraction_a=x['strength']/norm,
                native_strength_fraction_b=y['strength']/norm, high_order_a=a8, high_order_b=b8,
                high_order_gauss4_8_fraction_differences=[qa,qb],
                strength_fraction_difference=abs(sa-sb),
                strength_converged=(abs(sa-sb)<=tolerance and qa<=tolerance and qb<=tolerance))
    partial=any(row.get('partial',False) for row in a+b)
    criteria=bool(keys) and am.keys()==bm.keys() and not any(gaps_a.values()) and not any(gaps_b.values())
    criteria=criteria and all(c['frequency_relative_difference']<=1e-5 and
        c['frequency_difference_over_local_gap'] is not None and
        c['frequency_difference_over_local_gap']<=0.01 and c['shape_distance']<=1e-3 and
        c['shape_quadrature_difference']<=1e-5 and
        not c['root_flag_a'] and not c['root_flag_b'] and c.get('strength_converged',True) for c in comparison)
    return {'partial':partial, 'available_roots_numerically_pass':criteria,
            'missing_from_left':[list(k) for k in sorted(bm.keys()-am.keys())],
            'missing_from_right':[list(k) for k in sorted(am.keys()-bm.keys())],
            'order_gaps_left':gaps_a,'order_gaps_right':gaps_b,'modes':comparison,
            'passed':criteria and not partial}


def compare_unique_roots(left, right, model, degree):
    """Diagnostic mutual-nearest frequency matching, independent of n_pg labels.

    Each input retains every distinct root with its native ID and labels. A pair
    must be a mutual nearest neighbor and satisfy the same relative frequency
    and one-percent local-gap tolerances as the order-key comparison. We use
    the smaller of the two passes' local gaps. Ties, unmatched roots, missing
    gaps, and shape/Q failures remain explicit. This does not establish that
    either search found every physical root and cannot accept a catalog.
    """
    from bisect import bisect_left
    _segments.cache_clear()
    if degree<1: raise ValueError('Tidal diagnostic requires degree >= 1')
    left=sorted(left,key=lambda row:row['omega']); right=sorted(right,key=lambda row:row['omega'])
    for rows in (left,right):
        if not rows: raise ValueError('Both passes must contain at least one root')
        ids=[row['id'] for row in rows]
        if len(set(ids))!=len(ids): raise ValueError('Duplicate native mode ID')
        if any(row['l']!=degree or not math.isfinite(row['omega']) or row['omega']<=0 for row in rows):
            raise ValueError('Invalid degree or frequency')
        if any(b['omega']<=a['omega'] for a,b in zip(rows,rows[1:])):
            raise ValueError('Duplicate or non-increasing frequencies')
    def nearest(value,values):
        i=bisect_left(values,value)
        choices=[j for j in (i-1,i) if 0<=j<len(values)]
        if not choices: return None
        choices.sort(key=lambda j:abs(values[j]-value))
        if len(choices)==2 and math.isclose(abs(values[choices[0]]-value),abs(values[choices[1]]-value),rel_tol=1e-12,abs_tol=0.):
            return None
        return choices[0]
    def gap(values,index):
        neighbors=[abs(values[j]-values[index]) for j in (index-1,index+1) if 0<=j<len(values)]
        return min(neighbors) if neighbors else None
    lf=[r['omega'] for r in left]; rf=[r['omega'] for r in right]
    lr=[nearest(w,rf) for w in lf]; rl=[nearest(w,lf) for w in rf]
    matched=[]; rejected=[]; used_left=set();used_right=set()
    for i,j in enumerate(lr):
        if j is None or rl[j]!=i: continue
        a,b=left[i],right[j]; delta=abs(a['omega']-b['omega'])
        ga,gb=gap(lf,i),gap(rf,j); local=min(ga,gb) if ga is not None and gb is not None else None
        relative=delta/max(abs(a['omega']),abs(b['omega']))
        gap_fraction=delta/local if local is not None and local>0 else None
        identity=lambda r:{key:r[key] for key in ('id','l','n_pg','n_p','n_g','omega')}
        record={'left':identity(a),'right':identity(b),'frequency_relative_difference':relative,
                'frequency_difference_over_local_gap':gap_fraction,
                'native_labels_match':(a['n_pg'],a['n_p'],a['n_g'])==(b['n_pg'],b['n_p'],b['n_g'])}
        if relative>1e-5 or gap_fraction is None or gap_fraction>0.01:
            record['reason']='frequency or local-gap tolerance not met'
            rejected.append(record); continue
        used_left.add(i); used_right.add(j)
        d4=cubic_eigenfunction_distance(a['detail'],b['detail'],degree,4)
        d8=cubic_eigenfunction_distance(a['detail'],b['detail'],degree,8)
        a4=high_order_mode_integrals(a['detail'],model,degree,4)
        a8=high_order_mode_integrals(a['detail'],model,degree,8)
        b4=high_order_mode_integrals(b['detail'],model,degree,4)
        b8=high_order_mode_integrals(b['detail'],model,degree,8)
        sa,sb=a8['strength_fraction'],b8['strength_fraction']
        tolerance=1e-4*max(sa,sb,1e-6)
        quadrature=[abs(a4['strength_fraction']-sa),abs(b4['strength_fraction']-sb)]
        root_flags=[a['root']['quality_flag'],b['root']['quality_flag']]
        record.update(shape_distance=d8,shape_distance_gauss4=d4,
            shape_quadrature_difference=abs(d8-d4),high_order_left=a8,high_order_right=b8,
            native_strength_left=a['strength'],native_strength_right=b['strength'],
            strength_fraction_difference=abs(sa-sb),strength_fraction_tolerance=tolerance,
            high_order_gauss4_8_fraction_differences=quadrature,root_flags=root_flags,
            diagnostic_pair_pass=(d8<=1e-3 and abs(d8-d4)<=1e-5 and
                abs(sa-sb)<=tolerance and all(q<=tolerance for q in quadrature) and not any(root_flags)))
        matched.append(record)
    identity=lambda r:{key:r[key] for key in ('id','l','n_pg','n_p','n_g','omega')}
    unmatched_left=[identity(row) for i,row in enumerate(left) if i not in used_left]
    unmatched_right=[identity(row) for j,row in enumerate(right) if j not in used_right]
    return {'scope':'Diagnostic comparison of found roots only; neither spectral completeness nor native-label reliability is established',
        'criteria':{'relative_frequency':1e-5,'fraction_of_local_gap':0.01,
                    'local_gap_definition':'smaller nearest-neighbor gap from the two passes',
                    'shape_distance_gauss8':1e-3,'shape_gauss4_vs_gauss8_max':1e-5,
                    'strength_fraction':'1e-4 * max(s_left, s_right, 1e-6)'},
        'accepted':False,'matched':matched,'rejected_mutual_neighbors':rejected,
        'unmatched_left':unmatched_left,'unmatched_right':unmatched_right,
        'diagnostic_checks_pass':bool(matched) and not unmatched_left and not unmatched_right and all(p['diagnostic_pair_pass'] for p in matched)}


def pilot_setup(directory):
    """Validate the prepared record and retain it alongside the analysis."""
    directory=Path(directory); h=helpers()
    setup=json.loads((directory/'setup.json').read_text())
    # Historical pilot omitted these fields; GYRE 7.2 defaults are GYRE/BLOCK.
    setup.setdefault('variables_set','GYRE')
    setup.setdefault('matrix_type','BLOCK')
    for name,key in [('input_model.mesa','model_sha256'),('pulse_extras.dat','eos_sha256'),('gyre.in','input_sha256')]:
        if h.file_sha256(directory/name) != setup[key]:
            raise ValueError(f'{directory}: {name} disagrees with setup')
    if setup.get('freq_units') != 'NONE' or setup.get('diff_scheme') not in ('COLLOC_GL4','COLLOC_GL6'):
        raise ValueError('Pilot frequency units or scheme differ')
    if h._extract_gyre_version(directory/'gyre.log') != setup['gyre_version']:
        raise ValueError(f'{directory}: GYRE version does not match setup')
    return setup


def diagnose_orders(directory, degree):
    """Count ambiguous/gapped order labels without dropping or accepting roots."""
    from collections import Counter
    directory=Path(directory); roots=[r for r in read_root_log(directory/'gyre.log') if r['l']==degree]
    roots.sort(key=lambda r:r['omega']); orders=[r['n_pg'] for r in roots]; counts=Counter(orders)
    unique=sorted(counts)
    gaps=[n for n in range(unique[0],unique[-1]+1) if n not in counts and not (degree==1 and n==0)] if unique else []
    return {'degree':degree,'root_rows':len(roots),'complete_log_section':degree in completed_log_degrees(directory/'gyre.log'),
            'summary_present':(directory/'summary.h5').is_file(),
            'duplicate_orders':{str(n):count for n,count in sorted(counts.items()) if count>1},
            'nonincreasing_order_steps':sum(b<=a for a,b in zip(orders,orders[1:])),
            'missing_interior_orders':gaps,
            'root_quality_flags':sum(r['quality_flag'] for r in roots),
            'root_chi_exact_zero':sum(r['chi']==0 for r in roots),
            'root_n_iter_over_20':sum(r['n_iter']>20 for r in roots)}


def wkb_buoyancy_integral(model):
    """Estimate integral max(N^2,0)**1/2/(omega_dyn*x) dx on the pulse grid.

    The MESA GYRE file's column 9 (one-based, including row index) is N^2 in
    s^-2. G is GYRE 7.2.1's default cgs constant. The resulting asymptotic
    g-mode density ignores finite-frequency turning points and is only a
    planning estimate, not a mode count or a completeness bound.
    """
    import numpy as np
    with Path(model).open() as f:
        header=[float(v) for v in next(f).split()]; rows=np.loadtxt(f)
    if len(header)<4 or rows.ndim!=2 or rows.shape[0]!=int(header[0]) or rows.shape[1]<10:
        raise ValueError('Malformed MESA pulse data for WKB')
    mass,radius=header[1:3]
    if mass<=0 or radius<=0: raise ValueError('Invalid MESA mass or radius')
    x=rows[:,1]/radius; n2=rows[:,8]
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(n2)) or np.any(np.diff(x)<0) or np.any(x<0):
        raise ValueError('Invalid MESA grid or N^2')
    omega_dyn=math.sqrt(6.67430e-8*mass/radius**3)
    integrand=np.divide(np.sqrt(np.maximum(n2,0))/omega_dyn,x,out=np.zeros_like(x),where=x>0)
    return float(np.trapz(integrand,x))


def scout_report(output, fraction_floor=1e-6, half_neighbor_fraction=0.2,
                 min_wkb_g_modes=5., scan_points_per_g_mode=10.):
    """Report completed/failed/running scouts and heuristic full-mode windows.

    Keeps all scout modes, root diagnostics and sorted approximate peaks. Every
    above-threshold isolated p mode is a candidate. An initial width of a few
    estimated g-mode spacings is capped by a fraction of the nearest scout
    spacing; offsets between isolated and full modes can exceed these widths. WKB is a resource
    estimate only. Scouts neither certify the complement of each window nor
    supply physically acceptable Q values; full alpha_pi=1 searches are needed.
    """
    output=Path(output).resolve(); manifest=json.loads((output/'manifest.json').read_text()); h=helpers()
    if not manifest.get('scout_p_isolated') or not manifest.get('summary_only'):
        raise ValueError('Input is not an explicitly p-isolated summary scout campaign')
    if not (math.isfinite(fraction_floor) and fraction_floor>=0 and 0<half_neighbor_fraction<=0.45 and
            math.isfinite(min_wkb_g_modes) and min_wkb_g_modes>0 and
            math.isfinite(scan_points_per_g_mode) and scan_points_per_g_mode>0):
        raise ValueError('Invalid planning threshold, width fraction or WKB sampling')
    for relative,digest in manifest['frozen_sha256'].items():
        if h.file_sha256(output/relative)!=digest: raise ValueError(f'Frozen scout input changed: {relative}')
    low,high=manifest['frequency']['minimum'],manifest['frequency']['maximum']
    model_info={}
    for label in manifest['sources']:
        model=output/'frozen/models'/label/'input_model.mesa'
        model_info[label]={'buoyancy_integral_estimate':wkb_buoyancy_integral(model)}
    reports={}; state_counts={}
    for name in manifest['task_order']:
        task=manifest['tasks'][name]; case=Path(task['directory']); label=task['case']; ell=task['degree']
        status_path=case/'status.json'
        status=json.loads(status_path.read_text()) if status_path.exists() else {'state':'not_started'}
        state=status.get('state','unknown'); state_counts[state]=state_counts.get(state,0)+1
        report={'case':label,'degree':ell,'state':state,'job_id':status.get('job_id')}
        reports[name]=report
        if state!='finished_unvalidated' or status.get('exit_code')!=0: continue
        try:
            if h.file_sha256(case/'gyre.in')!=task['inlist_sha256']: raise ValueError('inlist changed')
            if h.file_sha256(case/'summary.h5')!=status['summary_sha256']: raise ValueError('summary changed')
            summary=h.load_summary(case/'summary.h5')
            for key in ('id','l','m','n_pg','n_p','n_g','omega','E','Q'):
                if key not in summary: raise ValueError(f'summary missing {key}')
            model=output/'frozen/models'/label/'input_model.mesa'; norm=forcing_norm(model,ell)
            roots=[]
            for i in range(len(summary['l'])):
                row={key:int(summary[key][i]) for key in ('id','l','m','n_pg','n_p','n_g')}
                if row['l']!=ell or row['m']!=0: raise ValueError('unexpected l or m')
                row['omega']=_real_number(summary['omega'][i],'scout omega')
                if not low<=row['omega']<=high: raise ValueError('frequency outside configured band')
                row['approximate_scout_strength_fraction']=native_overlap_strength(summary['Q'][i],summary['E'][i])/norm
                row['omega_int_estimate']=None
                if 'omega_int' in summary:
                    try:
                        estimate=_real_number(summary['omega_int'][i],'omega_int')
                        if estimate>0: row['omega_int_estimate']=estimate
                    except ValueError: pass
                roots.append(row)
            roots.sort(key=lambda r:r['omega'])
            if any(b['omega']<=a['omega'] for a,b in zip(roots,roots[1:])): raise ValueError('duplicate or non-increasing frequencies')
            log_roots=sorted((r for r in read_root_log(case/'gyre.log') if r['l']==ell),key=lambda r:r['omega'])
            diagnostics=diagnose_orders(case,ell)
            if len(log_roots)!=len(roots) or not diagnostics['complete_log_section']:
                raise ValueError('missing or incomplete root table')
            for row,logged in zip(roots,log_roots):
                if (row['n_pg'],row['n_p'],row['n_g'])!=(logged['n_pg'],logged['n_p'],logged['n_g']) or not math.isclose(row['omega'],logged['omega'],rel_tol=5e-8):
                    raise ValueError('summary and stdout roots do not match')
                row['chi']=logged['chi'] if math.isfinite(logged['chi']) else None; row['n_iter']=logged['n_iter']; row['root_quality_flag']=logged['quality_flag']
            J=model_info[label]['buoyancy_integral_estimate']; coefficient=math.sqrt(ell*(ell+1))*J/math.pi
            peaks=[]
            for i,row in enumerate(roots):
                s=row['approximate_scout_strength_fraction']
                if s<fraction_floor: continue
                gaps=[abs(row['omega']-roots[j]['omega']) for j in (i-1,i+1) if 0<=j<len(roots)]
                if not gaps: continue
                neighbor=min(gaps); g_spacing=row['omega']**2/coefficient if coefficient>0 else None
                desired=min_wkb_g_modes*g_spacing if g_spacing is not None else half_neighbor_fraction*neighbor
                half=min(half_neighbor_fraction*neighbor,desired); a=max(low,row['omega']-half); b=min(high,row['omega']+half)
                estimate=coefficient*(1/a-1/b)
                omega_int=row['omega_int_estimate']; int_window=None
                if omega_int is not None and low<=omega_int<=high:
                    int_gap=omega_int**2/coefficient if coefficient>0 else None
                    int_half=min(half_neighbor_fraction*neighbor,
                                 min_wkb_g_modes*int_gap if int_gap is not None else half_neighbor_fraction*neighbor)
                    int_window=[max(low,omega_int-int_half),min(high,omega_int+int_half)]
                peaks.append({'scout_id':row['id'],'n_pg':row['n_pg'],'omega':row['omega'],
                    'omega_int_heuristic':omega_int,
                    'omega_int_relative_shift':(omega_int-row['omega'])/row['omega'] if omega_int is not None else None,
                    'omega_int_seed_window':int_window,
                    'approximate_scout_strength_fraction':s,'neighbor_scout_spacing':neighbor,
                    'wkb_g_spacing_estimate':g_spacing,'window':[a,b],
                    'window_clipped_by_neighbor':desired>half,'wkb_g_count_estimate':estimate,
                    'heuristic_points_per_scan':max(400,math.ceil(scan_points_per_g_mode*estimate)),
                    'root_quality_flag':row['root_quality_flag']})
            peaks.sort(key=lambda r:r['approximate_scout_strength_fraction'],reverse=True)
            report.update(state='assessed_approximate', scout_modes=roots, peaks=peaks,
                          forcing_norm_source_estimate=norm, order_and_root_diagnostics=diagnostics,
                          warning='Approximate p-isolated peaks only; absent peaks/windows do not establish negligible full-mode coupling.')
        except (OSError,ValueError,KeyError,IndexError,OverflowError) as exc:
            report.update(state='assessment_failed',error=str(exc))
    return {'created_utc':utc(),'purpose':'Approximate scout prioritization; not physical mode selection or a completeness bound',
        'manifest_sha256':h.file_sha256(output/'manifest.json'),'frequency_units':'NONE','band':[low,high],
        'criteria':{'scout_fraction_floor':fraction_floor,'half_neighbor_fraction':half_neighbor_fraction,
                    'minimum_wkb_g_spacings_each_side':min_wkb_g_modes,'scan_points_per_estimated_g_mode':scan_points_per_g_mode},
        'wkb_note':'Asymptotic all-positive-N cavity estimate ignores finite-frequency turning points; counts, window widths and sampling are heuristic. Adaptive expansion and full-equation convergence are mandatory.',
        'job_state_counts':state_counts,'models':model_info,'tasks':reports}


def merge_overlapping_windows(candidates):
    """Union touching/overlapping intervals while retaining all locator records."""
    merged=[]
    for candidate in sorted(candidates,key=lambda w:(w['minimum'],w['maximum'])):
        lo,hi=candidate['minimum'],candidate['maximum']
        if not (math.isfinite(lo) and math.isfinite(hi) and 0<lo<hi):
            raise ValueError('Invalid locator window')
        if merged and lo<=merged[-1]['maximum']:
            merged[-1]['maximum']=max(merged[-1]['maximum'],hi)
            merged[-1]['locators'].extend(candidate['locators'])
        else:
            merged.append({'minimum':lo,'maximum':hi,'locators':list(candidate['locators'])})
    return merged


def intermediate_locator_window(label, kind, scout_id, strongest_id, center, interval, band):
    """Preserve each seed, widening only the strongest 8M Rayleigh locator."""
    lo,hi=map(float,interval)
    broaden=(label.startswith('8M_') and kind=='rayleigh' and scout_id==strongest_id)
    if broaden:
        lo=max(band[0],min(lo,center*0.98))
        hi=min(band[1],max(hi,center*1.02))
    if not band[0]<=lo<hi<=band[1]: raise ValueError('Invalid seed interval')
    return [lo,hi],broaden


def select_intermediate_windows(plan, window_ids=None):
    """Default to initial seeds; allow later batches to name planned windows."""
    windows=plan['windows']; all_ids={w['window_id'] for w in windows}
    if len(all_ids)!=len(windows): raise ValueError('Duplicate window IDs')
    if window_ids is not None and (not window_ids or len(set(window_ids))!=len(window_ids) or any(w not in all_ids for w in window_ids)):
        raise ValueError('Window selection contains duplicates or unknown IDs')
    wanted=set(window_ids) if window_ids is not None else None
    return [w for w in windows if w['initial']] if wanted is None else [w for w in windows if w['window_id'] in wanted]


def plan_intermediate_degrees(scouts, fraction_floor=1e-6):
    """Plan all significant approximate scout locators for l=3..7, without running.

    Raw pi-isolated and Rayleigh locators each retain their own narrow WKB seed;
    only overlapping intervals in the same case/degree are merged. These seeds
    can miss displaced or non-scouted full modes and must be expanded. The
    plan records every eligible scout peak, not a complete physical spectrum.
    """
    scouts=Path(scouts).resolve(); manifest=json.loads((scouts/'manifest.json').read_text())
    assessment=scout_report(scouts,fraction_floor=fraction_floor)
    selected=[t for t in assessment['tasks'].values() if 3<=t['degree']<=7]
    if len(selected)!=45 or len({(t['case'],t['degree']) for t in selected})!=45:
        raise ValueError('Expected 45 distinct l=3..7 model/degree scouts')
    if any(t['state']!='assessed_approximate' for t in selected):
        raise ValueError('All 45 scouts must finish and pass read-only assessment')
    bands=assessment['band']; windows=[]; unresolved=[]; inputs={}; pairs=[]
    h=helpers()
    for task in sorted(selected,key=lambda x:(x['case'],x['degree'])):
        label,ell=task['case'],task['degree']; name=f'{label}_l{ell}'
        source=manifest['sources'][label]
        for key in ('model','eos'):
            if h.file_sha256(Path(source[key]))!=source[key+'_sha256']:
                raise ValueError(f'{label}: canonical {key} no longer matches scout input')
        inputs[label]=source
        if not task['peaks']: raise ValueError(f'{name}: no above-floor scout peaks')
        strongest_id=task['peaks'][0]['scout_id']
        if task['peaks'][0].get('omega_int_seed_window') is None:
            raise ValueError(f'{name}: strongest Rayleigh locator unavailable; choose a valid window explicitly')
        scout_task=manifest['tasks'][name]; status_path=Path(scout_task['directory'])/'status.json'
        sources={'scout_status_sha256':h.file_sha256(status_path),
                 'scout_summary_sha256':json.loads(status_path.read_text())['summary_sha256']}
        candidates=[]
        for peak in task['peaks']:
            for kind,interval,center in [('raw',peak['window'],peak['omega']),
                        ('rayleigh',peak.get('omega_int_seed_window'),peak.get('omega_int_heuristic'))]:
                ref={'scout_id':peak['scout_id'],'native_n_pg':peak['n_pg'], 'locator':kind,
                     'center':center,'approximate_scout_strength_fraction':peak['approximate_scout_strength_fraction']}
                if interval is None:
                    unresolved.append({'case':label,'degree':ell,**ref,
                                       'reason':'locator unavailable or outside scout band'})
                    continue
                ref['original_scout_window']=list(map(float,interval))
                # A known 8M full peak is ~39 g spacings from its Rayleigh estimate.
                planned,broaden=intermediate_locator_window(label,kind,peak['scout_id'],
                                                            strongest_id,center,interval,bands)
                lo,hi=planned
                ref['broadened_8m_strongest_rayleigh']=broaden
                ref['planned_locator_window']=planned
                candidates.append({'minimum':lo,'maximum':hi,'locators':[ref]})
        merged=merge_overlapping_windows(candidates)
        J=assessment['models'][label]['buoyancy_integral_estimate']
        coefficient=math.sqrt(ell*(ell+1))*J/math.pi
        for i,window in enumerate(merged):
            estimate=coefficient*(1/window['minimum']-1/window['maximum'])
            refs=window['locators']; strongest=max(x['approximate_scout_strength_fraction'] for x in refs)
            window.update(window_id=f'{label}_l{ell}_w{i:04d}',case=label,degree=ell,
                          strongest_scout_proxy=strongest,wkb_g_count_estimate=estimate,
                          n_freq_each=max(400,math.ceil(10*estimate)),state='planned',accepted=False,
                          initial=any(x['scout_id']==strongest_id for x in refs),
                          warning='Narrow approximate seed; full-mode shift, tails and missing peaks require expansion and completeness checks')
        # Rank by proxy. The raw locator wins a tie; all disjoint windows remain in the plan.
        ranked=sorted(merged,key=lambda w:(-w['strongest_scout_proxy'],
            not any(x['locator']=='raw' and x['approximate_scout_strength_fraction']==w['strongest_scout_proxy'] for x in w['locators']),w['minimum']))
        for rank,window in enumerate(ranked,1): window['priority_within_pair']=rank
        windows.extend(merged)
        pairs.append({'case':label,'degree':ell,'window_count':len(merged),
                      'above_floor_scout_peaks':len(task['peaks']),
                      'strongest_scout_id':strongest_id,
                      'initial_window_count':sum(w['initial'] for w in merged),**sources})
    return {'created_utc':utc(),'purpose':'Incomplete scout-prioritized full-physics seed plan for l=3..7',
            'scouts':str(scouts),'scout_manifest_sha256':h.file_sha256(scouts/'manifest.json'),
            'scout_fraction_floor':fraction_floor,'band':bands,'frequency_units':'NONE',
            'physics':'full alpha_pi=alpha_gam=alpha_grv=1; BAND/COLLOC_GL6; GYRE variables; nonrotating m=0',
            'weights':[20.,4.,20.],'sampling':'linear and inverse; max(400,ceil(10*WKB estimated roots)) each',
            'initial_8m_rayleigh_broadening':'strongest Rayleigh locator has at least +/-2% half-width, clipped to scout band',
            'warning':'Unlaunched windows, shifted full-mode peaks, other frequencies, convergence and global completeness remain unresolved.',
            'inputs':inputs,'pairs':pairs,'windows':windows,'unresolved_locators':unresolved,'accepted':False}


def prepare_intermediate_batch(plan_file, output, gyre_executable, sdk_root, python,
                               partition='typhon', cpus=8, walltime='06:00:00',
                               concurrency_per_group=3, window_ids=None):
    """Prepare initial seeds or an explicit later selection; leave other windows planned.

    Each child uses the same frozen source, GYRE, shared libraries, input model
    and EOS as the normal single-window preparer. Separate memory groups are
    capped independently, so their combined maximum is twice the per-group cap.
    No Slurm job is submitted by this function.
    """
    h=helpers()
    plan_file,output,exe,sdk,python=(Path(x).expanduser().resolve() for x in
                                      (plan_file,output,gyre_executable,sdk_root,python))
    plan=json.loads(plan_file.read_text()); scouts=Path(plan['scouts']).resolve()
    if plan.get('accepted') is not False or plan.get('frequency_units')!='NONE':
        raise ValueError('Invalid or accepted intermediate plan')
    if h.file_sha256(scouts/'manifest.json')!=plan['scout_manifest_sha256']:
        raise ValueError('Scout manifest changed since plan creation')
    scout_manifest=json.loads((scouts/'manifest.json').read_text())
    # Reuse the actual scout executable and GYRE libraries byte for byte.
    gyre_dir=exe.parent.parent
    binaries=((exe,'frozen/gyre'),(gyre_dir/'lib/libgyre.so','frozen/lib/libgyre.so'),
              (gyre_dir/'lib/libforum.so','frozen/lib/libforum.so'))
    for source,relative in binaries:
        if not source.is_file() or h.file_sha256(source)!=scout_manifest['frozen_sha256'].get(relative):
            raise ValueError(f'GYRE executable or library differs from frozen scout: {source}')
    if len(plan['pairs'])!=45 or len({(p['case'],p['degree']) for p in plan['pairs']})!=45:
        raise ValueError('Expected 45 distinct case/degree pairs')
    if cpus<1 or concurrency_per_group<1 or not partition or not walltime:
        raise ValueError('Invalid Slurm settings')
    for pair in plan['pairs']:
        name=f"{pair['case']}_l{pair['degree']}"
        if not 3<=pair['degree']<=7 or name not in scout_manifest['tasks']:
            raise ValueError(f'Invalid planned pair: {name}')
        scout_dir=Path(scout_manifest['tasks'][name]['directory'])
        status=scout_dir/'status.json'; summary=scout_dir/'summary.h5'
        if h.file_sha256(status)!=pair['scout_status_sha256'] or h.file_sha256(summary)!=pair['scout_summary_sha256']:
            raise ValueError(f'{name}: scout status or summary changed')
        initial=[w for w in plan['windows'] if w['case']==pair['case'] and w['degree']==pair['degree'] and w['initial']]
        locators={x['locator'] for w in initial for x in w['locators'] if x['scout_id']==pair['strongest_scout_id']}
        if not {'raw','rayleigh'}<=locators: raise ValueError(f'{name}: missing strongest raw or Rayleigh seed')
    selected=select_intermediate_windows(plan,window_ids)
    for label,source in plan['inputs'].items():
        original=scout_manifest['sources'][label]
        for key in ('model','eos'):
            if source[key]!=original[key] or source[key+'_sha256']!=original[key+'_sha256'] or h.file_sha256(Path(source[key]))!=source[key+'_sha256']:
                raise ValueError(f'{label}: {key} source changed')
    if not selected: raise ValueError('No initial windows selected')
    output.mkdir(parents=True,exist_ok=False)
    (output/'windows').mkdir(); (output/'logs').mkdir(); runner=output/'runner'; runner.mkdir()
    shutil.copy2(plan_file,output/'plan.json')
    for src in (Path(__file__).resolve(), Path(__file__).resolve().parent/'gyre_pipeline.py'):
        shutil.copy2(src,runner/src.name)
    runner_hashes={str(path.relative_to(output)):h.file_sha256(path) for path in runner.iterdir()}
    groups={'small':{'memory':'4G','items':[]},'large':{'memory':'16G','items':[]}}
    for window in selected:
        label=window['case']; ell=window['degree']; source=plan['inputs'][label]
        if not re.fullmatch(r'[A-Za-z0-9_]+',window['window_id']): raise ValueError('Unsafe window ID')
        group='large' if label.startswith('3M_') or (label.startswith('1M_') and label!='1M_10R') else 'small'
        destination=output/'windows'/window['window_id']
        manifest=prepare(destination,source['model'],source['eos'],exe,sdk,python,
                         window['minimum'],window['maximum'],[ell],n_freq=window['n_freq_each'],
                         partition=partition,cpus=cpus,memory=groups[group]['memory'],walltime=walltime,
                         summary_only=True,scout=False,weights=(20.,4.,20.),diff_scheme='COLLOC_GL6',
                         matrix_type='BAND',baseline_only=True)
        if manifest['model_sha256']!=source['model_sha256'] or manifest['eos_sha256']!=source['eos_sha256']:
            raise ValueError(f'{window["window_id"]}: copied source hash mismatch')
        if manifest['frozen_sha256']['frozen/mode_campaign.py']!=runner_hashes['runner/mode_campaign.py']:
            raise ValueError('Child launcher differs from shared runner')
        groups[group]['items'].append({'window_id':window['window_id'],'campaign':str(destination),
                                       'task':f'l{ell}_baseline','manifest_sha256':h.file_sha256(destination/'manifest.json')})
    batch={'created_utc':utc(),'output':str(output),'plan_source':str(plan_file),
           'plan_sha256':h.file_sha256(output/'plan.json'),'runner_sha256':runner_hashes,
           'python':str(python),'partition':partition,'cpus':cpus,'walltime':walltime,
           'concurrency_per_group':concurrency_per_group,'maximum_combined_jobs':2*concurrency_per_group,
           'groups':groups,'planned_windows':len(plan['windows']), 'prepared_windows':len(selected),
           'selection':'strongest raw and Rayleigh per pair' if window_ids is None else 'explicit window IDs',
           'accepted':False,'warning':'Only initial seeds are prepared; many other windows and full-mode shifts remain unsearched.'}
    write_json(output/'batch.json',batch)
    return batch


def submit_intermediate_batch(output):
    """Submit up to two arrays; each marker prevents accidental resubmission."""
    output=Path(output).resolve(); batch=json.loads((output/'batch.json').read_text())
    for group_name,group in batch['groups'].items():
        if not group['items']: continue
        marker=output/f'submission_{group_name}.json'
        if marker.exists():
            prior=json.loads(marker.read_text())
            if prior.get('state')=='submitted':
                print(group_name,'already submitted',prior.get('sbatch_output'),flush=True); continue
            raise RuntimeError(f'Prior submission uncertain: {marker}')
        with marker.open('x') as f: json.dump({'state':'submitting','time_utc':utc()},f)
        command=['sbatch','--parsable','--job-name=gyre_l3to7_'+group_name,'--partition='+batch['partition'],
                 '--ntasks=1','--cpus-per-task='+str(batch['cpus']),'--mem='+group['memory'],
                 '--time='+batch['walltime'],
                 '--array=0-'+str(len(group['items'])-1)+'%'+str(batch['concurrency_per_group']),
                 '--output='+str(output/f'logs/{group_name}-%A_%a.out'),
                 '--error='+str(output/f'logs/{group_name}-%A_%a.err'),
                 '--wrap='+shlex.join([batch['python'],str(output/'runner/mode_campaign.py'),
                                       'run-intermediate-item',str(output),group_name])]
        try:
            result=subprocess.run(command,capture_output=True,text=True,check=True)
            record={'state':'submitted','time_utc':utc(),'sbatch_output':result.stdout.strip(),'command':command}
        except (OSError,subprocess.CalledProcessError) as exc:
            write_json(marker,{'state':'submission_failed_or_unknown','time_utc':utc(),'error':str(exc),'command':command})
            raise RuntimeError(f'{group_name}: investigate uncertain submission before retry') from exc
        write_json(marker,record); print(group_name,record['sbatch_output'],flush=True)


def run_intermediate_item(output, group_name):
    output=Path(output).resolve(); batch=json.loads((output/'batch.json').read_text()); h=helpers()
    if group_name not in batch['groups']: raise ValueError('Unknown resource group')
    for relative,digest in batch['runner_sha256'].items():
        if h.file_sha256(output/relative)!=digest: raise ValueError(f'Runner changed: {relative}')
    if h.file_sha256(output/'plan.json')!=batch['plan_sha256']: raise ValueError('Plan changed')
    items=batch['groups'][group_name]['items']; index=int(os.environ['SLURM_ARRAY_TASK_ID'])
    if not 0<=index<len(items): raise ValueError('Array index out of range')
    item=items[index]; campaign=Path(item['campaign'])
    if h.file_sha256(campaign/'manifest.json')!=item['manifest_sha256']:
        raise ValueError('Child manifest changed')
    return run_task(campaign,item['task'])


def inspect_intermediate_batch(output):
    """Combine plan and local states without inferring scheduler completion."""
    output=Path(output).resolve(); batch=json.loads((output/'batch.json').read_text())
    plan=json.loads((output/'plan.json').read_text()); states={w['window_id']:'planned' for w in plan['windows']}
    for group_name,group in batch['groups'].items():
        marker=output/f'submission_{group_name}.json'
        submission=json.loads(marker.read_text()) if marker.exists() else None
        for item in group['items']:
            path=Path(item['campaign'])/'tasks'/item['task']/'status.json'
            states[item['window_id']]=(json.loads(path.read_text()).get('state','unknown') if path.exists()
                else ('submitted_no_local_status' if submission and submission.get('state')=='submitted'
                      else 'submission_uncertain' if submission else 'prepared'))
    from collections import Counter
    return {'states':dict(Counter(states.values())),'windows':states,'accepted':False,
            'warning':'Finished tasks are unvalidated; local states may lag scheduler failure or cancellation.'}


def report_intermediate_batch(output, scheduler=False):
    """Write fresh per-window reports and one historical batch snapshot.

    Local task statuses can lag a killed scheduler job. Optional sacct output
    is a snapshot, not a claim that every window or the spectrum converged.
    Existing matching per-window reports are preserved, never overwritten.
    """
    import numpy as np
    import scipy
    output=Path(output).resolve(); h=helpers(); batch_path=output/'batch.json'; plan_path=output/'plan.json'
    destination=output/'batch_report.json'; lock=output/'.batch_report.lock'
    if destination.exists(): raise FileExistsError(destination)
    with lock.open('x') as f: json.dump({'started_utc':utc()},f)
    batch=json.loads(batch_path.read_text())
    if h.file_sha256(plan_path)!=batch['plan_sha256']: raise ValueError('Plan changed')
    for relative,digest in batch['runner_sha256'].items():
        if h.file_sha256(output/relative)!=digest: raise ValueError(f'Runner changed: {relative}')
    local=inspect_intermediate_batch(output); entries=[]; job_ids=[]
    for group_name,group in batch['groups'].items():
        marker=output/f'submission_{group_name}.json'; job_id=None
        if marker.exists():
            record=json.loads(marker.read_text())
            if record.get('state')=='submitted':
                job_id=record['sbatch_output'].split(';')[0]
                if not job_id.isdigit(): raise ValueError(f'Invalid job ID in {marker}')
                job_ids.append(job_id)
        for index,item in enumerate(group['items']):
            campaign=Path(item['campaign']); manifest=campaign/'manifest.json'
            entry={'window_id':item['window_id'],'campaign':str(campaign),'task':item['task'],
                   'local_state':local['windows'][item['window_id']],
                   'scheduler_job_key':f'{job_id}_{index}' if job_id else None,'accepted':False}
            entries.append(entry)
            try:
                if h.file_sha256(manifest)!=item['manifest_sha256']: raise ValueError('Child manifest changed')
                if entry['local_state'] not in ('finished_unvalidated','empty_unvalidated','failed','failed_to_run'):
                    continue
                report_path=campaign/'baseline_report.json'
                verified=window_report(campaign,item['task'])
                if report_path.exists():
                    report=json.loads(report_path.read_text())
                    if (report.get('manifest_sha256')!=item['manifest_sha256'] or report.get('accepted') is not False or
                        report.get('state')!=verified.get('state') or report.get('mode_count')!=verified.get('mode_count')):
                        raise ValueError('Existing window report does not match the verified task')
                else:
                    report=verified
                    report['analysis_provenance']={'module_sha256':h.file_sha256(Path(__file__).resolve()),
                                                  'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__}
                    write_json(report_path,report)
                entry.update(report=str(report_path),report_state=report['state'],mode_count=report.get('mode_count'))
            except (OSError,ValueError,KeyError,IndexError) as exc:
                entry.update(report_state='report_failed',error=str(exc))
    scheduler_snapshot=None
    if scheduler:
        if job_ids:
            try:
                result=subprocess.run(['sacct','-j',','.join(job_ids),'--format=JobID%80,JobIDRaw,State%30,ExitCode,Elapsed,MaxRSS',
                                       '--array','--parsable2','--noheader'],text=True,capture_output=True,check=False,timeout=30)
                scheduler_snapshot={'job_ids':job_ids,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr}
            except (OSError,subprocess.TimeoutExpired) as exc:
                scheduler_snapshot={'job_ids':job_ids,'error':str(exc)}
        else: scheduler_snapshot={'job_ids':[],'warning':'No submitted array markers found'}
    # Only array element rows are mapped; .batch/.extern steps are ignored.
    scheduler_rows={}
    if scheduler_snapshot and scheduler_snapshot.get('returncode')==0:
        for line in scheduler_snapshot['stdout'].splitlines():
            fields=line.split('|')
            if len(fields)>=4 and re.fullmatch(r'\d+_\d+',fields[0].strip()):
                scheduler_rows[fields[0].strip()]={'raw_job_id':fields[1].strip(),
                    'state':fields[2].strip(),'exit_code':fields[3].strip()}
    terminal_failures={'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED',
                       'BOOT_FAIL','DEADLINE','REVOKED','SPECIAL_EXIT'}
    from collections import Counter
    effective=Counter()
    for entry in entries:
        sched=scheduler_rows.get(entry['scheduler_job_key'])
        entry['scheduler_raw_job_id']=sched['raw_job_id'] if sched else None
        entry['scheduler_state']=sched['state'] if sched else None
        entry['scheduler_exit_code']=sched['exit_code'] if sched else None
        normalized=sched['state'].split()[0].rstrip('+') if sched and sched['state'] else None
        entry['effective_state']=('scheduler_'+normalized.lower() if normalized in terminal_failures
                                  else 'report_failed' if entry.get('report_state')=='report_failed'
                                  else entry['local_state'])
        effective[entry['effective_state']]+=1
    effective['planned']+=local['states'].get('planned',0)
    result={'created_utc':utc(),'plan_sha256':h.file_sha256(plan_path),'batch_sha256':h.file_sha256(batch_path),
            'analysis_provenance':{'module_sha256':h.file_sha256(Path(__file__).resolve()),
                                   'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__},
            'local_status':local,'effective_states':dict(effective),'windows':entries,'scheduler_snapshot':scheduler_snapshot,'accepted':False,
            'warning':'Initial unvalidated finite windows; unlaunched windows, tails, full-mode shifts and completeness remain unresolved. Local status may lag scheduler failures.'}
    write_json(destination,result)
    return result


def pilot_process_status(directory):
    """A summary file alone does not prove the scheduler process exited successfully."""
    directory=Path(directory)
    submission=json.loads((directory/'submission.json').read_text())
    job_id=str(submission['job_id'])
    logfile=directory/f'slurm-{job_id}.out'
    if not logfile.is_file(): return {'job_id':job_id,'exit_code':None}
    codes=re.findall(r'(?m)^finished=.*?\bexit_code=(-?\d+)\s*$',logfile.read_text(errors='replace'))
    return {'job_id':job_id,'exit_code':int(codes[-1]) if codes else None}


def analyze_pilot(baseline, search_refined, spatial_refined):
    """Compare fixed-model passes; overlap residual is indicative, not certified."""
    directories=[Path(x).resolve() for x in (baseline,search_refined,spatial_refined)]
    h=helpers(); setups=[pilot_setup(d) for d in directories]
    processes=[pilot_process_status(d) for d in directories]
    all_processes_succeeded=all(p['exit_code']==0 for p in processes)
    for key in ('model_sha256','eos_sha256','degrees','omega_min','omega_max','gyre_executable_sha256','physics','diff_scheme','variables_set','matrix_type'):
        if any(s[key] != setups[0][key] for s in setups[1:]):
            raise ValueError(f'Pilot setups differ in {key}')
    if setups[1]['scan_points_each'] != 2*setups[0]['scan_points_each'] or setups[2]['scan_points_each'] != setups[1]['scan_points_each']:
        raise ValueError('Pilot scan resolutions do not follow baseline/2x/2x')
    if setups[1]['grid_weights'] != setups[0]['grid_weights'] or any(
        setups[2]['grid_weights'][key] != 2*value for key,value in setups[1]['grid_weights'].items()):
        raise ValueError('Pilot spatial weights do not follow baseline/baseline/2x')
    model=directories[2]/'input_model.mesa'; comparisons={}; budgets={}
    diagnostics={str(ell):[diagnose_orders(d,ell) for d in directories] for ell in setups[0]['degrees']}
    for ell in setups[0]['degrees']:
        try:
            norm=forcing_norm(model,ell) if ell>=2 else None
            search=compare_passes(directories[0],directories[1],ell,norm,model)
            spatial=compare_passes(directories[1],directories[2],ell,norm,model)
            comparisons[str(ell)]={'search':search,'spatial':spatial,
                                    'passed':search['passed'] and spatial['passed'] and all_processes_succeeded}
            if ell>=2:
                rows,_=read_modes(directories[2],ell,True)
                strengths=[r['strength'] for r in rows]
                grid_norms=[]
                for directory in directories:
                    try:
                        grid_rows,_=read_modes(directory,ell,True)
                        grid_norms.append(forcing_norm_detail(grid_rows[0]['detail'],model,ell))
                    except (OSError,ValueError,IndexError,KeyError):
                        grid_norms.append(None)
                budgets[str(ell)]={'forcing_norm_estimate':norm, 'detail_grid_forcing_norms':grid_norms,
                    'sum_strength_in_window':sum(strengths),
                    'captured_fraction_estimate':sum(strengths)/norm,
                    'selection_fraction_threshold':1e-6,
                    'forcing_norm_note':'source pulse-grid trapezoid; quadrature not yet validated',
                    'provisional_count_in_window':sum(s/norm>=1e-6 for s in strengths),
                    'partial_input':any(r['partial'] for r in rows),
                    'uncertified_residual_estimate':1-sum(strengths)/norm}
        except (OSError,ValueError,IndexError,KeyError) as exc:
            comparisons[str(ell)]={'passed':False,'validation_error':str(exc)}
    return {'scope':'finite pilot only; no full spectrum, physical mesh or TDE energy convergence established',
        'criteria':{'strength_abs_fraction':'1e-4 * max(s_A, s_B, 1e-6)',
                    'interpolation':'segmentwise cubic with Gauss 4/8 quadrature; linear and PCHIP retained as diagnostics',
                    'shape_gauss4_vs_gauss8_max':1e-5},
        'model_sha256':setups[0]['model_sha256'],'eos_sha256':setups[0]['eos_sha256'],
        'setups':setups,'processes':processes,'diagnostics_by_degree':diagnostics,
        'comparisons_by_degree':comparisons,'overlap_budgets':budgets,
        'passed':bool(comparisons) and all(x['passed'] for x in comparisons.values())}


def window_report(output, task_name, detail_threshold=1e-7, edge_count=5):
    """Preserve all full-physics roots and report edge tails, never accepting a baseline.

    Native Q/E is a discovery proxy. If detail files exist, reconstruct I/Q/C
    with Gauss 4/8 for modes whose native strength fraction exceeds the specified
    margin. No finite window or single pass certifies complete tidal coupling.
    """
    import h5py
    output=Path(output).resolve(); manifest=json.loads((output/'manifest.json').read_text()); h=helpers()
    if manifest.get('scout_p_isolated'): raise ValueError('Window report requires full, not p-isolated, equations')
    if not math.isfinite(detail_threshold) or detail_threshold<0 or edge_count<1:
        raise ValueError('Invalid detail threshold or edge count')
    if task_name not in manifest['tasks']: raise KeyError(f'Unknown task {task_name}')
    for relative,digest in manifest['frozen_sha256'].items():
        if h.file_sha256(output/relative)!=digest: raise ValueError(f'Frozen input changed: {relative}')
    task=manifest['tasks'][task_name]; case=Path(task['directory']); ell=task['degree']
    if ell<2: raise ValueError('Tidal strength report requires degree >=2')
    if h.file_sha256(case/'gyre.in')!=task['inlist_sha256']: raise ValueError('Task inlist changed')
    result={'task':task_name,'degree':ell,'accepted':False,
        'scope':'Full-equation finite-window single pass; not converged or complete',
        'manifest_sha256':h.file_sha256(output/'manifest.json'),
        'bounds':manifest['frequency'],'detail_threshold':detail_threshold,'edge_count':edge_count}
    status_path=case/'status.json'
    if not status_path.is_file(): result['state']='not_started'; return result
    status=json.loads(status_path.read_text()); result['state']=status.get('state','unknown')
    result['job_id']=status.get('job_id'); result['exit_code']=status.get('exit_code')
    if status.get('state')=='empty_unvalidated' and status.get('exit_code')==0:
        if (status.get('gyre_version')!=manifest['expected_gyre_version'] or
                h.file_sha256(case/'gyre.log')!=status.get('log_sha256') or
                (case/'summary.h5').exists() or list(case.glob('detail.id*.l*.n*.h5')) or
                not gyre_log_has_closed_empty_search(case/'gyre.log',ell)):
            raise ValueError('Empty-search log changed or is incomplete')
        result.update(mode_count=0,warning='No roots found; this does not establish completeness or negligible coupling.')
        return result
    if status.get('state')!='finished_unvalidated' or status.get('exit_code')!=0:
        return result
    if status.get('gyre_version')!=manifest['expected_gyre_version']: raise ValueError('GYRE version mismatch')
    summary_path=case/'summary.h5'; log_path=case/'gyre.log'
    if h.file_sha256(summary_path)!=status['summary_sha256'] or h.file_sha256(log_path)!=status['log_sha256']:
        raise ValueError('Summary or log hash changed')
    details=status['detail_sha256']; actual={p.name for p in case.glob('detail.id*.l*.n*.h5')}
    if actual!=set(details): raise ValueError('Detail file set changed')
    for name,digest in details.items():
        if h.file_sha256(case/name)!=digest: raise ValueError(f'Detail file changed: {name}')
    if not manifest['summary_only'] and len(details)!=status['mode_count']:
        raise ValueError('Summary/detail counts differ')
    if manifest['summary_only'] and details: raise ValueError('Summary-only task unexpectedly produced details')
    summary=h.load_summary(summary_path); required=('id','l','m','n_pg','n_p','n_g','omega','E','Q')
    missing=[key for key in required if key not in summary]
    if missing: raise ValueError(f'Summary missing {missing}')
    model=output/'frozen/input_model.mesa'; norm=forcing_norm(model,ell); rows=[]; ids=set()
    lower,upper=manifest['frequency']['minimum'],manifest['frequency']['maximum']
    for i in range(len(summary['l'])):
        row={key:int(summary[key][i]) for key in ('id','l','m','n_pg','n_p','n_g')}
        if row['l']!=ell or row['m']!=0 or row['id'] in ids: raise ValueError('Unexpected degree, m, or duplicate ID')
        ids.add(row['id']); row['omega']=_real_number(summary['omega'][i],'omega')
        if not lower<=row['omega']<=upper: raise ValueError('Root outside window')
        e=_real_number(summary['E'][i],'E'); q=complex(summary['Q'][i])
        strength=native_overlap_strength(q,e); normalized=q*math.sqrt(4*math.pi/e)
        row.update(native_energy=e,native_Q_real=q.real,native_Q_imag=q.imag,
                   native_normalized_Q_real=normalized.real,native_normalized_Q_imag=normalized.imag,
                   native_strength=strength,native_strength_fraction=strength/norm)
        rows.append(row)
    rows.sort(key=lambda r:r['omega'])
    if not rows or len(rows)!=status['mode_count']: raise ValueError('Empty or incomplete summary')
    if any(b['omega']<=a['omega'] for a,b in zip(rows,rows[1:])): raise ValueError('Duplicate or unordered root frequencies')
    logged=sorted((x for x in read_root_log(log_path) if x['l']==ell),key=lambda x:x['omega'])
    diagnostics=diagnose_orders(case,ell)
    if len(logged)!=len(rows) or not diagnostics['complete_log_section']:
        raise ValueError('Root log is incomplete or mismatched')
    for row,root in zip(rows,logged):
        if (row['n_pg'],row['n_p'],row['n_g'])!=(root['n_pg'],root['n_p'],root['n_g']) or not math.isclose(row['omega'],root['omega'],rel_tol=5e-8):
            raise ValueError('Summary and stdout root identities differ')
        row['chi']=root['chi'] if math.isfinite(root['chi']) else None; row['n_iter']=root['n_iter']; row['root_quality_flag']=root['quality_flag']
        row['high_order']=None
        if details:
            matches=list(case.glob(f"detail.id{row['id']}.l{ell}.n*.h5"))
            if len(matches)!=1: raise ValueError('Missing or ambiguous detail file')
            detail=matches[0]; attrs=detail_metadata(detail)
            for key in ('l','m','n_pg','n_p','n_g'):
                if int(attrs[key])!=row[key]: raise ValueError(f'{detail}: {key} mismatch')
            if not math.isclose(_real_number(attrs['omega'],'detail omega'),row['omega'],rel_tol=1e-12,abs_tol=1e-14):
                raise ValueError(f'{detail}: omega mismatch')
            fields={'x','xi_r','xi_h','c_1','As','V_2','Gamma_1','rho','M_r','P',
                    'eul_P','lag_P','eul_Phi','deul_Phi','eul_rho'}
            with h5py.File(detail,'r') as f: absent=fields-set(f.keys())
            if absent: raise ValueError(f'{detail}: missing fields {sorted(absent)}')
            row['detail_file']=detail.name
            if row['native_strength_fraction']>=detail_threshold:
                v4=high_order_mode_integrals(detail,model,ell,4)
                v8=high_order_mode_integrals(detail,model,ell,8)
                row['high_order']=v8
                row['high_order_gauss4_8_fraction_difference']=abs(v4['strength_fraction']-v8['strength_fraction'])
    ranking=sorted(rows,key=lambda r:(r['high_order']['strength_fraction'] if r['high_order'] else r['native_strength_fraction']),reverse=True)
    result.update(state='baseline_discovery_only',summary_only=manifest['summary_only'],
        source_grid_forcing_norm_estimate=norm,mode_count=len(rows),modes=rows,
        ranked_mode_ids=[r['id'] for r in ranking],
        edge_tails={'low':rows[:edge_count],'high':rows[-edge_count:]},
        finite_window_native_strength_fraction_sum=sum(r['native_strength_fraction'] for r in rows),
        root_diagnostics=diagnostics,
        warning='Raw native strengths and finite-window sums are proxies; edge tails, other windows, convergence, and stellar-model resolution remain unverified.')
    return result


def analyze_campaign(output):
    """Assess a prepare-generated triplet without promoting it to an accepted catalog.

    Validate frozen inputs, task namelists, output checksums and all three job
    states before comparisons. A passing finite window does not prove that
    other windows or the underlying MESA mesh are converged.
    """
    output=Path(output).resolve(); manifest=json.loads((output/'manifest.json').read_text()); h=helpers()
    if manifest.get('scout_p_isolated') or manifest.get('summary_only'):
        raise ValueError('Full-mode comparison requires full equations and detail output')
    for relative,digest in manifest['frozen_sha256'].items():
        if h.file_sha256(output/relative)!=digest: raise ValueError(f'Frozen input changed: {relative}')
    reports={}; model=output/'frozen/input_model.mesa'
    for ell in manifest['degrees']:
        passes={}; failures=[]
        for pass_name in ('baseline','dense_scan','dense_grid'):
            name=f'l{ell}_{pass_name}'; task=manifest['tasks'][name]; case=Path(task['directory'])
            if h.file_sha256(case/'gyre.in') != task['inlist_sha256']:
                raise ValueError(f'{name}: inlist changed')
            status_path=case/'status.json'
            status=json.loads(status_path.read_text()) if status_path.exists() else {'state':'not_started'}
            state=status.get('state','unknown')
            entry={'state':state,'job_id':status.get('job_id'),'exit_code':status.get('exit_code')}
            passes[pass_name]=entry
            if state=='finished_unvalidated' and status.get('exit_code')==0:
                try:
                    if status.get('gyre_version') != manifest['expected_gyre_version']:
                        raise ValueError('GYRE version mismatch')
                    if h.file_sha256(case/'summary.h5')!=status['summary_sha256'] or h.file_sha256(case/'gyre.log')!=status['log_sha256']:
                        raise ValueError('Summary or log hash changed')
                    expected=status['detail_sha256']
                    actual={p.name for p in case.glob('detail.id*.l*.n*.h5')}
                    if actual!=set(expected): raise ValueError('Detail file set changed')
                    if any(h.file_sha256(case/fname)!=digest for fname,digest in expected.items()):
                        raise ValueError('Detail file hash changed')
                    import h5py
                    required_detail={'x','xi_r','xi_h','c_1','As','V_2','Gamma_1','rho','M_r','P',
                                     'eul_P','lag_P','eul_Phi','deul_Phi','eul_rho'}
                    for fname in expected:
                        with h5py.File(case/fname,'r') as detail:
                            missing=required_detail-set(detail.keys())
                        if missing: raise ValueError(f'{fname}: missing detail fields {sorted(missing)}')
                    entry['mode_count']=status['mode_count']
                    entry['order_and_root_diagnostics']=diagnose_orders(case,ell)
                except (OSError,ValueError,KeyError) as exc:
                    entry.update(state='invalid_output',error=str(exc)); failures.append(pass_name)
            elif state=='empty_unvalidated':
                try:
                    if (status.get('exit_code')!=0 or status.get('gyre_version')!=manifest['expected_gyre_version'] or
                        h.file_sha256(case/'gyre.log')!=status.get('log_sha256') or
                        (case/'summary.h5').exists() or list(case.glob('detail.id*.l*.n*.h5')) or
                        not gyre_log_has_closed_empty_search(case/'gyre.log',ell)):
                        raise ValueError('Invalid or changed empty-search record')
                except (OSError,ValueError) as exc:
                    entry.update(state='invalid_output',error=str(exc)); failures.append(pass_name)
            elif state=='finished_unvalidated':
                entry.update(state='invalid_output',error='Successful exit code is missing or nonzero')
                failures.append(pass_name)
            elif state in ('failed','failed_to_run','invalid_output') or status.get('exit_code') not in (None,0):
                failures.append(pass_name)
        report={'passes':passes,'accepted':False,
                'acceptance_note':'A finite-window numerical comparison alone does not establish spectral or physical-mesh completeness.'}
        reports[str(ell)]=report
        if failures:
            report.update(state='failed',failed_passes=failures); continue
        if any(p['state']=='empty_unvalidated' for p in passes.values()):
            report.update(state='empty_unvalidated',error='At least one pass found no roots; convergence is not established.'); continue
        if any(p['state']!='finished_unvalidated' for p in passes.values()):
            report['state']='pending'; continue
        try:
            norm=forcing_norm(model,ell) if ell>=2 else None
            a=Path(manifest['tasks'][f'l{ell}_baseline']['directory'])
            b=Path(manifest['tasks'][f'l{ell}_dense_scan']['directory'])
            c=Path(manifest['tasks'][f'l{ell}_dense_grid']['directory'])
            search=compare_passes(a,b,ell,norm,model); spatial=compare_passes(b,c,ell,norm,model)
            numerical=search['passed'] and spatial['passed']
            report.update(state='numerically_converged_unaccepted' if numerical else 'numerical_checks_failed',
                          search=search,spatial=spatial)
        except (OSError,ValueError,KeyError,IndexError) as exc:
            report.update(state='numerical_checks_failed',error=str(exc))
    return {'scope':'Finite full-equation windows only; no output is implicitly accepted',
            'manifest_sha256':h.file_sha256(output/'manifest.json'),'degrees':reports,
            'criteria':{'relative_frequency':1e-5,'fraction_of_local_gap':0.01,
                        'shape_distance_gauss8':1e-3,'shape_gauss4_vs_gauss8':1e-5,
                        'strength_fraction':'1e-4 * max(s_A, s_B, 1e-6)'},
            'accepted':False}


def root_comparison_physics(manifest, task):
    """Check full oscillation terms and return comparable physics namelists."""
    path=Path(manifest['tasks'][task]['directory'])/'gyre.in'
    text=path.read_text()
    def group(name):
        matches=re.findall(r'(?is)&'+re.escape(name)+r'\b(.*?)/',text)
        if len(matches)!=1: raise ValueError(f'{path}: expected one &{name} group')
        return [re.sub(r'\s+','',line.split('!')[0]).lower() for line in matches[0].splitlines()
                if line.split('!')[0].strip()]
    osc=group('osc'); variables=[line for line in osc if line.startswith('variables_set=')]
    if len(variables)!=1 or variables[0].split('=',1)[1].strip("'\"").upper()!=manifest.get('variables_set','GYRE'):
        raise ValueError(f'{path}: oscillation variables do not match manifest')
    for key in ('alpha_pi','alpha_gam','alpha_grv'):
        values=[line.split('=',1)[1].rstrip(',') for line in osc if line.startswith(key+'=')]
        if len(values)!=1 or float(values[0].replace('d','e'))!=1.:
            raise ValueError(f'{path}: {key} must be explicitly 1 for full-physics comparison')
    return {'osc':sorted(line for line in osc if not line.startswith('variables_set=')),
            'rot':sorted(group('rot')),'constants':sorted(group('constants')),
            'mode':sorted(group('mode'))}


def compare_root_campaigns(left_campaign, left_task, right_campaign, right_task):
    """Compare completed full-physics tasks without treating n_pg as a unique key.

    Inputs and every output hash are verified by window_report. The comparison
    is explicitly diagnostic: matching roots cannot establish missing roots or
    supersede the original order-based acceptance report.
    """
    from pathlib import Path
    import numpy as np
    import scipy
    h=helpers(); left_dir=Path(left_campaign).resolve(); right_dir=Path(right_campaign).resolve()
    lm=json.loads((left_dir/'manifest.json').read_text()); rm=json.loads((right_dir/'manifest.json').read_text())
    for manifest in (lm,rm):
        if manifest.get('summary_only') or manifest.get('scout_p_isolated'):
            raise ValueError('Root comparison needs full-physics detailed modes')
    for key in ('frequency','matrix_type','diff_scheme','expected_gyre_version','sdk_root'):
        if lm.get(key)!=rm.get(key): raise ValueError(f'Campaign {key} differs')
    for name in ('frozen/input_model.mesa','frozen/pulse_extras.dat','frozen/gyre','frozen/lib/libgyre.so','frozen/lib/libforum.so'):
        if lm['frozen_sha256'].get(name)!=rm['frozen_sha256'].get(name) or name not in lm['frozen_sha256']:
            raise ValueError(f'Campaign frozen input differs or is missing: {name}')
    if left_task not in lm['tasks'] or right_task not in rm['tasks']: raise KeyError('Unknown task')
    if root_comparison_physics(lm,left_task)!=root_comparison_physics(rm,right_task):
        raise ValueError('Full oscillation, rotation, constants or mode settings differ')
    ell=lm['tasks'][left_task]['degree']
    if rm['tasks'][right_task]['degree']!=ell: raise ValueError('Campaign degrees differ')
    # An infinite threshold is disallowed by window_report; max-float avoids
    # redundant Q integration while it verifies inputs, details and root logs.
    a=window_report(left_dir,left_task,detail_threshold=sys.float_info.max)
    b=window_report(right_dir,right_task,detail_threshold=sys.float_info.max)
    if a['state']!='baseline_discovery_only' or b['state']!='baseline_discovery_only':
        raise ValueError(f'Tasks are not both completed: {a["state"]}, {b["state"]}')
    def adapt(report,manifest,task):
        case=Path(manifest['tasks'][task]['directory']); rows=[]
        for row in report['modes']:
            data={key:row[key] for key in ('id','l','n_pg','n_p','n_g','omega')}
            data.update(detail=str(case/row['detail_file']),strength=row['native_strength'],
                        root={'quality_flag':row['root_quality_flag']})
            rows.append(data)
        return rows
    result=compare_unique_roots(adapt(a,lm,left_task),adapt(b,rm,right_task),left_dir/'frozen/input_model.mesa',ell)
    result.update(left={'campaign':str(left_dir),'task':left_task,'manifest_sha256':h.file_sha256(left_dir/'manifest.json'),
                        'variables_set':lm.get('variables_set','GYRE'),'weights':lm['tasks'][left_task]['weights'],
                        'root_diagnostics':a['root_diagnostics']},
                  right={'campaign':str(right_dir),'task':right_task,'manifest_sha256':h.file_sha256(right_dir/'manifest.json'),
                         'variables_set':rm.get('variables_set','GYRE'),'weights':rm['tasks'][right_task]['weights'],
                         'root_diagnostics':b['root_diagnostics']},
                  shared_model_sha256=lm['frozen_sha256']['frozen/input_model.mesa'],
                  analysis_provenance={'module_sha256':h.file_sha256(Path(__file__).resolve()),
                        'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__})
    return result


def adjacent_orthogonality(campaign, task_name):
    """Diagnose every adjacent pair of found roots using the mass scalar product.

    The modes are sorted by frequency, keeping distinct IDs even when n_pg
    repeats. For the existing phase-aligned normalized distance d, the
    normalized absolute inner product is 1-d**2/2. The scalar product is
    integral rho*x**2*(conj(xi_r,a)*xi_r,b+l(l+1)*conj(xi_h,a)*xi_h,b) dx.
    Gauss 4/8 on one-sided cubic eigenfunctions measures quadrature sensitivity.
    This is a neighboring-pair diagnostic, not a complete Gram matrix, root
    completeness proof, or a catalogue acceptance test.
    """
    import numpy as np
    import scipy
    campaign=Path(campaign).expanduser().resolve(); h=helpers()
    manifest=json.loads((campaign/'manifest.json').read_text())
    if manifest.get('summary_only') or manifest.get('scout_p_isolated'):
        raise ValueError('Adjacent orthogonality requires full-equation detailed modes')
    physics=root_comparison_physics(manifest,task_name)
    if physics['rot']: raise ValueError('Adjacent orthogonality requires an empty, nonrotating &rot group')
    report=window_report(campaign,task_name,detail_threshold=sys.float_info.max)
    if report['state']!='baseline_discovery_only':
        raise ValueError(f'Task is not completed: {report["state"]}')
    case=Path(manifest['tasks'][task_name]['directory'])
    status=json.loads((case/'status.json').read_text())
    rows=sorted(report['modes'],key=lambda row:row['omega']); pairs=[]
    identity_keys=('id','l','n_pg','n_p','n_g','omega','detail_file','root_quality_flag')
    _segments.cache_clear()
    try:
        for left,right in zip(rows,rows[1:]):
            distances={order:cubic_eigenfunction_distance(case/left['detail_file'],
                        case/right['detail_file'],report['degree'],order) for order in (4,8)}
            raw={order:1-distance**2/2 for order,distance in distances.items()}
            if any(not math.isfinite(v) or v < -1e-12 or v > 1+1e-12 for v in raw.values()):
                raise ValueError('Invalid normalized inner product inferred from shape distance')
            inner={order:min(1.,max(0.,v)) for order,v in raw.items()}
            pairs.append({'left':{key:left[key] for key in identity_keys},
                          'right':{key:right[key] for key in identity_keys},
                          'distance_gauss4':distances[4],'distance_gauss8':distances[8],
                          'normalized_absolute_inner_gauss4':inner[4],
                          'normalized_absolute_inner_gauss8':inner[8],
                          'raw_distance_inversion_gauss4':raw[4],'raw_distance_inversion_gauss8':raw[8],
                          'quadrature_difference':abs(inner[8]-inner[4])})
    finally:
        _segments.cache_clear()
    return {'created_utc':utc(),'campaign':str(campaign),'task':task_name,'degree':report['degree'],
            'scope':'Every adjacent found-root pair by frequency; not a complete Gram matrix or completeness proof',
            'accepted':False,'mode_count':len(rows),'pair_count':len(pairs),'pairs':pairs,
            'maximum_absolute_inner_gauss8':max((p['normalized_absolute_inner_gauss8'] for p in pairs),default=None),
            'maximum_quadrature_difference':max((p['quadrature_difference'] for p in pairs),default=None),
            'frequency':manifest['frequency'],'weights':manifest['tasks'][task_name]['weights'],
            'root_diagnostics':report['root_diagnostics'],
            'roundoff_policy':'Distance inversion outside [0,1] by at most 1e-12 is clipped; raw values retained',
            'source_sha256':{'manifest':h.file_sha256(campaign/'manifest.json'),
                             'status':h.file_sha256(case/'status.json'),
                             'inlist':manifest['tasks'][task_name]['inlist_sha256'],
                             'summary':status['summary_sha256'],'log':status['log_sha256'],
                             'details':status['detail_sha256'],'frozen':manifest['frozen_sha256']},
            'analysis_provenance':{'module_sha256':h.file_sha256(Path(__file__).resolve()),
                                   'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__}}


def main():
    p=argparse.ArgumentParser(description=__doc__); subs=p.add_subparsers(dest='command',required=True)
    q=subs.add_parser('prepare')
    for flag in ('output','model','eos','gyre-executable','sdk-root'): q.add_argument('--'+flag,required=True)
    q.add_argument('--python', default=sys.executable)
    q.add_argument('--freq-min',type=float,required=True); q.add_argument('--freq-max',type=float,required=True)
    q.add_argument('--degrees',type=int,nargs='+',required=True); q.add_argument('--n-freq',type=int,default=3000)
    q.add_argument('--partition',default='typhon'); q.add_argument('--cpus',type=int,default=8)
    q.add_argument('--memory',default='32G'); q.add_argument('--walltime',default='24:00:00')
    q.add_argument('--summary-only',action='store_true'); q.add_argument('--scout',action='store_true')
    q.add_argument('--baseline-only',action='store_true')
    q.add_argument('--weights',type=float,nargs=3,default=(10.,2.,10.), metavar=('W_OSC','W_EXP','W_CTR'))
    q.add_argument('--diff-scheme',choices=['COLLOC_GL4','COLLOC_GL6'],default='COLLOC_GL4')
    q.add_argument('--matrix-type',choices=['BAND','BLOCK'],default='BAND')
    q.add_argument('--dx-min',type=float,default=None,
                   help='Minimum dimensionless grid spacing; omitted means the GYRE default')
    q=subs.add_parser('plan-intermediate'); q.add_argument('--scouts',required=True); q.add_argument('--output',required=True)
    q.add_argument('--fraction-floor',type=float,default=1e-6)
    q=subs.add_parser('prepare-intermediate')
    for flag in ('plan-file','output','gyre-executable','sdk-root'): q.add_argument('--'+flag,required=True)
    q.add_argument('--python',default=sys.executable); q.add_argument('--partition',default='typhon')
    q.add_argument('--cpus',type=int,default=8); q.add_argument('--walltime',default='06:00:00')
    q.add_argument('--concurrency-per-group',type=int,default=3)
    q.add_argument('--window-ids',nargs='+',help='Explicit planned window IDs for a follow-up batch')
    for name in ('submit-intermediate','inspect-intermediate'): subs.add_parser(name).add_argument('output')
    q=subs.add_parser('report-intermediate'); q.add_argument('output'); q.add_argument('--scheduler',action='store_true')
    q=subs.add_parser('run-intermediate-item'); q.add_argument('output'); q.add_argument('group_name')
    q=subs.add_parser('prepare-scouts')
    for flag in ('output','gyre-executable','sdk-root'): q.add_argument('--'+flag,required=True)
    q.add_argument('--catalog',default=str(ROOT/'mesa/red_giant/models/catalog.json'))
    q.add_argument('--python',default=sys.executable)
    q.add_argument('--freq-min',type=float,default=0.1); q.add_argument('--freq-max',type=float,default=80.)
    q.add_argument('--n-freq',type=int,default=2000); q.add_argument('--degrees',type=int,nargs='+',default=[2])
    q.add_argument('--weights',type=float,nargs=3,default=(10.,2.,10.),metavar=('W_OSC','W_EXP','W_CTR'))
    q.add_argument('--diff-scheme',choices=['COLLOC_GL4','COLLOC_GL6'],default='COLLOC_GL4')
    q.add_argument('--partition',default='typhon'); q.add_argument('--cpus',type=int,default=8)
    q.add_argument('--memory',default='16G'); q.add_argument('--walltime',default='02:00:00'); q.add_argument('--concurrency',type=int,default=12)
    q=subs.add_parser('submit'); q.add_argument('output'); q.add_argument('--tasks',nargs='+')
    for name in ('inspect','submit-scouts','run-scout-task'): subs.add_parser(name).add_argument('output')
    q=subs.add_parser('run-task'); q.add_argument('output'); q.add_argument('name')
    q=subs.add_parser('compare-roots'); q.add_argument('--left-campaign',required=True); q.add_argument('--left-task',required=True)
    q.add_argument('--right-campaign',required=True); q.add_argument('--right-task',required=True); q.add_argument('--output',required=True)
    q=subs.add_parser('window-report'); q.add_argument('--campaign',required=True); q.add_argument('--task',required=True); q.add_argument('--output',required=True)
    q.add_argument('--detail-threshold',type=float,default=1e-7); q.add_argument('--edge-count',type=int,default=5)
    q=subs.add_parser('adjacent-orthogonality'); q.add_argument('--campaign',required=True); q.add_argument('--task',required=True); q.add_argument('--output',required=True)
    q=subs.add_parser('analyze-campaign'); q.add_argument('--campaign',required=True); q.add_argument('--output',required=True)
    q=subs.add_parser('scout-report'); q.add_argument('--scouts',required=True); q.add_argument('--output',required=True)
    q.add_argument('--fraction-floor',type=float,default=1e-6); q.add_argument('--half-neighbor-fraction',type=float,default=0.2)
    q.add_argument('--min-wkb-g-modes',type=float,default=5.); q.add_argument('--scan-points-per-g-mode',type=float,default=10.)
    q=subs.add_parser('analyze'); q.add_argument('--baseline',required=True); q.add_argument('--search-refined',required=True); q.add_argument('--spatial-refined',required=True); q.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='prepare':
        values=vars(a).copy(); values.pop('command'); print(json.dumps(prepare(**values),indent=2))
    elif a.command=='plan-intermediate':
        dest=Path(a.output).expanduser().resolve()
        if dest.exists(): raise FileExistsError(dest)
        if not dest.parent.is_dir(): raise FileNotFoundError(dest.parent)
        result=plan_intermediate_degrees(a.scouts,a.fraction_floor); write_json(dest,result)
        print(json.dumps({'output':str(dest),'pairs':len(result['pairs']),'windows':len(result['windows']),
                          'initial_windows':sum(w['initial'] for w in result['windows']), 'accepted':False},indent=2))
    elif a.command=='prepare-intermediate':
        values=vars(a).copy(); values.pop('command'); result=prepare_intermediate_batch(**values)
        print(json.dumps({'output':result['output'],'prepared_windows':result['prepared_windows'],
                          'planned_windows':result['planned_windows'],'accepted':False},indent=2))
    elif a.command=='submit-intermediate': submit_intermediate_batch(a.output)
    elif a.command=='inspect-intermediate': print(json.dumps(inspect_intermediate_batch(a.output),indent=2))
    elif a.command=='report-intermediate':
        result=report_intermediate_batch(a.output,a.scheduler)
        print(json.dumps({'output':str(Path(a.output).resolve()/'batch_report.json'),
                          'states':result['local_status']['states'],'accepted':False},indent=2))
    elif a.command=='run-intermediate-item':
        data=run_intermediate_item(a.output,a.group_name); print(json.dumps(data,indent=2)); return 0 if data['state'] in ('finished_unvalidated','empty_unvalidated') else 1
    elif a.command=='prepare-scouts':
        values=vars(a).copy(); values.pop('command'); print(json.dumps(prepare_scouts(**values),indent=2))
    elif a.command=='submit-scouts': submit_scouts(a.output)
    elif a.command=='run-scout-task':
        data=run_scout_task(a.output); print(json.dumps(data,indent=2)); return 0 if data['state'] in ('finished_unvalidated','empty_unvalidated') else 1
    elif a.command=='submit': submit(a.output,a.tasks)
    elif a.command=='inspect': print(json.dumps(inspect(a.output),indent=2))
    elif a.command=='compare-roots':
        dest=Path(a.output).expanduser().resolve()
        if dest.exists(): raise FileExistsError(dest)
        if not dest.parent.is_dir(): raise FileNotFoundError(dest.parent)
        result=compare_root_campaigns(a.left_campaign,a.left_task,a.right_campaign,a.right_task); write_json(dest,result)
        print(json.dumps({'output':str(dest),'matched':len(result['matched']),'accepted':False,
                          'diagnostic_checks_pass':result['diagnostic_checks_pass']},indent=2))
    elif a.command=='window-report':
        dest=Path(a.output).expanduser().resolve()
        if dest.exists(): raise FileExistsError(dest)
        if not dest.parent.is_dir(): raise FileNotFoundError(dest.parent)
        result=window_report(a.campaign,a.task,a.detail_threshold,a.edge_count); write_json(dest,result)
        print(json.dumps({'output':str(dest),'state':result['state'],'modes':result.get('mode_count')},indent=2))
    elif a.command=='adjacent-orthogonality':
        dest=Path(a.output).expanduser().resolve()
        if dest.exists(): raise FileExistsError(dest)
        if not dest.parent.is_dir(): raise FileNotFoundError(dest.parent)
        result=adjacent_orthogonality(a.campaign,a.task); write_json(dest,result)
        print(json.dumps({'output':str(dest),'modes':result['mode_count'],'pairs':result['pair_count'],
                          'maximum_absolute_inner_gauss8':result['maximum_absolute_inner_gauss8'],
                          'maximum_quadrature_difference':result['maximum_quadrature_difference'],
                          'accepted':False},indent=2))
    elif a.command=='analyze-campaign':
        dest=Path(a.output).expanduser().resolve()
        if dest.exists(): raise FileExistsError(dest)
        if not dest.parent.is_dir(): raise FileNotFoundError(dest.parent)
        result=analyze_campaign(a.campaign); write_json(dest,result)
        print(json.dumps({'output':str(dest),'states':{k:v['state'] for k,v in result['degrees'].items()}},indent=2))
    elif a.command=='scout-report':
        dest=Path(a.output).expanduser().resolve()
        if dest.exists(): raise FileExistsError(dest)
        if not dest.parent.is_dir(): raise FileNotFoundError(dest.parent)
        result=scout_report(a.scouts,a.fraction_floor,a.half_neighbor_fraction,a.min_wkb_g_modes,a.scan_points_per_g_mode)
        write_json(dest,result)
        print(json.dumps({'output':str(dest),'job_state_counts':result['job_state_counts']},indent=2))
    elif a.command=='analyze':
        dest=Path(a.output).expanduser().resolve()
        if dest.exists(): raise FileExistsError(dest)
        if not dest.parent.is_dir(): raise FileNotFoundError(dest.parent)
        result=analyze_pilot(a.baseline,a.search_refined,a.spatial_refined)
        write_json(dest,result); print(json.dumps(result,indent=2))
    else:
        data=run_task(a.output,a.name); print(json.dumps(data,indent=2)); return 0 if data['state'] in ('finished_unvalidated','empty_unvalidated') else 1
    return 0


if __name__=='__main__': sys.exit(main())
