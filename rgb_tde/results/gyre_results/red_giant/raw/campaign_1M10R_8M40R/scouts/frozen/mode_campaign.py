#!/usr/bin/env python3
"""Prepare finite-band GYRE mode-search and convergence jobs.

The caller must supply the frequency interval in dimensionless angular units
omega/sqrt(G M/R**3). For an exploratory pilot, e.g.::

    python scripts/run_gyre/pipeline/mode_campaign.py prepare \
      --model mesa/red_giant/models/8M_40R/8M_40R.mesa \
      --eos mesa/red_giant/models/8M_40R/pulse_extras.dat \
      --output results/run_gyre/red_giant_l8/PILOT \
      --gyre-executable "$GYRE_DIR/bin/gyre" --sdk-root "$MESASDK_ROOT" \
      --freq-min 30 --freq-max 40 --degrees 0 2 8 --n-freq 3000
    python scripts/run_gyre/pipeline/mode_campaign.py submit results/run_gyre/red_giant_l8/PILOT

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
                 diff_scheme='COLLOC_GL4', matrix_type='BAND', model_filename='../../frozen/input_model.mesa'):
    """GYRE 7.2 full equations by default; p-isolated scout is explicitly labeled."""
    if degree < 0 or not (0 < freq_min < freq_max) or n_freq < 2:
        raise ValueError('Require l >= 0, 0 < frequency_min < frequency_max, and n_freq >= 2')
    if not all(math.isfinite(x) and x > 0 for x in (freq_min, freq_max, *weights)):
        raise ValueError('Frequencies and grid weights must be finite and positive')
    if diff_scheme not in ('COLLOC_GL4','COLLOC_GL6') or matrix_type != 'BAND':
        raise ValueError('Require COLLOC_GL4 or COLLOC_GL6 and BAND matrix')
    if any(c in model_filename for c in ("'", '\n', '\r')):
        raise ValueError('Unsafe model filename')
    pi = 0 if scout else 1
    detail = '' if summary_only else """  detail_template = 'detail.id%id.l%l.n%n.h5'
  detail_item_list = 'id,l,m,n_pg,n_p,n_g,omega,x,xi_r,xi_h,c_1,As,V_2,Gamma_1,rho,M_r,P,eul_P,lag_P,eul_Phi,deul_Phi,eul_rho'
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
/
&ad_output
  summary_file = 'summary.h5'
  summary_item_list = 'id,l,m,n_pg,n_p,n_g,omega,omega_int,freq,E_norm,E,Q,M_star,R_star'
{detail}  freq_units = 'NONE'
/
&nad_output
/
"""


def prepare(output, model, eos, gyre_executable, sdk_root, python, freq_min, freq_max,
            degrees, n_freq=3000, partition='typhon', cpus=8, memory='32G',
            walltime='24:00:00', summary_only=False, scout=False,
            weights=(10.,2.,10.), diff_scheme='COLLOC_GL4', matrix_type='BAND'):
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
        render_input(ell, freq_min, freq_max, n_freq, weights, summary_only, scout, diff_scheme, matrix_type)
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
        for pass_name, samples, grid_weights in [('baseline', n_freq, weights),
                                             ('dense_scan', 2*n_freq, weights),
                                             ('dense_grid', 2*n_freq, tuple(2*x for x in weights))]:
            name = f'l{ell}_{pass_name}'
            case = output/'tasks'/name; case.mkdir(parents=True)
            inlist = case/'gyre.in'
            inlist.write_text(render_input(ell, freq_min, freq_max, samples, grid_weights, summary_only, scout, diff_scheme, matrix_type))
            tasks[name] = {'degree': ell, 'pass': pass_name, 'directory': str(case),
                           'n_freq': samples, 'weights': grid_weights, 'inlist_sha256': h.file_sha256(inlist)}
    manifest = {'created_utc': utc(), 'purpose': 'exploratory finite-band convergence pilot; not a complete tidal catalogue',
        'model_source': str(model), 'model_sha256': h.file_sha256(model), 'eos_source': str(eos),
        'eos_sha256': h.file_sha256(eos), 'paired_points': points, 'output': str(output),
        'gyre_executable_source': str(exe), 'gyre_directory': str(gyre_dir), 'sdk_root': str(sdk),
        'python': str(python), 'python_version': sys.version, 'expected_gyre_version': '7.2.1',
        'frequency': {'minimum': freq_min, 'maximum': freq_max, 'units': 'NONE', 'grids': ['LINEAR','INVERSE']},
        'degrees': degrees, 'm': 0, 'diff_scheme':diff_scheme, 'matrix_type':matrix_type, 'scout_p_isolated': scout, 'summary_only': summary_only,
        'acceptance': {'frequency_relative': 1e-5, 'frequency_local_gap_fraction': 0.01,
                       'eigenfunction_L2': 1e-3, 'root_chi_provisional': 1e-8, 'root_n_iter_max': 20},
        'slurm': {'partition': partition, 'cpus': cpus, 'memory': memory, 'walltime': walltime},
        'frozen_sha256': frozen_hash, 'tasks': tasks}
    write_json(output/'manifest.json', manifest)
    return manifest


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
    try:
        with (case/'gyre.log').open('x') as log:
            run = subprocess.run(['bash','-c', 'source "$MESASDK_ROOT/bin/mesasdk_init.sh" && export LD_LIBRARY_PATH="$MODE_CAMPAIGN_LIB:${LD_LIBRARY_PATH:-}" && exec "$MODE_CAMPAIGN_EXE" gyre.in'], cwd=case, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        status['exit_code'] = run.returncode
        version = h._extract_gyre_version(case/'gyre.log')
        status['gyre_version'] = version
        if run.returncode: raise RuntimeError(f'GYRE exited with status {run.returncode}')
        if not version or not version.startswith(manifest['expected_gyre_version']):
            raise ValueError(f'Unexpected GYRE version: {version}')
        summary = h.load_summary(case/'summary.h5')
        required = ('id','l','m','n_pg','n_p','n_g','omega','E','Q')
        missing = [key for key in required if key not in summary]
        if missing: raise ValueError(f'Summary missing {missing}')
        count = len(summary['l']); details = list(case.glob('detail.id*.l*.n*.h5'))
        if count < 1: raise ValueError('No modes in summary')
        if not manifest['summary_only'] and len(details) != count:
            raise ValueError(f'{count} modes but {len(details)} detail files')
        status.update(state='finished_unvalidated', mode_count=count, detail_count=len(details),
                      summary_sha256=h.file_sha256(case/'summary.h5'))
    except Exception as exc:
        status.update(state='failed', error=str(exc))
    status['finished_utc'] = utc(); write_json(status_file, status)
    return status


def submit(output):
    output = Path(output).resolve(); manifest = json.loads((output/'manifest.json').read_text())
    for name, task in manifest['tasks'].items():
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
                   freq_min=0.1, freq_max=80., n_freq=2000, degrees=tuple(range(2,9)),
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


def compare_passes(left, right, degree=None, norm=None):
    """Compare matched physical roots. Missing modes and order gaps remain failures."""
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
        comparison.append({'l':key[0],'n_pg':key[1],'omega_a':x['omega'],'omega_b':y['omega'],
          'frequency_relative_difference':delta/max(abs(x['omega']),abs(y['omega'])),
          'frequency_difference_over_local_gap':delta/local if local and local>0 else None,
          'shape_distance':max(distance,distance_pchip),'shape_distance_linear':distance,
          'shape_distance_pchip':distance_pchip,'strength_a':x['strength'],'strength_b':y['strength'],
          'root_flag_a':x['root']['quality_flag'],'root_flag_b':y['root']['quality_flag']})
        if norm is not None:
            sa,sb=x['strength']/norm,y['strength']/norm
            comparison[-1].update(strength_fraction_a=sa,strength_fraction_b=sb,
                strength_fraction_difference=abs(sa-sb),
                strength_converged=abs(sa-sb)<=1e-4*max(sa,sb,1e-6))
    partial=any(row.get('partial',False) for row in a+b)
    criteria=bool(keys) and am.keys()==bm.keys() and not any(gaps_a.values()) and not any(gaps_b.values())
    criteria=criteria and all(c['frequency_relative_difference']<=1e-5 and
        c['frequency_difference_over_local_gap'] is not None and
        c['frequency_difference_over_local_gap']<=0.01 and c['shape_distance']<=1e-3 and
        not c['root_flag_a'] and not c['root_flag_b'] and c.get('strength_converged',True) for c in comparison)
    return {'partial':partial, 'available_roots_numerically_pass':criteria,
            'missing_from_left':[list(k) for k in sorted(bm.keys()-am.keys())],
            'missing_from_right':[list(k) for k in sorted(am.keys()-bm.keys())],
            'order_gaps_left':gaps_a,'order_gaps_right':gaps_b,'modes':comparison,
            'passed':criteria and not partial}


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
            search=compare_passes(directories[0],directories[1],ell,norm)
            spatial=compare_passes(directories[1],directories[2],ell,norm)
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
                    'interpolation':'both linear and PCHIP within each discontinuity segment'},
        'model_sha256':setups[0]['model_sha256'],'eos_sha256':setups[0]['eos_sha256'],
        'setups':setups,'processes':processes,'diagnostics_by_degree':diagnostics,
        'comparisons_by_degree':comparisons,'overlap_budgets':budgets,
        'passed':bool(comparisons) and all(x['passed'] for x in comparisons.values())}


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
    q.add_argument('--weights',type=float,nargs=3,default=(10.,2.,10.), metavar=('W_OSC','W_EXP','W_CTR'))
    q.add_argument('--diff-scheme',choices=['COLLOC_GL4','COLLOC_GL6'],default='COLLOC_GL4')
    q.add_argument('--matrix-type',choices=['BAND'],default='BAND')
    q=subs.add_parser('prepare-scouts')
    for flag in ('output','gyre-executable','sdk-root'): q.add_argument('--'+flag,required=True)
    q.add_argument('--catalog',default=str(ROOT/'mesa/red_giant/models/catalog.json'))
    q.add_argument('--python',default=sys.executable)
    q.add_argument('--freq-min',type=float,default=0.1); q.add_argument('--freq-max',type=float,default=80.)
    q.add_argument('--n-freq',type=int,default=2000); q.add_argument('--degrees',type=int,nargs='+',default=list(range(2,9)))
    q.add_argument('--weights',type=float,nargs=3,default=(10.,2.,10.),metavar=('W_OSC','W_EXP','W_CTR'))
    q.add_argument('--diff-scheme',choices=['COLLOC_GL4','COLLOC_GL6'],default='COLLOC_GL4')
    q.add_argument('--partition',default='typhon'); q.add_argument('--cpus',type=int,default=8)
    q.add_argument('--memory',default='16G'); q.add_argument('--walltime',default='02:00:00'); q.add_argument('--concurrency',type=int,default=12)
    for name in ('submit','inspect','submit-scouts','run-scout-task'): subs.add_parser(name).add_argument('output')
    q=subs.add_parser('run-task'); q.add_argument('output'); q.add_argument('name')
    q=subs.add_parser('analyze'); q.add_argument('--baseline',required=True); q.add_argument('--search-refined',required=True); q.add_argument('--spatial-refined',required=True); q.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='prepare':
        values=vars(a).copy(); values.pop('command'); print(json.dumps(prepare(**values),indent=2))
    elif a.command=='prepare-scouts':
        values=vars(a).copy(); values.pop('command'); print(json.dumps(prepare_scouts(**values),indent=2))
    elif a.command=='submit-scouts': submit_scouts(a.output)
    elif a.command=='run-scout-task':
        data=run_scout_task(a.output); print(json.dumps(data,indent=2)); return 0 if data['state']=='finished_unvalidated' else 1
    elif a.command=='submit': submit(a.output)
    elif a.command=='inspect': print(json.dumps(inspect(a.output),indent=2))
    elif a.command=='analyze':
        dest=Path(a.output).expanduser().resolve()
        if dest.exists(): raise FileExistsError(dest)
        if not dest.parent.is_dir(): raise FileNotFoundError(dest.parent)
        result=analyze_pilot(a.baseline,a.search_refined,a.spatial_refined)
        write_json(dest,result); print(json.dumps(result,indent=2))
    else:
        data=run_task(a.output,a.name); print(json.dumps(data,indent=2)); return 0 if data['state']=='finished_unvalidated' else 1
    return 0


if __name__=='__main__': sys.exit(main())
