#!/usr/bin/env python3
"""Prepare, submit, and inspect isolated MESA radius-target runs.

Input: unmodified inlists and a compiled MESA work directory. Output: a fresh
run directory containing frozen inputs, per-case logs and JSON status. Example:
python scripts/redgiant_runs/pipeline/redgiant_runs.py prepare --output results/redgiant_runs/20261116T120000Z --mesa-dir "$MESA_DIR" --sdk-root "$MESASDK_ROOT" --template mesa/red_giant
python scripts/redgiant_runs/pipeline/redgiant_runs.py submit results/redgiant_runs/20261116T120000Z
python scripts/redgiant_runs/pipeline/redgiant_runs.py inspect results/redgiant_runs/20261116T120000Z
"""
import argparse
import datetime as dt
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import struct
import sys

ROOT = Path(__file__).resolve().parents[3]
NAMES = ('1M_10R', '1M_40R', '1M_logR1p6', '3M_40R', '3M_logR1p6',
         '5M_40R', '5M_logR1p6', '8M_40R', '8M_logR1p6')


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def inlist_parameters(path):
    """Read the scalar controls needed for identifying and validating these runs."""
    text = Path(path).read_text()
    def scalar(name):
        pattern = r'(?im)^\s*' + re.escape(name) + r'\s*=\s*([^!\s,]+)'
        found = re.findall(pattern, text)
        if len(found) != 1:
            raise ValueError(f'{path}: expected exactly one active {name}')
        value = float(found[0].replace('D', 'e').replace('d', 'e'))
        if not math.isfinite(value):
            raise ValueError(f'{path}: nonfinite {name}')
        return value
    keys = ('initial_mass', 'initial_y', 'initial_z', 'log_Rsurf_upper_limit',
            'when_to_stop_rtol', 'when_to_stop_atol', 'x_ctrl(1)')
    values = {key: scalar(key) for key in keys}
    logical = re.findall(r'(?im)^\s*x_logical_ctrl\s*\(1\)\s*=\s*([^!\s,]+)', text)
    if len(logical) != 1 or logical[0].lower() != '.true.' or values['x_ctrl(1)'] != values['log_Rsurf_upper_limit']:
        raise ValueError(f'{path}: radius guard is disabled or target differs from native limit')
    if values['initial_mass'] <= 0 or values['when_to_stop_rtol'] < 0 or values['when_to_stop_atol'] < 0:
        raise ValueError(f'{path}: invalid mass or tolerance')
    return values


def prepare(output, input_dir, template, mesa_dir, sdk_root, python, partition='typhon',
            cpus=8, memory='16G', walltime='24:00:00', termination='log_Rsurf_upper_limit'):
    """Snapshot all inputs once; refuse to reuse an existing output directory."""
    output = Path(output).expanduser().resolve()
    input_dir, template = Path(input_dir).expanduser().resolve(), Path(template).expanduser().resolve()
    mesa_dir, sdk_root, python = (Path(p).expanduser().resolve() for p in (mesa_dir, sdk_root, python))
    if cpus < 1 or not partition or not memory or not walltime or not termination:
        raise ValueError('Invalid Slurm settings or termination code')
    sources = [input_dir / n for n in NAMES]
    files = [template / 'star', template / 'inlist', template / 'inlist_pgstar',
             template / 'src' / 'run_star_extras.f90', template / 'src' / 'run.f90',
             template / 'make' / 'makefile', template / 'mk']
    for path in sources + files + [sdk_root / 'bin' / 'mesasdk_init.sh', python]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not (mesa_dir / 'star').is_dir():
        raise ValueError(f'Invalid MESA_DIR: {mesa_dir}')
    if not os.access(files[0], os.X_OK) or not os.access(python, os.X_OK):
        raise ValueError('MESA executable and Python must be executable')
    parameters = {p.name: inlist_parameters(p) for p in sources}
    output.mkdir(parents=True, exist_ok=False)
    frozen = output / 'frozen'
    frozen.mkdir()
    (frozen / 'src').mkdir()
    for path, dest in [(files[0], frozen / 'star'), (files[1], frozen / 'inlist'),
                       (files[2], frozen / 'inlist_pgstar'), (files[3], frozen / 'src' / files[3].name),
                       (files[4], frozen / 'src' / 'run.f90'), (files[5], frozen / 'makefile'),
                       (files[6], frozen / 'mk'), (Path(__file__).resolve(), frozen / 'redgiant_runs.py')]:
        shutil.copy2(path, dest)
    (frozen / 'star').chmod(0o555)
    cases = {}
    for source in sources:
        case = output / 'cases' / source.name
        case.mkdir(parents=True)
        shutil.copy2(source, case / 'inlist_project')
        shutil.copy2(frozen / 'inlist', case / 'inlist')
        shutil.copy2(frozen / 'inlist_pgstar', case / 'inlist_pgstar')
        (case / 'star').symlink_to('../../frozen/star')
        cases[source.name] = {'source': str(source), 'sha256': digest(source),
                              'directory': str(case), 'parameters': parameters[source.name]}
    manifest = {'created_utc': utc(), 'output': str(output), 'input_dir': str(input_dir),
                'template': str(template), 'mesa_dir': str(mesa_dir),
                'mesa_version': (mesa_dir / 'data/version_number').read_text().strip()
                    if (mesa_dir / 'data/version_number').is_file() else None,
                'sdk_root': str(sdk_root),
                'python': str(python), 'python_version': sys.version,
                'slurm': {'partition': partition, 'cpus': cpus, 'memory': memory, 'walltime': walltime},
                'expected_termination': termination,
                'frozen_sha256': {str(p.relative_to(output)): digest(p) for p in frozen.rglob('*') if p.is_file()},
                'cases': cases}
    save_json(output / 'manifest.json', manifest)
    return manifest


def photo_metadata_6d0b(path):
    """Read only the supported 6d0b0f2 photo layout, never construct a photo.

    Offsets/record order come from that revision's star/private/photo_out.f90.
    This focused restart pilot uses its original binary and extras (no extra
    work arrays). Reject other layouts instead of guessing their contents.
    """
    records=[]
    with Path(path).open('rb') as stream:
        for _ in range(19):
            marker=stream.read(4)
            if len(marker)!=4: raise ValueError('Truncated restart photo')
            size=struct.unpack('<i',marker)[0]
            if not 0<size<100_000_000: raise ValueError('Unsupported photo record size')
            data=stream.read(size); trailing=stream.read(4)
            if len(data)!=size or len(trailing)!=4 or struct.unpack('<i',trailing)[0]!=size:
                raise ValueError('Corrupt Fortran photo record')
            records.append(data)
    if ([len(records[i]) for i in (0,1,2,3,11,15,18)]!=[4,4,508,256,24,8,120] or
            struct.unpack('<ii',records[15])!=(0,0)):
        raise ValueError('Unsupported 6d0b0f2 photo layout or extra user-work arrays')
    core=records[2]
    result={'photo_format_version':struct.unpack('<i',records[0])[0],
            'model_number':struct.unpack_from('<i',core,80)[0],
            'num_zones':struct.unpack_from('<i',core,12)[0],
            'species':struct.unpack_from('<i',core,72)[0],
            'star_mass':struct.unpack_from('<d',core,84)[0],
            'time_seconds':struct.unpack_from('<d',core,140)[0],
            'dt_seconds':struct.unpack_from('<d',core,148)[0],
            'dt_next_seconds':struct.unpack_from('<d',records[11],8)[0],
            'net_name':records[3].decode('ascii').strip(),
            'radius_guard_armed':bool(struct.unpack_from('<i',records[18],0)[0]),
            'using_revised_max_years_for_timestep':bool(struct.unpack_from('<i',core,424)[0]),
            'astero_using_revised_max_years_for_timestep':bool(struct.unpack_from('<i',core,436)[0])}
    if (result['model_number']<1 or result['num_zones']<2 or result['species']<1 or
            any(not math.isfinite(result[k]) or result[k]<=0 for k in
                ('star_mass','time_seconds','dt_seconds','dt_next_seconds'))):
        raise ValueError('Invalid restart-photo state')
    return result


def selected_history_rows(path):
    """Read the state/identity fields needed to verify a photo continuation."""
    lines=Path(path).read_text().splitlines()
    if len(lines)<7: raise ValueError('History has no data')
    names=lines[5].split()
    keys=('model_number','num_zones','star_age','star_mass','log_R','log_dt',
          'center_h1','center_he4','center_c12','center_o16')
    indices={key:names.index(key) for key in keys}; rows=[]
    for line in lines[6:]:
        if not line.strip(): continue
        fields=line.split()
        if len(fields)!=len(names): raise ValueError('Malformed history row')
        row={key:float(fields[index].replace('D','E').replace('d','e')) for key,index in indices.items()}
        if not all(math.isfinite(value) for value in row.values()): raise ValueError('Nonfinite history state')
        rows.append(row)
    if not rows: raise ValueError('History has no data')
    return rows


def restart_inlist(text, mesh_delta_coeff, max_years_for_timestep, max_allowed_nz):
    """Change only initialization switches and the stated numerical controls."""
    values={'create_pre_main_sequence_model':'.false.','change_initial_net':'.false.',
            'mesh_delta_coeff':f'{mesh_delta_coeff:.17g}'}
    for name,value in values.items():
        pattern=r'(?im)^(\s*'+re.escape(name)+r'\s*=)\s*[^!\r\n]+'
        text,count=re.subn(pattern,lambda match:match[1]+' '+value+' ',text)
        if count!=1: raise ValueError(f'Expected one original {name}')
    for name in ('max_years_for_timestep','max_allowed_nz'):
        if re.search(r'(?im)^\s*'+name+r'\s*=',text):
            raise ValueError(f'Original inlist already overrides {name}; inspect explicitly')
    added=(f'   max_years_for_timestep = {max_years_for_timestep:.17g}\n'
           f'   max_allowed_nz = {max_allowed_nz}\n')
    text,count=re.subn(r'(?im)^&controls\s*$',lambda match:match[0]+'\n'+added,text)
    if count!=1: raise ValueError('Expected one controls namelist')
    return text


def runtime_libraries(star, sdk_root):
    """Resolve the same SDK environment used to launch star, without running it."""
    env=os.environ.copy(); env['MESASDK_ROOT']=str(sdk_root)
    proc=subprocess.run(['bash','-c','source "$MESASDK_ROOT/bin/mesasdk_init.sh" && ldd "$1"',
                         'restart-library-check',str(star)],env=env,text=True,capture_output=True,check=True)
    paths=[]
    for line in proc.stdout.splitlines():
        if 'not found' in line: raise ValueError('Unresolved MESA runtime library: '+line)
        match=re.search(r'=>\s+(/\S+)',line) or re.match(r'\s*(/\S+)\s+\(',line)
        if match: paths.append(str(Path(match[1]).resolve()))
    if not paths: raise ValueError('No runtime libraries identified')
    return {path:digest(path) for path in sorted(set(paths))}


def validate_target_node(nodelist):
    """This matched pilot supports one explicit Slurm node, or the old default."""
    if nodelist is None: return
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',nodelist):
        raise ValueError('Specify one plain Slurm node name')
    if os.uname().nodename.split('.')[0]!=nodelist:
        raise ValueError(f'Pinned node {nodelist} differs from current host {os.uname().nodename}')


def prepare_restart_pair(output, source_campaign, source_case, photo, python,
                         mesh_coeffs=(1.,.25), max_years_for_timestep=1e4,
                         max_allowed_nz=16000, partition='typhon', cpus=8,
                         memory='32G', walltime='12:00:00', nodelist=None):
    """Prepare a matched pair from one verified photo and the original binary.

    No MESA process is launched. Both cases share every input except the mesh
    coefficient. Photos bypass PMS; no saved-model reconstruction is involved.
    External MESA/SDK resources are identified and hash-checked before launch;
    the source binary, photo, inlists, extras and control diffs are copied.
    """
    output=Path(output).expanduser().resolve(); source=Path(source_campaign).expanduser().resolve()
    original=json.loads((source/'manifest.json').read_text())
    validate_target_node(nodelist)
    if original['mesa_version']!='6d0b0f2': raise ValueError('Photo parser supports the original 6d0b0f2 build only')
    if (len(mesh_coeffs)!=2 or len(set(mesh_coeffs))!=2 or
            not all(math.isfinite(x) and x>0 for x in (*mesh_coeffs,max_years_for_timestep)) or
            max_allowed_nz<2 or cpus<1 or not partition or not memory or not walltime):
        raise ValueError('Invalid matched restart settings')
    info=original['cases'][source_case]; case=Path(info['directory'])
    status=json.loads((case/'status.json').read_text())
    if status.get('state')!='completed': raise ValueError('Source case is not validated complete')
    for relative,expected in original['frozen_sha256'].items():
        if digest(source/relative)!=expected: raise ValueError(f'Original frozen input changed: {relative}')
    for relative,expected in status['output_sha256'].items():
        if digest(case/relative)!=expected: raise ValueError(f'Original output changed: {relative}')
    source_inlist=case/'inlist_project'
    if digest(source_inlist)!=info['sha256']: raise ValueError('Original case inlist changed')
    photo=Path(photo).expanduser()
    photo=(photo if photo.is_absolute() else case/'photos'/photo).resolve()
    if photo.parent!=(case/'photos').resolve() or not re.fullmatch(r'x\d+',photo.name):
        raise ValueError('Select an original case photo named x followed by its model number')
    metadata=photo_metadata_6d0b(photo)
    if metadata['model_number']!=int(photo.name[1:]): raise ValueError('Photo filename/model mismatch')
    matching=[row for row in selected_history_rows(case/'LOGS/history.data')
              if int(row['model_number'])==metadata['model_number']]
    if len(matching)!=1: raise ValueError('Photo needs one unambiguous source-history row')
    state=matching[0]; parameters=inlist_parameters(source_inlist)
    if (state['num_zones']!=metadata['num_zones'] or
            not math.isclose(state['star_mass'],metadata['star_mass'],rel_tol=1e-12) or
            not math.isclose(state['star_age']*31557600.,metadata['time_seconds'],rel_tol=1e-12) or
            not state['log_R']<parameters['log_Rsurf_upper_limit'] or
            not metadata['radius_guard_armed'] or metadata['net_name']!='mesa_49.net' or
            metadata['species']!=49 or metadata['using_revised_max_years_for_timestep'] or
            metadata['astero_using_revised_max_years_for_timestep']):
        raise ValueError('Photo state, target, network, guard or timestep override is incompatible')
    mesa_dir=Path(original['mesa_dir']); sdk_root=Path(original['sdk_root'])
    python=Path(python).expanduser().resolve()
    if not python.is_file() or not os.access(python,os.X_OK): raise ValueError('Python is not executable')
    libraries=runtime_libraries(source/'frozen/star',sdk_root)
    external=[mesa_dir/'data/version_number',mesa_dir/'data/net_data/nets/mesa_49.net',
              mesa_dir/'star/defaults/controls.defaults',mesa_dir/'star/defaults/star_job.defaults',
              mesa_dir/'eos/defaults/eos.defaults',mesa_dir/'kap/defaults/kap.defaults',
              sdk_root/'bin/mesasdk_init.sh']
    if (mesa_dir/'data/version_number').read_text().strip()!=original['mesa_version']:
        raise ValueError('Installed MESA version changed')
    external_hashes={str(path):digest(path) for path in external}
    outputs={f'mesh{value:g}'.replace('.','p'):restart_inlist(source_inlist.read_text(),value,
             max_years_for_timestep,max_allowed_nz) for value in mesh_coeffs}
    if len(outputs)!=2: raise ValueError('Mesh coefficients produce ambiguous case names')
    output.mkdir(parents=True,exist_ok=False); frozen=output/'frozen'; (frozen/'src').mkdir(parents=True)
    for relative in ('star','inlist','inlist_pgstar','src/run_star_extras.f90','src/run.f90','makefile','mk'):
        shutil.copy2(source/'frozen'/relative,frozen/relative)
    (frozen/'star').chmod(0o555)
    for src,name in ((Path(__file__).resolve(),'redgiant_runs.py'),(source/'frozen/redgiant_runs.py','source_runner.py'),
                     (source/'manifest.json','source_manifest.json'),(case/'status.json','source_case_status.json'),
                     (source_inlist,'source_inlist_project'),(case/'LOGS/history.data','source_history.data'),
                     (photo,'restart_photo')):
        shutil.copy2(src,frozen/name)
    save_json(frozen/'source_photo_metadata.json',metadata)
    save_json(frozen/'runtime_library_hashes.json',libraries)
    save_json(frozen/'external_resource_hashes.json',external_hashes)
    cases={}; restart={'source_photo':str(photo),'photo_sha256':digest(photo),'metadata':metadata,
                      'history_state':state,'source_case':source_case,
                      'max_years_for_timestep':max_years_for_timestep}
    for (name,text),coefficient in zip(outputs.items(),mesh_coeffs):
        dest=output/'cases'/name; dest.mkdir(parents=True)
        for filename in ('inlist','inlist_pgstar','restart_photo'): shutil.copy2(frozen/filename,dest/filename)
        (dest/'inlist_project').write_text(text); (dest/'star').symlink_to('../../frozen/star')
        difference=''.join(difflib.unified_diff(source_inlist.read_text().splitlines(True),text.splitlines(True),
                           fromfile='original/inlist_project',tofile=f'{name}/inlist_project'))
        (dest/'control_diff.patch').write_text(difference)
        cases[name]={'source':str(source_inlist),'source_case':source_case,'directory':str(dest),
                     'sha256':digest(dest/'inlist_project'),'parameters':inlist_parameters(dest/'inlist_project'),
                     'mesh_delta_coeff':coefficient,'control_diff_sha256':digest(dest/'control_diff.patch'),
                     'restart':restart}
    manifest={'created_utc':utc(),'purpose':'Matched same-physics photo restart; diagnostic MESA mesh refinement',
              'preparation_hostname':os.uname().nodename,
              'preparation_slurm_job_id':os.environ.get('SLURM_JOB_ID'),
              'output':str(output),'source_campaign':str(source),'source_case':source_case,
              'source_manifest_sha256':digest(source/'manifest.json'),'mesa_dir':str(mesa_dir),
              'mesa_version':original['mesa_version'],'sdk_root':str(sdk_root),'python':str(python),
              'python_version':sys.version,'expected_termination':original['expected_termination'],
              'slurm':{'partition':partition,'cpus':cpus,'memory':memory,'walltime':walltime},
              'run_environment':{'GFORTRAN_UNBUFFERED_PRECONNECTED':'y'},
              'common_numerical_controls':{'max_years_for_timestep':max_years_for_timestep,'max_allowed_nz':max_allowed_nz},
              'runtime_library_sha256':libraries,'external_resource_sha256':external_hashes,
              'frozen_sha256':{str(p.relative_to(output)):digest(p) for p in frozen.rglob('*') if p.is_file()},
              'cases':cases,
              'limitations':'Restart refines the late background, not the earlier evolutionary history; '
                            'no automatic replacement of the canonical model or proof of tidal-energy convergence.'}
    if nodelist is not None: manifest['slurm']['nodelist']=nodelist
    save_json(output/'manifest.json',manifest)
    return manifest


def profile_header(path):
    with Path(path).open() as f:
        next(f)
        names, values = next(f).split(), next(f).split()
    if len(names) != len(values):
        raise ValueError('Malformed profile header')
    return dict(zip(names, values))


def final_history(path):
    # MESA history has three header lines, a blank, column numbers, names, data.
    with Path(path).open() as f:
        lines = f.readlines()
    if len(lines) < 7:
        raise ValueError('History has no data')
    names = lines[5].split()
    rows = [line.split() for line in lines[6:] if line.strip()]
    if not rows or any(len(row) != len(names) for row in rows):
        raise ValueError('Malformed history rows')
    def number(s):
        value = float(s.replace('D', 'E').replace('d', 'e'))
        if not math.isfinite(value):
            raise ValueError('Nonfinite history value')
        return value
    cols = ('model_number', 'star_mass', 'log_R', 'center_h1', 'center_he4')
    indices = {name: names.index(name) for name in cols}
    constants = dict(zip(lines[1].split(), lines[2].split()))
    return ({name: number(rows[-1][i]) for name, i in indices.items()},
            min(number(row[indices['log_R']]) for row in rows),
            {key: number(constants[key]) for key in ('msun', 'rsun')})


def verify_paired_eos(model, eos):
    """Verify GYRE pulse and extras refer to the same grid and model.

    Compare header (M,R,L) and each row's radius, density and Gamma1 at text
    precision. This checks pairing, not the accuracy of EOS derivatives.
    """
    a, b = Path(model).read_text().splitlines(), Path(eos).read_text().splitlines()
    ah = [float(x) for x in a[0].split()]
    prefix = '# n M R L: '
    if not b[0].startswith(prefix):
        raise ValueError('Malformed pulse extras header')
    bh = [float(x) for x in b[0][len(prefix):].split()]
    if len(ah) != 5 or len(bh) != 4 or ah[0] != bh[0] or ah[0] < 2 or int(ah[0]) != ah[0]:
        raise ValueError('Pulse/extras header counts differ')
    count = int(ah[0])
    if not all(math.isfinite(x) for x in ah + bh) or not all(math.isclose(x, y, rel_tol=2e-12) for x, y in zip(ah[1:4], bh[1:4])):
        raise ValueError('Pulse/extras header values differ')
    ar, br = [x for x in a[1:] if x.strip()], [x for x in b[2:] if x.strip()]
    if len(ar) != count or len(br) != count:
        raise ValueError('Pulse/extras row counts differ')
    for i, (x, y) in enumerate(zip(ar, br), 1):
        av, bv = [float(v) for v in x.split()], [float(v) for v in y.split()]
        if len(av) < 10 or len(bv) != 12 or av[0] != i or bv[0] != i or not all(math.isfinite(v) for v in av + bv):
            raise ValueError(f'Malformed pulse/extras row {i}')
        if not all(math.isclose(av[j], bv[k], rel_tol=2e-12) for j, k in ((1, 1), (6, 2), (9, 3))):
            raise ValueError(f'Pulse/extras grid differs at row {i}')
    return count


def assess(case, info, expected_termination, returncode):
    """A zero process exit alone is not a successful physical endpoint."""
    case = Path(case)
    log = (case / 'run.log').read_text(errors='replace')
    codes = re.findall(r'(?m)^\s*termination code:\s*(.+?)\s*$', log)
    history, min_log_r, constants = final_history(case / 'LOGS' / 'history.data')
    header = profile_header(case / 'model.profile')
    profile_model = int(float(header['model_number']))
    if profile_model != int(history['model_number']):
        raise ValueError('Profile and final history model numbers differ')
    for key in ('star_mass', 'center_h1', 'center_he4'):
        if not math.isclose(float(header[key]), history[key], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f'Profile and history {key} differ')
    points = verify_paired_eos(case / 'model.mesa', case / 'pulse_extras.dat')
    pulse_header = [float(x) for x in (case / 'model.mesa').read_text().splitlines()[0].split()]
    if not math.isclose(pulse_header[1], history['star_mass'] * constants['msun'], rel_tol=2e-10):
        raise ValueError('Pulse and history stellar masses differ')
    if not math.isclose(pulse_header[2], float(header['photosphere_r']) * constants['rsun'], rel_tol=2e-10):
        raise ValueError('Pulse and profile photospheric radii differ')
    p = info['parameters']
    target, rtol, atol = p['log_Rsurf_upper_limit'], p['when_to_stop_rtol'], p['when_to_stop_atol']
    difference = abs(history['log_R'] - target)
    tolerance = atol + rtol * max(abs(target), abs(history['log_R']))
    arming = re.findall(r'(?m)^radius stop armed: model=\s*(\d+)\s+logR=\s*([^\s]+)\s+target=\s*([^\s]+)', log)
    restart=info.get('restart'); restart_checks={}; first_history=None; first_accepted=None
    inherited_guard=False
    if restart is not None:
        restart_rows=selected_history_rows(case/'LOGS/history.data')
        first_history=restart_rows[0]
        source=restart['history_state']; metadata=restart['metadata']
        accepted_rows=[row for row in restart_rows
                       if row['model_number']>metadata['model_number'] and row['star_age']>source['star_age']]
        first_accepted=accepted_rows[0] if accepted_rows else None
        cap=restart['max_years_for_timestep']
        restart_checks={
            'restart_photo_loaded':bool(re.search(r'(?m)^\s*read\s+restart_photo\s*$',log)),
            'restart_no_pms_creation':not bool(re.search(r'(?im)^\s*create pre-main-sequence model\s*$',log)),
            'restart_photo_unchanged':(case/'restart_photo').is_file() and digest(case/'restart_photo')==restart['photo_sha256'],
            'restart_model_number':int(first_history['model_number']) in
                (metadata['model_number'],metadata['model_number']+1),
            'restart_initial_row_age':(math.isclose(first_history['star_age'],source['star_age'],rel_tol=0,abs_tol=1e-6)
                if int(first_history['model_number'])==metadata['model_number'] else first_history['star_age']>source['star_age']),
            'restart_first_accepted_model':first_accepted is not None and
                int(first_accepted['model_number'])==metadata['model_number']+1,
            'restart_age_and_first_step':first_accepted is not None and
                0<first_accepted['star_age']-source['star_age']<=cap*(1+1e-8),
            'restart_first_accepted_log_dt':first_accepted is not None and
                0<10**first_accepted['log_dt']<=cap*(1+1e-10),
            'restart_mass':math.isclose(first_history['star_mass'],metadata['star_mass'],rel_tol=1e-12),
        }
        inherited_guard=metadata['radius_guard_armed'] and all(restart_checks.values())
    checks = {'guard_armed': bool(arming), 'post_main_sequence_XcH_le_1e-6': 0 <= history['center_h1'] <= 1e-6, 'process_exit_zero': returncode == 0, 'expected_termination': codes == [expected_termination],
              'radius_tolerance': difference <= tolerance, 'history_went_below_target': min_log_r < target}
    checks['guard_armed']=bool(arming) or inherited_guard
    checks.update(restart_checks)
    return {'state': 'completed' if all(checks.values()) else 'failed_validation', 'checks': checks,
            'termination_codes': codes, 'guard_arming': arming, 'endpoint': history, 'radius_Rsun': 10 ** history['log_R'],
            'guard_inherited_from_photo':inherited_guard,'first_restart_history':first_history,
            'first_accepted_restart_history':first_accepted,
            'target_log_R': target, 'log_R_error': difference, 'log_R_tolerance': tolerance,
            'minimum_history_log_R': min_log_r, 'pulse_points': points,
            'output_sha256': {n: digest(case / n) for n in ('model.profile', 'model.mesa', 'pulse_extras.dat', 'LOGS/history.data')}}


def run_case(output, name):
    output = Path(output).resolve()
    manifest = json.loads((output / 'manifest.json').read_text())
    info = manifest['cases'][name]
    case = Path(info['directory'])
    validate_target_node(manifest['slurm'].get('nodelist'))
    if (case / 'status.json').exists():
        raise FileExistsError(f'{case}: status exists; refusing to rerun')
    for relative, expected in manifest['frozen_sha256'].items():
        if digest(output / relative) != expected:
            raise ValueError(f'Frozen input changed: {relative}')
    if digest(case / 'star') != manifest['frozen_sha256']['frozen/star']:
        raise ValueError('Case executable changed')
    if digest(case / 'inlist_project') != info['sha256'] or digest(case / 'inlist') != manifest['frozen_sha256']['frozen/inlist'] or digest(case / 'inlist_pgstar') != manifest['frozen_sha256']['frozen/inlist_pgstar']:
        raise ValueError('Case inlist changed')
    if 'restart' in info:
        if digest(case/'restart_photo')!=info['restart']['photo_sha256']:
            raise ValueError('Case restart photo changed')
        if photo_metadata_6d0b(case/'restart_photo')!=info['restart']['metadata']:
            raise ValueError('Restart-photo metadata changed')
        if digest(case/'control_diff.patch')!=info['control_diff_sha256']:
            raise ValueError('Case control diff changed')
        for path,expected in manifest['external_resource_sha256'].items():
            if digest(path)!=expected: raise ValueError(f'External MESA/SDK resource changed: {path}')
        if runtime_libraries(case/'star',manifest['sdk_root'])!=manifest['runtime_library_sha256']:
            raise ValueError('Resolved runtime library paths or contents changed')
    status = {'state': 'running', 'started_utc': utc(), 'job_id': os.environ.get('SLURM_JOB_ID'),
              'hostname': os.uname().nodename, 'case': name}
    if 'restart' in info:
        status.update(restart_verified_before_launch=True,restart=info['restart'])
    save_json(case / 'status.json', status)
    env = os.environ.copy()
    env.update(MESA_DIR=manifest['mesa_dir'], MESASDK_ROOT=manifest['sdk_root'], MESA_INLIST='inlist',
               OMP_NUM_THREADS=str(manifest['slurm']['cpus']), OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    if 'restart' in info: env.update(manifest.get('run_environment',{'GFORTRAN_UNBUFFERED_PRECONNECTED':'y'}))
    try:
        with (case / 'run.log').open('x') as log:
            proc = subprocess.run(['bash', '-c', 'source "$MESASDK_ROOT/bin/mesasdk_init.sh" && exec ./star'],
                                  cwd=case, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        status['exit_code'] = proc.returncode
        try:
            status.update(assess(case, info, manifest['expected_termination'], proc.returncode))
        except (OSError, ValueError, IndexError, KeyError, OverflowError) as exc:
            status.update(state='failed_validation', validation_error=str(exc))
    except Exception as exc:
        status.update(state='failed_to_run', error=str(exc))
    status['finished_utc'] = utc()
    save_json(case / 'status.json', status)
    return status


def submit(output):
    output = Path(output).resolve()
    manifest = json.loads((output / 'manifest.json').read_text())
    for name, info in manifest['cases'].items():
        case = Path(info['directory'])
        marker = case / 'submission.json'
        # An exclusive marker avoids accidental duplicate submissions, including
        # after an ambiguous sbatch failure. Investigate before manual recovery.
        if marker.exists():
            existing = json.loads(marker.read_text())
            if existing.get('state') == 'submitted':
                print(name, 'already submitted:', existing.get('sbatch_output'), flush=True)
                continue
            raise RuntimeError(f'{name}: uncertain prior submission; inspect {marker}')
        with marker.open('x') as f:
            json.dump({'state': 'submitting', 'requested_utc': utc()}, f)
        settings = manifest['slurm']
        command = ['sbatch', '--parsable', '--job-name=rg_' + name, '--partition=' + settings['partition'],
                   '--ntasks=1', '--cpus-per-task=' + str(settings['cpus']), '--mem=' + settings['memory'],
                   '--time=' + settings['walltime'], '--output=' + str(case / 'slurm-%j.out'),
                   '--error=' + str(case / 'slurm-%j.err'),
                   '--wrap=' + shlex.join([manifest['python'], str(output / 'frozen/redgiant_runs.py'),
                                            'run-case', str(output), name])]
        if settings.get('nodelist'): command.insert(2,'--nodelist='+settings['nodelist'])
        try:
            result = subprocess.run(command, text=True, capture_output=True, check=True)
            record = {'state': 'submitted', 'requested_utc': utc(), 'sbatch_output': result.stdout.strip(), 'command': command}
        except (OSError, subprocess.CalledProcessError) as exc:
            record = {'state': 'submission_failed_or_unknown', 'time_utc': utc(), 'error': str(exc), 'command': command}
            save_json(marker, record)
            raise RuntimeError(f'{name}: submission failed or uncertain; inspect {marker} before any retry') from exc
        save_json(marker, record)
        print(name, record['sbatch_output'], flush=True)


def inspect(output):
    output = Path(output).resolve()
    manifest = json.loads((output / 'manifest.json').read_text())
    result = {}
    for name, info in manifest['cases'].items():
        case = Path(info['directory'])
        status, submission = case / 'status.json', case / 'submission.json'
        result[name] = {'status': json.loads(status.read_text()) if status.exists() else {'state': 'not_started'},
                        'submission': json.loads(submission.read_text()) if submission.exists() else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--output', required=True)
    p.add_argument('--input-dir', default=str(ROOT / 'mesa/red_giant/inlists'))
    p.add_argument('--template', default=str(ROOT / 'mesa/red_giant'))
    p.add_argument('--mesa-dir', default=os.environ.get('MESA_DIR'), required=not os.environ.get('MESA_DIR'))
    p.add_argument('--sdk-root', default=os.environ.get('MESASDK_ROOT'), required=not os.environ.get('MESASDK_ROOT'))
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--partition', default='typhon')
    p.add_argument('--cpus', type=int, default=8)
    p.add_argument('--memory', default='16G')
    p.add_argument('--walltime', default='24:00:00')
    p.add_argument('--termination', default='log_Rsurf_upper_limit')
    q=sub.add_parser('prepare-restart-pair',help='Prepare two matched continuations from one original 6d0b0f2 photo')
    for name in ('output','source-campaign','source-case','photo'): q.add_argument('--'+name,required=True)
    q.add_argument('--python',default=sys.executable)
    q.add_argument('--mesh-coeffs',type=float,nargs=2,default=(1.,.25))
    q.add_argument('--max-years-for-timestep',type=float,default=1e4)
    q.add_argument('--max-allowed-nz',type=int,default=16000)
    q.add_argument('--partition',default='typhon'); q.add_argument('--cpus',type=int,default=8)
    q.add_argument('--memory',default='32G'); q.add_argument('--walltime',default='12:00:00')
    q.add_argument('--nodelist',help='Require preparation and execution on this one Slurm node')
    for command in ('submit', 'inspect'):
        sub.add_parser(command).add_argument('output')
    q = sub.add_parser('run-case', help=argparse.SUPPRESS)
    q.add_argument('output')
    q.add_argument('name')
    a = parser.parse_args()
    if a.command == 'prepare':
        data = vars(a).copy(); data.pop('command')
        print(json.dumps(prepare(**data), indent=2))
    elif a.command == 'prepare-restart-pair':
        data=vars(a).copy(); data.pop('command')
        print(json.dumps(prepare_restart_pair(**data),indent=2))
    elif a.command == 'submit':
        submit(a.output)
    elif a.command == 'inspect':
        print(json.dumps(inspect(a.output), indent=2))
    else:
        result = run_case(a.output, a.name)
        print(json.dumps(result, indent=2))
        return 0 if result['state'] == 'completed' else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
