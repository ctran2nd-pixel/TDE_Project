#!/usr/bin/env python3
"""Prepare full-equation l=2 discovery of two giant stars over a finite band.

A = sqrt(6) J/pi is the WKB coefficient: estimated g-mode count between
angular dimensionless frequencies a and b is A*(1/a-1/b). This is only a
resource estimate, not a completeness guarantee. Disjoint ownership windows
are padded in inverse frequency by five estimated spacings for searching.
All physical roots are retained in each raw summary; ownership only applies
when making a combined view. Example (no jobs are submitted by prepare)::

    python scripts/run_gyre/pipeline/full_l2_batch.py prepare --output RESULTS \
      --model-root mesa/red_giant/models --gyre-executable "$GYRE_DIR/bin/gyre" \
      --sdk-root "$MESASDK_ROOT" --python "$(command -v python)"
    python scripts/run_gyre/pipeline/full_l2_batch.py submit RESULTS
    python scripts/run_gyre/pipeline/full_l2_batch.py status RESULTS
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import mode_campaign as mc


def make_windows(coefficient, max_roots, lower=1., upper=80., padding=5):
    """Partition [lower,upper] into contiguous half-open intervals, last closed."""
    if not all(math.isfinite(v) and v > 0 for v in (coefficient, max_roots, lower, upper)) or lower >= upper or padding < 0:
        raise ValueError('Invalid WKB coefficient, roots, bounds, or padding')
    count=math.ceil(coefficient*(1/lower-1/upper)/max_roots)
    # Form boundaries once so adjacent half-open ownership intervals share exact floats.
    bounds=[1/(1/upper+i*(1/lower-1/upper)/count) for i in range(count+1)]
    bounds[0]=upper; bounds[-1]=lower
    windows=[]
    for i in range(count):
        hi,lo=bounds[i],bounds[i+1]
        search_lo=lower if i==count-1 else max(lower,1/(1/lo+padding/coefficient))
        search_hi=upper if i==0 else min(upper,1/max(1/upper,1/hi-padding/coefficient))
        estimated=coefficient*(1/search_lo-1/search_hi)
        windows.append({'window_id':f'w{i:04d}', 'ownership_min':lo,'ownership_max':hi,
                        'ownership_max_inclusive':i==0,'search_min':search_lo,'search_max':search_hi,
                        'estimated_owned_roots':coefficient*(1/lo-1/hi),
                        'estimated_search_roots':estimated,'n_freq_each':max(400,math.ceil(10*estimated))})
    # Prioritize the lowest-order frequency neighborhood without omitting any window.
    return sorted(windows,key=lambda w:abs(math.log(math.sqrt(w['ownership_min']*w['ownership_max'])/1.9)))


def prepare(output,model_root,gyre_executable,sdk_root,python,partition='typhon'):
    h=mc.helpers(); output=Path(output).expanduser().resolve(); model_root=Path(model_root).expanduser().resolve()
    exe=Path(gyre_executable).expanduser().resolve(); sdk=Path(sdk_root).expanduser().resolve(); py=Path(python).expanduser().resolve()
    catalog=model_root/'catalog.json'; data=json.loads(catalog.read_text())
    settings={'3M_40R':{'max_roots':300,'memory':'16G','concurrency':6},
              '5M_40R':{'max_roots':800,'memory':'4G','concurrency':3}}
    inputs={}; windows={}
    for label,s in settings.items():
        case=data['cases'][label]; model=model_root/label/(label+'.mesa'); eos=model_root/label/'pulse_extras.dat'
        for path,key in ((model,'model'),(eos,'pulse_extras')):
            if h.file_sha256(path)!=case['files'][key]['sha256']: raise ValueError(f'Catalog hash mismatch: {path}')
        j=mc.wkb_buoyancy_integral(model); a=math.sqrt(6)*j/math.pi
        inputs[label]={'model':str(model),'model_sha256':h.file_sha256(model),'eos':str(eos),'eos_sha256':h.file_sha256(eos),'J':j,'wkb_A':a,'stage':case['stage']}
        windows[label]=make_windows(a,s['max_roots'])
    for p in (exe,exe.parent.parent/'lib/libgyre.so',exe.parent.parent/'lib/libforum.so',sdk/'bin/mesasdk_init.sh',py):
        if not p.is_file(): raise FileNotFoundError(p)
    output.mkdir(parents=True,exist_ok=False); (output/'windows').mkdir();(output/'logs').mkdir();runner=output/'runner';runner.mkdir()
    for path in (Path(__file__).resolve(),Path(mc.__file__).resolve(),Path(mc.__file__).resolve().parent/'gyre_pipeline.py'):
        shutil.copy2(path,runner/path.name)
    runner_hash={str(p.relative_to(output)):h.file_sha256(p) for p in runner.iterdir()}
    plan={'created_utc':mc.utc(),'band':[1.,80.],'frequency_units':'NONE','degree':2,'inputs':inputs,'settings':settings,'windows':windows,
          'catalog_source':str(catalog),'catalog_sha256':h.file_sha256(catalog),'accepted':False,
          'ownership':'[lower, upper), except the last upper endpoint 80 is included; raw padded roots remain intact',
          'warning':'WKB counts are estimates; a single discovery pass cannot certify completeness, convergence, or tidal overlap.'}
    mc.write_json(output/'plan.json',plan)
    groups={}
    for label,s in settings.items():
        items=[]
        for window in windows[label]:
            dest=output/'windows'/label/window['window_id']; source=inputs[label]
            m=mc.prepare(dest,source['model'],source['eos'],exe,sdk,py,window['search_min'],window['search_max'],[2],
                         n_freq=window['n_freq_each'],partition=partition,cpus=8,memory=s['memory'],walltime='24:00:00',
                         summary_only=True,scout=False,weights=(20.,4.,20.),diff_scheme='COLLOC_GL6',matrix_type='BAND',baseline_only=True)
            if m['model_sha256']!=source['model_sha256'] or m['eos_sha256']!=source['eos_sha256'] or m['frozen_sha256']['frozen/mode_campaign.py']!=runner_hash['runner/mode_campaign.py']:
                raise ValueError(f'Frozen input mismatch: {dest}')
            items.append({'window_id':window['window_id'],'campaign':str(dest),'task':'l2_baseline','manifest_sha256':h.file_sha256(dest/'manifest.json')})
        groups[label]={'memory':s['memory'],'concurrency':s['concurrency'],'items':items}
    batch={'created_utc':mc.utc(),'output':str(output),'python':str(py),'partition':partition,'cpus':8,'walltime':'24:00:00',
           'plan_sha256':h.file_sha256(output/'plan.json'),'runner_sha256':runner_hash,'groups':groups,
           'degree':2,'m':0,'alpha_pi':1,'alpha_gam':1,'alpha_grv':1,
           'matrix_type':'BAND','diff_scheme':'COLLOC_GL6','weights':[20,4,20],
           'summary_only':True,'baseline_only':True,'maximum_combined_jobs':9,
           'maximum_requested_cpus':72,'maximum_requested_memory_GiB':108,'accepted':False}
    mc.write_json(output/'batch.json',batch); (output/'batch.sha256').write_text(h.file_sha256(output/'batch.json')+'\n')
    return {'output':str(output),'prepared':{k:len(v['items']) for k,v in groups.items()},'accepted':False}


def load_batch(output):
    output=Path(output).resolve();h=mc.helpers()
    if h.file_sha256(output/'batch.json')!=(output/'batch.sha256').read_text().strip(): raise ValueError('Batch manifest changed')
    batch=json.loads((output/'batch.json').read_text())
    if h.file_sha256(output/'plan.json')!=batch['plan_sha256']: raise ValueError('Plan changed')
    for relative,digest in batch['runner_sha256'].items():
        if h.file_sha256(output/relative)!=digest: raise ValueError(f'Runner changed: {relative}')
    return batch


def submit(output):
    output=Path(output).resolve(); batch=load_batch(output);h=mc.helpers()
    for label,group in batch['groups'].items():
        for item in group['items']:
            if h.file_sha256(Path(item['campaign'])/'manifest.json')!=item['manifest_sha256']: raise ValueError('Child manifest changed: '+item['campaign'])
        marker=output/f'submission_{label}.json'
        if marker.exists():
            prior=json.loads(marker.read_text())
            if prior.get('state')=='submitted': print(label,'already submitted',prior.get('sbatch_output'),flush=True);continue
            raise RuntimeError(f'Prior submission uncertain: {marker}')
        with marker.open('x') as f: json.dump({'state':'submitting','time_utc':mc.utc()},f)
        cmd=['sbatch','--parsable','--job-name=full_l2_'+label,'--partition='+batch['partition'],'--ntasks=1',
             '--cpus-per-task='+str(batch['cpus']),'--mem='+group['memory'],'--time='+batch['walltime'],
             '--array=0-'+str(len(group['items'])-1)+'%'+str(group['concurrency']),
             '--output='+str(output/f'logs/{label}-%A_%a.out'),'--error='+str(output/f'logs/{label}-%A_%a.err'),
             '--wrap='+shlex.join([batch['python'],str(output/'runner/full_l2_batch.py'),'run-item',str(output),label])]
        try:
            result=subprocess.run(cmd,capture_output=True,text=True,check=True)
            record={'state':'submitted','time_utc':mc.utc(),'sbatch_output':result.stdout.strip(),'command':cmd}
        except (OSError,subprocess.CalledProcessError) as exc:
            mc.write_json(marker,{'state':'submission_failed_or_unknown','error':str(exc),'command':cmd,'time_utc':mc.utc()})
            raise RuntimeError(f'{label}: investigate uncertain submission before retry') from exc
        mc.write_json(marker,record);print(label,record['sbatch_output'],flush=True)


def run_item(output,label,index=None):
    output=Path(output).resolve();batch=load_batch(output); h=mc.helpers()
    items=batch['groups'][label]['items']; index=int(os.environ['SLURM_ARRAY_TASK_ID']) if index is None else index
    if not 0<=index<len(items): raise ValueError('Array index out of range')
    item=items[index]; dest=Path(item['campaign'])
    if h.file_sha256(dest/'manifest.json')!=item['manifest_sha256']: raise ValueError('Child manifest changed')
    result=mc.run_task(dest,item['task'])
    if result['state'] in ('finished_unvalidated','empty_unvalidated'):
        case=dest/'tasks'/item['task']; report=case/'window_report.json'
        try:
            details=mc.window_report(dest,item['task']);details['analysis_module_sha256']=h.file_sha256(Path(mc.__file__).resolve())
            if report.exists(): raise FileExistsError(report)
            mc.write_json(report,details)
            with (case/'window_report.sha256').open('x') as f: f.write(h.file_sha256(report)+'\n')
        except Exception as exc:
            with (case/'window_report_error.json').open('x') as f: json.dump({'error':str(exc),'time_utc':mc.utc()},f,indent=2)
            raise
    return result


def item_directory(output, recorded):
    """Return a window directory, re-rooted under `output` if the batch was moved.

    Batch records store absolute paths from preparation time. When that path no
    longer exists, the part from `windows/` onward is resolved inside `output`.
    """
    path=Path(recorded)
    if path.exists(): return path
    parts=path.parts
    if 'windows' not in parts: raise ValueError(f'Unrecognized window path: {recorded}')
    moved=(Path(output).resolve()/Path(*parts[parts.index('windows'):])).resolve()
    if not moved.is_relative_to(Path(output).resolve()): raise ValueError('Window path escapes the batch')
    return moved


def status(output, cases=None):
    output=Path(output).resolve(); batch=load_batch(output); plan=json.loads((output/'plan.json').read_text()); h=mc.helpers(); groups={}
    for label,group in batch['groups'].items():
        if cases is not None and label not in cases: continue
        lookup={w['window_id']:w for w in plan['windows'][label]}; entries=[]
        marker=output/f'submission_{label}.json'; submission=json.loads(marker.read_text()) if marker.exists() else None
        for item in group['items']:
            dest=item_directory(output,item['campaign']); p=dest/'tasks'/item['task']; status_file=p/'status.json'; report_file=p/'window_report.json'
            if h.file_sha256(dest/'manifest.json')!=item['manifest_sha256']: raise ValueError('Child manifest changed: '+str(dest))
            state=json.loads(status_file.read_text()) if status_file.exists() else {'state':'submitted_no_local_status' if submission and submission.get('state')=='submitted' else 'prepared'}
            w=lookup[item['window_id']]; owned=None
            report_problem=None
            if report_file.exists():
                try:
                    digest_file=p/'window_report.sha256'
                    if not digest_file.is_file() or h.file_sha256(report_file)!=digest_file.read_text().strip(): raise ValueError('Window report hash missing or mismatched')
                    report=json.loads(report_file.read_text())
                    if report.get('manifest_sha256')!=item['manifest_sha256'] or report.get('accepted') is not False: raise ValueError('Window report provenance mismatch')
                    if state.get('exit_code')!=0 or state.get('state') not in ('finished_unvalidated','empty_unvalidated'): raise ValueError('Window report lacks completed task status')
                    if h.file_sha256(p/'gyre.log')!=state.get('log_sha256'): raise ValueError('Log hash mismatch')
                    if state['state']=='finished_unvalidated' and h.file_sha256(p/'summary.h5')!=state.get('summary_sha256'): raise ValueError('Summary hash mismatch')
                    rows=report.get('modes',[])
                    owned=sum(w['ownership_min']<=r['omega'] and (r['omega']<w['ownership_max'] or (w['ownership_max_inclusive'] and r['omega']<=w['ownership_max'])) for r in rows)
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    report_problem=str(exc)
            entries.append({'window_id':item['window_id'],'ownership':[w['ownership_min'],w['ownership_max']],
                            'upper_inclusive':w['ownership_max_inclusive'],'state':state.get('state'),'owned_root_count':owned,
                            'report_error':report_problem or ((p/'window_report_error.json').read_text() if (p/'window_report_error.json').exists() else None)})
        groups[label]={'submission':submission,'states':dict(Counter(e['state'] for e in entries)),
                       'planned_windows':len(entries),'owned_roots_reported':sum(e['owned_root_count'] or 0 for e in entries),'windows':entries}
    return {'band':plan['band'],'groups':groups,'accepted':False,
            'warning':'Completed windows remain unvalidated; local states can lag scheduler failures. Missing or overlapping roots and convergence require further analysis.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--output',required=True);p.add_argument('--model-root',required=True);p.add_argument('--gyre-executable',required=True);p.add_argument('--sdk-root',required=True);p.add_argument('--python',required=True);p.add_argument('--partition',default='typhon')
    for name in ('submit','status'):sub.add_parser(name).add_argument('output')
    p=sub.add_parser('run-item');p.add_argument('output');p.add_argument('label')
    a=parser.parse_args()
    if a.command=='prepare':
        values=vars(a).copy();values.pop('command');print(json.dumps(prepare(**values),indent=2))
    elif a.command=='submit':submit(a.output)
    elif a.command=='status':print(json.dumps(status(a.output),indent=2))
    else:
        result=run_item(a.output,a.label);print(json.dumps(result,indent=2));return 0 if result['state'] in ('finished_unvalidated','empty_unvalidated') else 1
    return 0

if __name__=='__main__': sys.exit(main())
