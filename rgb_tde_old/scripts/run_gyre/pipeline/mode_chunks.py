#!/usr/bin/env python3
"""Prepare padded discovery chunks from one immutable full-equation template.

Prepare writes new files only. Submit launches one bounded Slurm array. Every
raw summary row and eigenfunction detail is retained; half-open ownership is
only a combined-view convention. Padded neighboring roots still need matching
and scan/spatial checks before a spectrum can be accepted.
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


def make_chunks(lower, upper, coefficient, chunks=8, padding=2., samples_per_spacing=10.):
    """Equal estimated g-mode workload; shared ascending frequency boundaries.

    WKB count A*(1/a-1/b) is a planning estimate. Both scan grids have at
    least samples_per_spacing intervals per estimated local g spacing; the
    LINEAR bound uses the smallest local spacing in the padded interval.
    Padding extends outside the ownership band at its ends, without dropping
    any raw roots. It is not an estimate of actual mixed-doublet separation.
    """
    if (not isinstance(chunks,int) or not 1<=chunks<=128 or
            not all(math.isfinite(v) and v>0 for v in (lower,upper,coefficient,samples_per_spacing)) or
            not math.isfinite(padding) or padding<0 or lower>=upper or samples_per_spacing<10):
        raise ValueError('Invalid chunk count, frequency bounds, WKB coefficient or sampling')
    inverse_span=1/lower-1/upper
    boundaries=[1/(1/lower-i*inverse_span/chunks) for i in range(chunks+1)]
    boundaries[0]=lower; boundaries[-1]=upper
    if any(b<=a for a,b in zip(boundaries,boundaries[1:])):
        raise ValueError('Chunk boundaries are not distinct at floating-point precision')
    windows=[]
    for i,(lo,hi) in enumerate(zip(boundaries,boundaries[1:])):
        denominator=1/hi-padding/coefficient
        if denominator<=0: raise ValueError('Padding reaches infinite frequency')
        search_lo=1/(1/lo+padding/coefficient); search_hi=1/denominator
        estimate=coefficient*(1/search_lo-1/search_hi)
        # +1 converts required scan intervals to endpoint-inclusive samples.
        linear_intervals=coefficient*(search_hi-search_lo)/search_lo**2
        n_freq=max(2,math.ceil(samples_per_spacing*max(estimate,linear_intervals))+1)
        windows.append({'chunk_id':f'c{i:03d}','ownership_min':lo,'ownership_max':hi,
                        'ownership_max_inclusive':i==chunks-1,'search_min':search_lo,'search_max':search_hi,
                        'estimated_owned_roots':coefficient*(1/lo-1/hi),
                        'estimated_search_roots':estimate,'n_freq_each':n_freq})
    return boundaries,windows


def owns_frequency(window, omega):
    """Assign exact boundary values once; never use n_pg as an identity key."""
    if not math.isfinite(omega): raise ValueError('Nonfinite mode frequency')
    return window['ownership_min']<=omega and (omega<window['ownership_max'] or
           (window['ownership_max_inclusive'] and omega<=window['ownership_max']))


def validate_template(template, allow_summary=False):
    """Reject scouts, incomplete template specifications and altered inputs."""
    template=Path(template).expanduser().resolve(); h=mc.helpers()
    manifest=json.loads((template/'manifest.json').read_text())
    if (manifest.get('scout_p_isolated') or (manifest.get('summary_only') and not allow_summary) or
            not manifest.get('baseline_only') or len(manifest.get('tasks',{}))!=1):
        raise ValueError('Require a full-equation, detailed, baseline-only single-task template')
    task_name,task=next(iter(manifest['tasks'].items())); degree=task['degree']
    if (degree<2 or manifest.get('degrees')!=[degree] or manifest.get('m')!=0 or task['pass']!='baseline' or
            manifest['frequency']['units']!='NONE' or manifest['frequency']['grids']!=['LINEAR','INVERSE']):
        raise ValueError('Template degree, pass or frequency settings mismatch')
    required=('frozen/input_model.mesa','frozen/pulse_extras.dat','frozen/gyre',
              'frozen/lib/libgyre.so','frozen/lib/libforum.so','frozen/mode_campaign.py','frozen/gyre_pipeline.py')
    if any(name not in manifest['frozen_sha256'] for name in required):
        raise ValueError('Template lacks required frozen physical inputs or runner')
    for relative,digest in manifest['frozen_sha256'].items():
        path=Path(relative)
        if path.is_absolute() or '..' in path.parts or path.parts[0]!='frozen':
            raise ValueError('Unexpected frozen input location')
        if h.file_sha256(template/path)!=digest: raise ValueError('Frozen template input changed: '+relative)
    for name,key in (('input_model.mesa','model_sha256'),('pulse_extras.dat','eos_sha256')):
        if manifest['frozen_sha256']['frozen/'+name]!=manifest[key]:
            raise ValueError('Template model/EOS provenance mismatch')
    inlist=Path(task['directory'])/'gyre.in'; text=inlist.read_text()
    if h.file_sha256(inlist)!=task['inlist_sha256']: raise ValueError('Template inlist changed')
    physics=mc.root_comparison_physics(manifest,task_name)
    if physics['rot']: raise ValueError('Require nonrotating template')
    expected=mc.render_input(degree,manifest['frequency']['minimum'],manifest['frequency']['maximum'],
        task['n_freq'],task['weights'],summary_only=manifest['summary_only'],scout=False,
        diff_scheme=manifest['diff_scheme'],matrix_type=manifest['matrix_type'],dx_min=manifest.get('dx_min'))
    if text!=expected:
        raise ValueError('Template inlist differs from supported renderer; refusing to change unrecorded settings')
    return template,manifest,task_name,task,physics


def prepare(output, template, chunks=8, padding=2., samples_per_spacing=10., concurrency=4, allow_summary=False):
    """Clone frozen inputs and preserve template physics/resources, without jobs."""
    source,original,task_name,task,physics=validate_template(template,allow_summary); h=mc.helpers()
    if not isinstance(chunks,int) or not isinstance(concurrency,int) or not 1<=concurrency<=chunks:
        raise ValueError('Concurrency must be between one and the chunk count')
    j=mc.wkb_buoyancy_integral(source/'frozen/input_model.mesa')
    coefficient=math.sqrt(task['degree']*(task['degree']+1))*j/math.pi
    boundaries,windows=make_chunks(original['frequency']['minimum'],original['frequency']['maximum'],
                                  coefficient,chunks,padding,samples_per_spacing)
    output=Path(output).expanduser().resolve(); output.mkdir(parents=True,exist_ok=False)
    (output/'runner').mkdir(); (output/'source').mkdir(); (output/'logs').mkdir()
    for path in (Path(__file__).resolve(),Path(mc.__file__).resolve(),Path(mc.__file__).resolve().parent/'gyre_pipeline.py'):
        shutil.copy2(path,output/'runner'/path.name)
    shutil.copy2(source/'manifest.json',output/'source/template_manifest.json')
    shutil.copy2(Path(task['directory'])/'gyre.in',output/'source/template_gyre.in')
    if (source/'stellar_source.json').is_file():
        shutil.copy2(source/'stellar_source.json',output/'source/stellar_source.json')
    template_hash=h.file_sha256(source/'manifest.json'); items=[]
    for window in windows:
        child=output/'chunks'/window['chunk_id']; directory=child/'tasks'/task_name
        directory.mkdir(parents=True)
        for relative,digest in original['frozen_sha256'].items():
            destination=child/relative; destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source/relative,destination)
            if h.file_sha256(destination)!=digest: raise ValueError('Copied template input mismatch')
        text=mc.render_input(task['degree'],window['search_min'],window['search_max'],window['n_freq_each'],
            task['weights'],summary_only=original['summary_only'],scout=False,diff_scheme=original['diff_scheme'],
            matrix_type=original['matrix_type'],dx_min=original.get('dx_min'))
        (directory/'gyre.in').write_text(text)
        manifest=json.loads(json.dumps(original))
        manifest.update(created_utc=mc.utc(),output=str(child),template_campaign=str(source),
                        template_manifest_sha256=template_hash,
                        purpose='Padded discovery chunk; all raw roots retained; not a complete tidal catalogue',
                        chunk_ownership=window)
        manifest['frequency'].update(minimum=window['search_min'],maximum=window['search_max'])
        manifest['tasks'][task_name].update(directory=str(directory),n_freq=window['n_freq_each'],
                                           inlist_sha256=h.file_sha256(directory/'gyre.in'))
        mc.write_json(child/'manifest.json',manifest)
        if mc.root_comparison_physics(manifest,task_name)!=physics:
            raise ValueError('Child oscillation physics differs from template')
        items.append(dict(window,campaign=str(child),task=task_name,
                          manifest_sha256=h.file_sha256(child/'manifest.json')))
    provenance={str(path.relative_to(output)):h.file_sha256(path)
                for directory in (output/'runner',output/'source') for path in directory.iterdir()}
    batch={'created_utc':mc.utc(),'output':str(output),'template':str(source),'template_manifest_sha256':template_hash,
           'model_sha256':original['model_sha256'],'eos_sha256':original['eos_sha256'],
           'degree':task['degree'],'frequency_units':'NONE','boundaries':boundaries,'wkb_A':coefficient,
           'summary_only':original['summary_only'],'allow_summary':allow_summary,
           'padding_g_spacings':padding,'samples_per_estimated_g_spacing':samples_per_spacing,
           'python':original['python'],'slurm':original['slurm'],'concurrency':concurrency,
           'maximum_requested_cpus':concurrency*original['slurm']['cpus'],
           'provenance_sha256':provenance,'items':items,'accepted':False,
           'ownership':'[lo,hi), except the final upper endpoint is included; raw padded roots are never cropped',
           'limitations':'WKB sampling is a resource estimate, not a completeness bound. '
                         'Neighbor overlap agreement, scan/spatial convergence and tidal-energy convergence remain required.'}
    mc.write_json(output/'batch.json',batch)
    (output/'batch.sha256').write_text(h.file_sha256(output/'batch.json')+'\n')
    return batch


def load_batch(output):
    output=Path(output).expanduser().resolve(); h=mc.helpers()
    if h.file_sha256(output/'batch.json')!=(output/'batch.sha256').read_text().strip():
        raise ValueError('Batch manifest changed')
    batch=json.loads((output/'batch.json').read_text())
    for relative,digest in batch['provenance_sha256'].items():
        if h.file_sha256(output/relative)!=digest: raise ValueError('Chunk runner or source snapshot changed')
    for item in batch['items']:
        if h.file_sha256(Path(item['campaign'])/'manifest.json')!=item['manifest_sha256']:
            raise ValueError('Child manifest changed')
    return output,batch


def submit(output):
    output,batch=load_batch(output); marker=output/'submission.json'
    # run_task verifies every frozen input again before executing a child.
    for item in batch['items']: validate_template(item['campaign'],batch.get('allow_summary',False))
    if marker.exists(): raise FileExistsError('Prior submission exists: '+str(marker))
    with marker.open('x') as stream: json.dump({'state':'submitting','created_utc':mc.utc()},stream)
    settings=batch['slurm']
    command=['sbatch','--parsable','--job-name=gyre_mode_chunks','--partition='+settings['partition'],
             '--ntasks=1','--cpus-per-task='+str(settings['cpus']),'--mem='+settings['memory'],
             '--time='+settings['walltime'],'--array=0-'+str(len(batch['items'])-1)+'%'+str(batch['concurrency']),
             '--output='+str(output/'logs/chunk-%A_%a.out'),'--error='+str(output/'logs/chunk-%A_%a.err'),
             '--wrap='+shlex.join([batch['python'],str(output/'runner/mode_chunks.py'),'run-item',str(output)])]
    if settings.get('nodelist'): command.insert(2,'--nodelist='+settings['nodelist'])
    try:
        result=subprocess.run(command,capture_output=True,text=True,check=True)
    except (OSError,subprocess.CalledProcessError) as exc:
        mc.write_json(marker,{'state':'submission_failed_or_unknown','error':str(exc),'command':command,'created_utc':mc.utc()})
        raise RuntimeError('Investigate uncertain chunk submission before retry') from exc
    record={'state':'submitted','created_utc':mc.utc(),'sbatch_output':result.stdout.strip(),'command':command}
    mc.write_json(marker,record); return record


def run_item(output, index=None):
    output,batch=load_batch(output)
    index=int(os.environ['SLURM_ARRAY_TASK_ID']) if index is None else index
    if not 0<=index<len(batch['items']): raise ValueError('Array index outside chunk plan')
    item=batch['items'][index]; campaign=Path(item['campaign']); directory=campaign/'tasks'/item['task']
    if (directory/'status.json').exists(): raise FileExistsError(directory/'status.json')
    # Execute the copied template runner, not a different implementation.
    process=subprocess.run([batch['python'],str(campaign/'frozen/mode_campaign.py'),
                            'run-task',str(campaign),item['task']],check=False)
    if process.returncode: raise RuntimeError(f'Chunk runner exited {process.returncode}')
    state=json.loads((directory/'status.json').read_text())
    if state['state'] not in ('finished_unvalidated','empty_unvalidated'):
        raise ValueError('Chunk did not complete successfully')
    report=mc.window_report(campaign,item['task'],detail_threshold=sys.float_info.max)
    rows=report.get('modes',[])
    report.update(chunk_id=item['chunk_id'],ownership={key:item[key] for key in
                  ('ownership_min','ownership_max','ownership_max_inclusive')},
                  owned_ids=[row['id'] for row in rows if owns_frequency(item,row['omega'])],
                  analysis_module_sha256=mc.helpers().file_sha256(Path(mc.__file__).resolve()))
    path=directory/'window_report.json'
    if path.exists(): raise FileExistsError(path)
    mc.write_json(path,report)
    (directory/'window_report.sha256').write_text(mc.helpers().file_sha256(path)+'\n')
    return {'chunk_id':item['chunk_id'],'state':state['state'],'raw_modes':len(rows),
            'owned_modes':len(report['owned_ids']),'accepted':False}


def status(output):
    output,batch=load_batch(output); entries=[]; h=mc.helpers()
    for item in batch['items']:
        directory=Path(item['campaign'])/'tasks'/item['task']; path=directory/'status.json'
        state=json.loads(path.read_text()) if path.is_file() else {'state':'no_runtime_status'}
        entry={'chunk_id':item['chunk_id'],'state':state['state'],'owned_modes':None,'raw_modes':state.get('mode_count')}
        report_path=directory/'window_report.json'
        if report_path.is_file():
            if h.file_sha256(report_path)!=(directory/'window_report.sha256').read_text().strip():
                raise ValueError('Chunk report changed')
            report=json.loads(report_path.read_text())
            if report.get('manifest_sha256')!=item['manifest_sha256'] or report.get('accepted') is not False:
                raise ValueError('Chunk report provenance mismatch')
            entry['owned_modes']=len(report['owned_ids'])
        entries.append(entry)
    return {'output':str(output),'states':dict(Counter(row['state'] for row in entries)),
            'chunks':entries,'accepted':False,'limitations':batch['limitations']}


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--output',required=True);q.add_argument('--template',required=True)
    q.add_argument('--chunks',type=int,default=8);q.add_argument('--padding',type=float,default=2.)
    q.add_argument('--samples-per-spacing',type=float,default=10.);q.add_argument('--concurrency',type=int,default=4)
    q.add_argument('--allow-summary',action='store_true',help='Explicitly permit a full-equation summary-only template; scouts remain forbidden')
    for name in ('submit','run-item','status'):sub.add_parser(name).add_argument('output')
    a=p.parse_args()
    if a.command=='prepare':
        values=vars(a).copy();values.pop('command'); result=prepare(**values)
        print(json.dumps({'output':result['output'],'chunks':len(result['items']),
                          'concurrency':result['concurrency'],'maximum_requested_cpus':result['maximum_requested_cpus'],
                          'accepted':False},indent=2))
    else: print(json.dumps({'submit':submit,'run-item':run_item,'status':status}[a.command](a.output),indent=2))


if __name__=='__main__': main()
