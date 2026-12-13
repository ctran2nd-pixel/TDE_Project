"""Frequency ownership, sampling and immutable scientific-input safeguards."""
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

PIPELINE=Path(__file__).resolve().parents[1]/'pipeline'
sys.path.insert(0,str(PIPELINE))
import mode_chunks as chunks


def template_fixture(tmp_path):
    """Small synthetic background; dummy solver bytes are never executed."""
    source=tmp_path/'template'; frozen=source/'frozen'; (frozen/'lib').mkdir(parents=True)
    (frozen/'input_model.mesa').write_text(
        '3 14982844.6428839 1 1 101\n'
        '1 0 0 0 0 0 1 0 0 1\n'
        '2 .5 0 0 0 0 1 0 40000 1\n'
        '3 1 0 0 0 0 1 0 40000 1\n')
    for name in ('pulse_extras.dat','gyre','lib/libgyre.so','lib/libforum.so',
                 'mode_campaign.py','gyre_pipeline.py'):
        (frozen/name).write_text('frozen bytes: '+name)
    case=source/'tasks/l2_baseline'; case.mkdir(parents=True)
    (case/'gyre.in').write_text(chunks.mc.render_input(2,1.,2.,200,(40.,8.,40.),
                               diff_scheme='COLLOC_GL6',dx_min=1e-11))
    h=chunks.mc.helpers()
    manifest={'output':str(source),'scout_p_isolated':False,'summary_only':False,'baseline_only':True,
              'degrees':[2],'m':0,'frequency':{'minimum':1.,'maximum':2.,'units':'NONE','grids':['LINEAR','INVERSE']},
              'diff_scheme':'COLLOC_GL6','matrix_type':'BAND','dx_min':1e-11,'effective_dx_min':1e-11,
              'model_sha256':h.file_sha256(frozen/'input_model.mesa'),
              'eos_sha256':h.file_sha256(frozen/'pulse_extras.dat'),
              'python':sys.executable,'gyre_directory':'/original/frozen-runtime-location',
              'sdk_root':'/same-sdk','run_environment':{'GFORTRAN_UNBUFFERED_PRECONNECTED':'y'},
              'expected_gyre_version':'7.2.1',
              'slurm':{'partition':'fixture','cpus':16,'memory':'32G','walltime':'12:00:00'},
              'frozen_sha256':{str(p.relative_to(source)):h.file_sha256(p) for p in frozen.rglob('*') if p.is_file()},
              'tasks':{'l2_baseline':{'degree':2,'pass':'baseline','directory':str(case),'n_freq':200,
                  'weights':[40.,8.,40.],'inlist_sha256':h.file_sha256(case/'gyre.in')}}}
    chunks.mc.write_json(source/'manifest.json',manifest)
    (source/'stellar_source.json').write_text('{"provenance":"synthetic source"}\n')
    return source,manifest


def test_shared_half_open_boundaries_and_padding():
    bounds,windows=chunks.make_chunks(1.789,1.791,83000.,chunks=8)
    assert bounds[0]==1.789 and bounds[-1]==1.791
    for i,boundary in enumerate(bounds):
        owned=[j for j,w in enumerate(windows) if chunks.owns_frequency(w,boundary)]
        assert owned==[min(i,7)]
    for i in range(1,8):
        assert chunks.owns_frequency(windows[i-1],math.nextafter(bounds[i],-math.inf))
        assert chunks.owns_frequency(windows[i],math.nextafter(bounds[i],math.inf))
    assert windows[0]['search_min']<bounds[0] and windows[-1]['search_max']>bounds[-1]
    assert not any(chunks.owns_frequency(w,windows[0]['search_min']) for w in windows)
    assert not any(chunks.owns_frequency(w,windows[-1]['search_max']) for w in windows)
    assert [w['estimated_owned_roots'] for w in windows]==pytest.approx(
        [83000*(1/1.789-1/1.791)/8]*8,abs=1e-10)
    for w in windows:
        assert 83000*(1/w['search_min']-1/w['ownership_min'])==pytest.approx(2.)
        assert 83000*(1/w['ownership_max']-1/w['search_max'])==pytest.approx(2.)


def test_both_scan_grids_meet_minimum_planning_density():
    # Wide intervals distinguish the worst local LINEAR density from the
    # uniform g-order/INVERSE density; using only mean density would fail.
    _,windows=chunks.make_chunks(1.,4.,100.,chunks=3,padding=2.,samples_per_spacing=10.)
    for w in windows:
        a,b,n=w['search_min'],w['search_max'],w['n_freq_each']
        assert (b-a)/(n-1)<=a*a/(10*100)
        assert (1/a-1/b)/(n-1)<=1/(10*100)
    for kwargs in ({'samples_per_spacing':9.},{'chunks':0},{'padding':-1.},
                   {'padding':math.inf},{'samples_per_spacing':math.nan}):
        with pytest.raises(ValueError): chunks.make_chunks(1.,2.,100.,**kwargs)
    with pytest.raises(ValueError,match='infinite'):
        chunks.make_chunks(1.,2.,1.,padding=2.)


def test_preparation_preserves_exact_frozen_model_and_solver_settings(tmp_path):
    source,original=template_fixture(tmp_path); output=tmp_path/'chunks'
    source_before=(source/'manifest.json').read_bytes()
    plan=chunks.prepare(output,source,chunks=3,concurrency=2)
    assert plan['concurrency']==2 and plan['maximum_requested_cpus']==32
    assert plan['accepted'] is False and plan['samples_per_estimated_g_spacing']==10
    assert (source/'manifest.json').read_bytes()==source_before
    for item in plan['items']:
        child=Path(item['campaign']); _,manifest,_,task,physics=chunks.validate_template(child)
        assert manifest['frozen_sha256']==original['frozen_sha256']
        assert manifest['model_sha256']==original['model_sha256']
        assert manifest['eos_sha256']==original['eos_sha256']
        assert manifest['dx_min']==original['dx_min']
        assert task['weights']==[40.,8.,40.]
        assert manifest['run_environment']==original['run_environment']
        assert manifest['slurm']==original['slurm']
        assert manifest['sdk_root']==original['sdk_root']
        assert manifest['gyre_directory']==original['gyre_directory']
        assert manifest['diff_scheme']=='COLLOC_GL6' and manifest['matrix_type']=='BAND'
        assert physics==chunks.mc.root_comparison_physics(original,'l2_baseline')
        for relative in original['frozen_sha256']:
            assert (child/relative).read_bytes()==(source/relative).read_bytes()
        assert not (Path(task['directory'])/'status.json').exists()
    assert chunks.status(output)['states']=={'no_runtime_status':3}
    # The source and runner snapshots are part of the sealed batch provenance.
    (output/'source/template_gyre.in').write_text('changed')
    with pytest.raises(ValueError,match='snapshot changed'): chunks.load_batch(output)


def test_scout_unknown_physics_and_corrupt_input_are_rejected(tmp_path):
    source,manifest=template_fixture(tmp_path); path=source/'manifest.json'
    manifest['scout_p_isolated']=True; chunks.mc.write_json(path,manifest)
    with pytest.raises(ValueError,match='full-equation'): chunks.validate_template(source)
    manifest['scout_p_isolated']=False; chunks.mc.write_json(path,manifest)
    case=Path(manifest['tasks']['l2_baseline']['directory']); inlist=case/'gyre.in'
    original=inlist.read_text(); inlist.write_text(original.replace('alpha_pi = 1.0','alpha_pi = 0.0'))
    manifest['tasks']['l2_baseline']['inlist_sha256']=chunks.mc.helpers().file_sha256(inlist)
    chunks.mc.write_json(path,manifest)
    with pytest.raises(ValueError,match='alpha_pi'): chunks.validate_template(source)
    inlist.write_text(original.replace("outer_bound = 'VACUUM'","outer_bound = 'DZIEM'"))
    manifest['tasks']['l2_baseline']['inlist_sha256']=chunks.mc.helpers().file_sha256(inlist)
    chunks.mc.write_json(path,manifest)
    with pytest.raises(ValueError,match='unrecorded settings'): chunks.validate_template(source)
    inlist.write_text(original); manifest['tasks']['l2_baseline']['inlist_sha256']=chunks.mc.helpers().file_sha256(inlist)
    chunks.mc.write_json(path,manifest)
    (source/'frozen/input_model.mesa').write_text('changed')
    with pytest.raises(ValueError,match='Frozen template input changed'): chunks.validate_template(source)


def test_bounded_submission_and_duplicate_guard(tmp_path,monkeypatch):
    source,_=template_fixture(tmp_path); output=tmp_path/'chunks'
    chunks.prepare(output,source,chunks=8,concurrency=8)
    commands=[]
    def fake_run(command,**kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command,0,stdout='123;cluster\n',stderr='')
    monkeypatch.setattr(chunks.subprocess,'run',fake_run)
    record=chunks.submit(output)
    assert record['state']=='submitted' and len(commands)==1
    assert '--array=0-7%8' in commands[0]
    assert '--cpus-per-task=16' in commands[0]
    assert '--mem=32G' in commands[0]
    with pytest.raises(FileExistsError,match='Prior submission'): chunks.submit(output)
    assert len(commands)==1


def test_run_keeps_padded_rows_and_dispatches_copied_template_runner(tmp_path,monkeypatch):
    source,_=template_fixture(tmp_path); output=tmp_path/'chunks'
    plan=chunks.prepare(output,source,chunks=2,concurrency=2)
    item=plan['items'][0]; child=Path(item['campaign']); case=child/'tasks'/item['task']
    rows=[{'id':1,'omega':item['search_min'],'n_pg':-4},
          {'id':2,'omega':item['ownership_min'],'n_pg':-4},
          {'id':3,'omega':item['ownership_max'],'n_pg':-4},
          {'id':4,'omega':item['search_max'],'n_pg':-4}]
    def fake_run(command,**kwargs):
        assert command[1]==str(child/'frozen/mode_campaign.py')
        assert command[2:]==['run-task',str(child),item['task']]
        chunks.mc.write_json(case/'status.json',{'state':'finished_unvalidated','exit_code':0,'mode_count':4})
        (case/'summary.h5').write_bytes(b'raw summary is retained')
        return subprocess.CompletedProcess(command,0)
    def fake_report(campaign,task,detail_threshold):
        assert campaign==child and task==item['task'] and detail_threshold==sys.float_info.max
        return {'state':'baseline_discovery_only','manifest_sha256':item['manifest_sha256'],
                'modes':rows,'mode_count':4,'accepted':False}
    monkeypatch.setattr(chunks.subprocess,'run',fake_run)
    monkeypatch.setattr(chunks.mc,'window_report',fake_report)
    result=chunks.run_item(output,index=0)
    assert result['raw_modes']==4 and result['owned_modes']==1 and result['accepted'] is False
    assert (case/'summary.h5').read_bytes()==b'raw summary is retained'
    report=json.loads((case/'window_report.json').read_text())
    assert report['modes']==rows and report['owned_ids']==[2]
    assert chunks.status(output)['chunks'][0]['owned_modes']==1
    with pytest.raises(FileExistsError):chunks.run_item(output,index=0)


def test_summary_template_requires_explicit_opt_in_and_preserves_output_choice(tmp_path):
    source,manifest=template_fixture(tmp_path); task=manifest['tasks']['l2_baseline']
    manifest['summary_only']=True
    inlist=Path(task['directory'])/'gyre.in'
    inlist.write_text(chunks.mc.render_input(2,1.,2.,200,(40.,8.,40.),summary_only=True,
                                            diff_scheme='COLLOC_GL6',dx_min=1e-11))
    task['inlist_sha256']=chunks.mc.helpers().file_sha256(inlist)
    chunks.mc.write_json(source/'manifest.json',manifest)
    with pytest.raises(ValueError,match='detailed'):chunks.validate_template(source)
    output=tmp_path/'summary_chunks'
    plan=chunks.prepare(output,source,chunks=2,concurrency=2,allow_summary=True)
    assert plan['summary_only'] is True and plan['allow_summary'] is True
    for item in plan['items']:
        _,child,_,child_task,_=chunks.validate_template(item['campaign'],allow_summary=True)
        assert child['summary_only'] is True and child['scout_p_isolated'] is False
        text=(Path(child_task['directory'])/'gyre.in').read_text()
        assert 'detail_item_list' not in text and 'summary_item_list' in text
        assert 'alpha_pi = 1.0' in text and child['frozen_sha256']==manifest['frozen_sha256']
    manifest['scout_p_isolated']=True;chunks.mc.write_json(source/'manifest.json',manifest)
    with pytest.raises(ValueError,match='full-equation'):chunks.validate_template(source,allow_summary=True)
