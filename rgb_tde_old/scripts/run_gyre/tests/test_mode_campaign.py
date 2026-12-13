"""Scientific limits and fail-closed checks for the finite GYRE campaign."""
import importlib.util
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1] / 'pipeline' / 'mode_campaign.py'
SPEC = importlib.util.spec_from_file_location('mode_campaign_tested', MODULE)
mc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mc)


def test_explicit_grid_floor_preserves_default_and_full_equations():
    args = (2, 1.8846, 1.8850, 200, (20., 4., 20.))
    default = mc.render_input(*args, diff_scheme='COLLOC_GL6')
    assert default == mc.render_input(*args, diff_scheme='COLLOC_GL6', dx_min=None)
    assert 'dx_min' not in default
    refined = mc.render_input(*args, diff_scheme='COLLOC_GL6', dx_min=1e-10)
    assert refined.replace('  dx_min = 1e-10\n', '') == default
    assert all(line in refined for line in ('alpha_pi = 1.0', 'alpha_gam = 1.0',
                                            'alpha_grv = 1.0', "matrix_type = 'BAND'"))
    for invalid in (0., -1., float('nan'), float('inf')):
        with pytest.raises(ValueError, match='dx_min'):
            mc.render_input(*args, dx_min=invalid)


def test_local_phase_cycles_use_log_radius_and_do_not_bridge_jumps():
    # One logarithmic interval at chi=2*pi is exactly one wave cycle.
    # The repeated exp(2) radius is a jump; the right side has twice chi.
    x=np.array([0.,1.,math.e,math.e**2,math.e**2,math.e**3])
    chi=2*math.pi*np.array([0.,1.,1.,1.,2.,2.])
    indices,cycles=mc.phase_cycles_per_cell(x,chi)
    assert indices.tolist()==[1,2,4]
    assert cycles==pytest.approx([1.,1.,2.],rel=1e-14)
    corrupted=chi.copy(); corrupted[2]=float('nan')
    with pytest.raises(ValueError,match='wavenumber'):
        mc.phase_cycles_per_cell(x,corrupted)
    with pytest.raises(ValueError,match='grid'):
        mc.phase_cycles_per_cell(x[::-1],chi)


def constant_density_fixture(tmp_path, phase=1, perturb=0):
    """M=4π/3, R=1, rho=1, xi_r=phase*(1+perturb*x²), xi_h=0."""
    model = tmp_path / 'model.mesa'
    model.write_text('2 4.1887902047863905 1 1 101\n'
                     '1 0 0 0 0 0 1 0 0 1\n2 1 0 0 0 0 1 0 0 1\n')
    detail = tmp_path / f'detail_{phase}_{perturb}.h5'
    x = np.array([0, .125, .25, .375, .5, .5, .625, .75, .875, 1.])
    with h5py.File(detail, 'w') as f:
        f['x'] = x
        f['rho'] = np.ones_like(x)
        f['xi_r'] = phase * (1 + perturb * x**2)
        f['xi_h'] = np.zeros_like(x)
    return model, detail


def test_uniform_sphere_norm_overlap_and_quadrature(tmp_path):
    model, detail = constant_density_fixture(tmp_path)
    for order in (4, 8):
        result = mc.high_order_mode_integrals(detail, model, 2, order)
        # rho_bar=3/(4π), I=rho_bar/3, Q=2*rho_bar/4, C2=2*rho_bar.
        assert result['inertia'] == pytest.approx(1/(4*math.pi), rel=1e-12)
        assert result['overlap_numerator_real'] == pytest.approx(3/(8*math.pi), rel=1e-12)
        assert result['forcing_norm'] == pytest.approx(3/(2*math.pi), rel=1e-12)
        assert result['strength_fraction'] == pytest.approx(3/8, rel=1e-12)
        assert result['normalized_overlap_real']**2 == pytest.approx(result['strength'], rel=1e-12)
    assert mc.native_overlap_strength(2, 4*math.pi) == pytest.approx(4)


def test_shape_is_phase_invariant_and_detects_distortion(tmp_path):
    _, original = constant_density_fixture(tmp_path)
    _, phased = constant_density_fixture(tmp_path, phase=1j)
    _, distorted = constant_density_fixture(tmp_path, perturb=.2)
    assert mc.cubic_eigenfunction_distance(original, phased, 2, 8) < 1e-7
    assert mc.cubic_eigenfunction_distance(original, distorted, 2, 8) > 1e-3
    d4 = mc.cubic_eigenfunction_distance(original, distorted, 2, 4)
    d8 = mc.cubic_eigenfunction_distance(original, distorted, 2, 8)
    assert d4 == pytest.approx(d8, abs=1e-10)


def test_missing_and_duplicate_full_mode_orders_are_not_accepted():
    rows = [{'l': 2, 'n_pg': 1, 'omega': 3.}, {'l': 2, 'n_pg': 3, 'omega': 4.}]
    assert mc.validate_mode_rows(rows)['2'] == [2]
    with pytest.raises(ValueError, match='Duplicate'):
        mc.validate_mode_rows(rows + [{'l': 2, 'n_pg': 1, 'omega': 5.}])


def test_campaign_pending_missing_exit_and_tampering(tmp_path):
    frozen = tmp_path / 'frozen'
    frozen.mkdir()
    model = frozen / 'input_model.mesa'
    model.write_text('fixture')
    tasks = {}
    for name in ('baseline', 'dense_scan', 'dense_grid'):
        case = tmp_path / 'tasks' / ('l2_' + name)
        case.mkdir(parents=True)
        (case / 'gyre.in').write_text('fixture')
        tasks['l2_' + name] = {'directory': str(case), 'inlist_sha256': mc.helpers().file_sha256(case/'gyre.in')}
    manifest = {'degrees': [2], 'tasks': tasks, 'scout_p_isolated': False, 'summary_only': False,
                'expected_gyre_version': '7.2.1',
                'frozen_sha256': {'frozen/input_model.mesa': mc.helpers().file_sha256(model)}}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    assert mc.analyze_campaign(tmp_path)['degrees']['2']['state'] == 'pending'
    baseline = Path(tasks['l2_baseline']['directory'])
    mc.write_json(baseline/'status.json', {'state': 'finished_unvalidated'})
    result = mc.analyze_campaign(tmp_path)
    assert result['degrees']['2']['state'] == 'failed'
    assert result['degrees']['2']['passes']['baseline']['state'] == 'invalid_output'
    (baseline/'summary.h5').write_bytes(b'altered')
    (baseline/'gyre.log').write_text('fixture')
    mc.write_json(baseline/'status.json', {'state': 'finished_unvalidated', 'exit_code': 0,
                  'gyre_version': '7.2.1', 'summary_sha256': 'not-the-current-hash', 'log_sha256': 'unused'})
    result = mc.analyze_campaign(tmp_path)
    assert result['degrees']['2']['state'] == 'failed'
    assert 'hash changed' in result['degrees']['2']['passes']['baseline']['error']
    assert result['accepted'] is False


def test_numerical_comparison_is_json_serializable(tmp_path, monkeypatch):
    model, detail = constant_density_fixture(tmp_path)
    roots = [
        {'l': 2, 'n_pg': n, 'omega': frequency, 'strength': .1,
         'detail': str(detail), 'partial': False, 'root': {'quality_flag': False}}
        for n, frequency in ((1, 3.), (2, 4.))
    ]
    monkeypatch.setattr(mc, 'read_modes', lambda path, degree, allow_partial: (roots, {'2': []}))
    result = mc.compare_passes('a', 'b', 2, .5, model)
    assert result['passed']
    assert isinstance(result['modes'][0]['strength_converged'], bool)
    json.dumps(result, allow_nan=False)


def test_summary_only_window_preserves_roots_and_rejects_tampering(tmp_path):
    frozen = tmp_path/'frozen'
    frozen.mkdir()
    model = frozen/'input_model.mesa'
    model.write_text('3 4.1887902047863905 1 1 101\n'
                     '1 0 0 0 0 0 1 0 0 1\n'
                     '2 .5 0 0 0 0 1 0 0 1\n'
                     '3 1 0 0 0 0 1 0 0 1\n')
    case = tmp_path/'tasks/l2_baseline'
    case.mkdir(parents=True)
    (case/'gyre.in').write_text('fixture')
    h = mc.helpers()
    manifest = {'degrees':[2], 'summary_only':True, 'scout_p_isolated':False,
                'expected_gyre_version':'7.2.1', 'frequency':{'minimum':1.,'maximum':5.},
                'frozen_sha256':{'frozen/input_model.mesa':h.file_sha256(model)},
                'tasks':{'l2_baseline':{'degree':2,'directory':str(case),
                                         'inlist_sha256':h.file_sha256(case/'gyre.in')}}}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    assert mc.window_report(tmp_path,'l2_baseline')['state'] == 'not_started'
    with h5py.File(case/'summary.h5','w') as f:
        columns={'id':[1,2,3], 'l':[2,2,2], 'm':[0,0,0], 'n_pg':[1,2,3],
                 'n_p':[1,2,3], 'n_g':[0,0,0], 'omega':[2.,3.,4.],
                 'E':[4*math.pi]*3, 'Q':[.1,.2,.3]}
        for key,values in columns.items(): f[key]=values
    (case/'gyre.log').write_text('Root Solving\n2 0 1 1 0 2 0 1e-12 5\n'
                                 '2 0 2 2 0 3 0 1e-12 5\n2 0 3 3 0 4 0 1e-12 5\nTime elapsed : 1 s\n')
    mc.write_json(case/'status.json', {'state':'finished_unvalidated', 'exit_code':0,
                  'gyre_version':'7.2.1', 'mode_count':3, 'detail_sha256':{},
                  'summary_sha256':h.file_sha256(case/'summary.h5'), 'log_sha256':h.file_sha256(case/'gyre.log')})
    report = mc.window_report(tmp_path,'l2_baseline',edge_count=1)
    assert report['state']=='baseline_discovery_only' and report['accepted'] is False
    assert len(report['modes'])==3 and report['ranked_mode_ids']==[3,2,1]
    assert report['edge_tails']['low'][0]['id']==1 and report['edge_tails']['high'][0]['id']==3
    assert all(row['high_order'] is None for row in report['modes'])
    with (case/'gyre.log').open('a') as stream: stream.write('tamper')
    with pytest.raises(ValueError,match='hash changed'):
        mc.window_report(tmp_path,'l2_baseline')


def test_frequency_matching_keeps_distinct_same_label_modes(tmp_path):
    model, _ = constant_density_fixture(tmp_path)
    x = np.array([0., .125, .25, .375, .5, .5, .625, .75, .875, 1.])
    paths = []
    for name, shape in [('radial_constant', np.ones_like(x)), ('orthogonal', x-.75)]:
        path=tmp_path/(name+'.h5')
        with h5py.File(path,'w') as f:
            f['x']=x; f['rho']=np.ones_like(x); f['xi_r']=shape; f['xi_h']=np.zeros_like(x)
        paths.append(str(path))
    # Under weight rho*x², the two shapes are orthogonal: ∫x²(x-3/4)dx=0.
    assert mc.cubic_eigenfunction_distance(paths[0],paths[1],8,8)==pytest.approx(math.sqrt(2),abs=1e-10)
    def row(mode_id, omega, detail):
        return {'id':mode_id,'l':8,'n_pg':-4,'n_p':1,'n_g':5,'omega':omega,
                'detail':detail,'strength':.1,'root':{'quality_flag':False}}
    left=[row(1,2.,paths[0]),row(2,3.,paths[1])]
    right=[row(20,3.+1e-7,paths[1]),row(10,2.+1e-7,paths[0])]
    result=mc.compare_unique_roots(left,right,model,8)
    assert result['accepted'] is False and result['diagnostic_checks_pass']
    assert [(p['left']['id'],p['right']['id']) for p in result['matched']]==[(1,10),(2,20)]
    assert len(result['matched'])==2 and not result['unmatched_left'] and not result['unmatched_right']
    assert all(p['left']['n_pg']==-4 and p['right']['n_pg']==-4 for p in result['matched'])

    shifted=[row(10,2.03,paths[0]),row(20,3.,paths[1])]
    failed_frequency=mc.compare_unique_roots(left,shifted,model,8)
    assert not failed_frequency['diagnostic_checks_pass']
    assert [p['id'] for p in failed_frequency['unmatched_left']]==[1]
    assert failed_frequency['rejected_mutual_neighbors']

    swapped=[row(10,2.,paths[1]),row(20,3.,paths[0])]
    failed_shape=mc.compare_unique_roots(left,swapped,model,8)
    assert not failed_shape['diagnostic_checks_pass']
    assert all(p['shape_distance']>1e-3 for p in failed_shape['matched'])


def test_campaign_root_comparison_checks_hashes_and_gyre_id_quirk(tmp_path):
    h=mc.helpers()
    x=np.array([0.,.25,.5,.5,.75,1.])
    def campaign(name, variables):
        base=tmp_path/name; frozen=base/'frozen'; lib=frozen/'lib'; lib.mkdir(parents=True)
        files={'input_model.mesa':b'2 4.1887902047863905 1 1 101\n1 0 0 0 0 0 1 0 0 1\n2 1 0 0 0 0 1 0 0 1\n',
               'pulse_extras.dat':b'eos', 'gyre':b'binary', 'lib/libgyre.so':b'gyre lib',
               'lib/libforum.so':b'forum lib'}
        for rel,content in files.items(): (frozen/rel).write_bytes(content)
        case=base/'tasks/l8_baseline'; case.mkdir(parents=True)
        text=mc.render_input(8,1.,4.,10,(20.,4.,20.)).replace("variables_set = 'GYRE'",f"variables_set = '{variables}'")
        (case/'gyre.in').write_text(text)
        with h5py.File(case/'summary.h5','w') as f:
            for key,values in {'id':[1,2], 'l':[8,8], 'm':[0,0], 'n_pg':[-4,-4],
                               'n_p':[1,1], 'n_g':[5,5], 'omega':[2.,3.],
                               'omega_int':[2.002,2.997],
                               'E':[4*math.pi]*2, 'Q':[.1,.2]}.items():f[key]=values
        detail_hashes={}
        for i,shape in [(1,np.ones_like(x)),(2,x-.75)]:
            detail=case/f'detail.id{i}.l8.n-4.h5'
            with h5py.File(detail,'w') as f:
                for key,value in {'id':999, 'l':8,'m':0,'n_pg':-4,'n_p':1,'n_g':5,'omega':float(i+1)}.items():f.attrs[key]=value
                for key,value in {'x':x,'rho':np.ones_like(x),'xi_r':shape,'xi_h':np.zeros_like(x)}.items():f[key]=value
                for key in ('c_1','As','V_2','Gamma_1','M_r','P','eul_P','lag_P','eul_Phi','deul_Phi','eul_rho'):f[key]=np.ones_like(x)
            detail_hashes[detail.name]=h.file_sha256(detail)
        (case/'gyre.log').write_text('Root Solving\n8 0 -4 1 5 2 0 1e-12 5\n8 0 -4 1 5 3 0 1e-12 5\nTime elapsed : 1 s\n')
        manifest={'frequency':{'minimum':1.,'maximum':4.,'units':'NONE'}, 'summary_only':False,
                  'scout_p_isolated':False,'matrix_type':'BAND','diff_scheme':'COLLOC_GL4',
                  'expected_gyre_version':'7.2.1','sdk_root':'fixture-sdk','variables_set':variables,
                  'model_sha256':h.file_sha256(frozen/'input_model.mesa'),
                  'eos_sha256':h.file_sha256(frozen/'pulse_extras.dat'),
                  'frozen_sha256':{f'frozen/{rel}':h.file_sha256(frozen/rel) for rel in files},
                  'tasks':{'l8_baseline':{'degree':8,'directory':str(case),'weights':[20,4,20],
                                          'inlist_sha256':h.file_sha256(case/'gyre.in')}}}
        (base/'manifest.json').write_text(json.dumps(manifest))
        mc.write_json(case/'status.json',{'state':'finished_unvalidated','exit_code':0,'gyre_version':'7.2.1',
                      'mode_count':2,'detail_sha256':detail_hashes,'summary_sha256':h.file_sha256(case/'summary.h5'),
                      'log_sha256':h.file_sha256(case/'gyre.log')})
        return base,case
    left,left_case=campaign('left','GYRE');right,_=campaign('right','JCD')
    result=mc.compare_root_campaigns(left,'l8_baseline',right,'l8_baseline')
    assert result['accepted'] is False and result['diagnostic_checks_pass']
    assert len(result['matched'])==2 and result['left']['root_diagnostics']['duplicate_orders']=={'-4':2}
    plotted=mc.resolution_summary_series(left,'l8_baseline')
    assert [r['id'] for r in plotted['rows']]==[1,2]
    assert all(r['n_pg']==-4 for r in plotted['rows'])
    assert [r['integral_frequency_residual'] for r in plotted['rows']]==pytest.approx([.001,.001])
    # For rho=1 the modes 1 and x-3/4 are exactly orthogonal under x^2 dx.
    orthogonal=mc.adjacent_orthogonality(left,'l8_baseline')
    assert orthogonal['accepted'] is False and orthogonal['pair_count']==1
    pair=orthogonal['pairs'][0]
    assert (pair['left']['id'],pair['right']['id'])==(1,2)
    assert pair['left']['n_pg']==pair['right']['n_pg']==-4
    assert pair['normalized_absolute_inner_gauss8']<1e-12
    assert pair['quadrature_difference']<1e-12
    with (left_case/'gyre.log').open('a') as stream: stream.write('tamper')
    with pytest.raises(ValueError,match='hash changed'):
        mc.compare_root_campaigns(left,'l8_baseline',right,'l8_baseline')


def test_intermediate_plan_merges_only_overlapping_windows_and_retains_locators():
    candidates=[{'minimum':1.,'maximum':2.,'locators':[{'id':'raw'}]},
                {'minimum':1.5,'maximum':2.5,'locators':[{'id':'rayleigh'}]},
                {'minimum':3.,'maximum':4.,'locators':[{'id':'other'}]}]
    merged=mc.merge_overlapping_windows(candidates)
    assert [(x['minimum'],x['maximum']) for x in merged]==[(1.,2.5),(3.,4.)]
    assert [x['id'] for x in merged[0]['locators']]==['raw','rayleigh']
    assert [x['id'] for x in candidates[0]['locators']]==['raw']
    plan={'windows':[{'window_id':'a','initial':True},{'window_id':'b','initial':False}]}
    assert [x['window_id'] for x in mc.select_intermediate_windows(plan)]==['a']
    assert [x['window_id'] for x in mc.select_intermediate_windows(plan,['b'])]==['b']
    with pytest.raises(ValueError,match='unknown'):
        mc.select_intermediate_windows(plan,['not-in-plan'])


def test_intermediate_arrays_are_bounded_and_not_double_submitted(tmp_path,monkeypatch):
    from types import SimpleNamespace
    batch={'python':'python','partition':'typhon','cpus':8,'walltime':'06:00:00',
           'concurrency_per_group':3,'groups':{'small':{'memory':'4G','items':[{},{}]},
                                              'large':{'memory':'16G','items':[{}]}}}
    (tmp_path/'batch.json').write_text(json.dumps(batch))
    calls=[]
    def fake_run(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(stdout='12345\n')
    monkeypatch.setattr(mc.subprocess,'run',fake_run)
    mc.submit_intermediate_batch(tmp_path)
    assert len(calls)==2
    assert all(any(v.startswith('--array=') and v.endswith('%3') for v in c) for c in calls)
    assert {'--mem=4G','--mem=16G'} <= {v for command in calls for v in command}
    mc.submit_intermediate_batch(tmp_path)
    assert len(calls)==2
    mc.write_json(tmp_path/'submission_small.json',{'state':'submitting'})
    with pytest.raises(RuntimeError,match='uncertain'):
        mc.submit_intermediate_batch(tmp_path)


def test_closed_empty_search_is_not_confused_with_missing_or_malformed_roots(tmp_path):
    log=tmp_path/'gyre.log'
    log.write_text('Mode parameters\n l : 4\n m : 0\nRoot Solving\n l m n_pg n_p n_g Re(omega) Im(omega) chi n_iter\n Time elapsed : 0.01 s\n')
    assert mc.gyre_log_has_closed_empty_search(log,4)
    assert not mc.gyre_log_has_closed_empty_search(log,5)
    log.write_text('Mode parameters\n l : 4\n m : 0\nRoot Solving\n l m n_pg n_p n_g Re(omega) Im(omega) chi n_iter\n')
    assert not mc.gyre_log_has_closed_empty_search(log,4)
    log.write_text('Mode parameters\n l : 4\n m : 0\nRoot Solving\n 4 0 -1 broken-root\n Time elapsed : 0.01 s\n')
    assert not mc.gyre_log_has_closed_empty_search(log,4)
    log.write_text('Mode parameters\n l : 4\n m : 0\nRoot Solving\n Time elapsed : 0.01 s\nRoot Solving\n Time elapsed : 0.01 s\n')
    assert not mc.gyre_log_has_closed_empty_search(log,4)


@pytest.mark.parametrize('root_table, expected', [
    ('Root Solving\n l m n_pg n_p n_g Re(omega) Im(omega) chi n_iter\n Time elapsed : 0.01 s\n','empty_unvalidated'),
    ('Root Solving\n 4 0 -1 malformed-root\n Time elapsed : 0.01 s\n','failed'),
])
def test_successful_empty_search_is_explicit_not_completed(tmp_path,monkeypatch,root_table,expected):
    from types import SimpleNamespace
    case=tmp_path/'tasks/l4_baseline';case.mkdir(parents=True)
    (case/'gyre.in').write_text('fixture')
    h=mc.helpers()
    manifest={'tasks':{'l4_baseline':{'degree':4,'directory':str(case),'inlist_sha256':h.file_sha256(case/'gyre.in')}},
              'frozen_sha256':{},'sdk_root':str(tmp_path/'sdk'),'gyre_directory':str(tmp_path/'gyre'),
              'slurm':{'cpus':1},'expected_gyre_version':'7.2.1','summary_only':True}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    def fake_run(command,**kwargs):
        kwargs['stdout'].write('gyre [7.2.1]\nMode parameters\n l : 4\n m : 0\n'+root_table)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(mc.subprocess,'run',fake_run)
    result=mc.run_task(tmp_path,'l4_baseline')
    assert result['state']==expected
    assert result['state']!='finished_unvalidated'
    if expected=='empty_unvalidated':
        assert result['mode_count']==0 and result['exit_code']==0


def test_intermediate_report_preserves_existing_results_and_records_scheduler(tmp_path,monkeypatch):
    from types import SimpleNamespace
    h=mc.helpers(); plan={'windows':[{'window_id':'a'},{'window_id':'b'},{'window_id':'c'}]}
    (tmp_path/'plan.json').write_text(json.dumps(plan));items=[]
    for name,state in [('a','finished_unvalidated'),('b','running')]:
        campaign=tmp_path/'windows'/name;task=campaign/'tasks/l3_baseline';task.mkdir(parents=True)
        (campaign/'manifest.json').write_text(json.dumps({'name':name}))
        mc.write_json(task/'status.json',{'state':state})
        items.append({'window_id':name,'campaign':str(campaign),'task':'l3_baseline',
                      'manifest_sha256':h.file_sha256(campaign/'manifest.json')})
    batch={'plan_sha256':h.file_sha256(tmp_path/'plan.json'),'runner_sha256':{},
           'groups':{'small':{'items':items},'large':{'items':[]}}}
    (tmp_path/'batch.json').write_text(json.dumps(batch))
    mc.write_json(tmp_path/'submission_small.json',{'state':'submitted','sbatch_output':'12345;cluster'})
    def fake_window(campaign,task):
        return {'manifest_sha256':h.file_sha256(Path(campaign)/'manifest.json'),
                'accepted':False,'state':'baseline_discovery_only','mode_count':7}
    monkeypatch.setattr(mc,'window_report',fake_window)
    calls=[]
    def fake_run(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0,stdout='12345_1|12347|OUT_OF_MEMORY|0:125|00:01:00|4G\n12345_1.batch|12347.batch|COMPLETED|0:0|00:01:00|4G\n',stderr='')
    monkeypatch.setattr(mc.subprocess,'run',fake_run)
    result=mc.report_intermediate_batch(tmp_path,scheduler=True)
    assert result['accepted'] is False
    assert result['local_status']['states']=={'finished_unvalidated':1,'running':1,'planned':1}
    assert result['scheduler_snapshot']['job_ids']==['12345'] and calls[0][0]=='sacct'
    running=next(x for x in result['windows'] if x['window_id']=='b')
    assert running['local_state']=='running' and running['scheduler_state']=='OUT_OF_MEMORY'
    assert running['scheduler_raw_job_id']=='12347'
    assert any('JobID%80,JobIDRaw,State%30' in x for x in calls[0]) and '--array' in calls[0]
    assert running['scheduler_exit_code']=='0:125' and running['effective_state']=='scheduler_out_of_memory'
    assert result['effective_states']['scheduler_out_of_memory']==1
    assert (tmp_path/'windows/a/baseline_report.json').exists()
    assert not (tmp_path/'windows/b/baseline_report.json').exists()
    assert (tmp_path/'batch_report.json').exists()
    with pytest.raises(FileExistsError): mc.report_intermediate_batch(tmp_path,scheduler=True)


def test_only_strongest_8m_rayleigh_seed_is_widened():
    band=[.1,80.]; original=[2.99,3.01]
    window,broaden=mc.intermediate_locator_window('8M_40R','rayleigh',7,7,3.,original,band)
    assert broaden and window==pytest.approx([2.94,3.06])
    for label,kind,scout_id in [('3M_40R','rayleigh',7),('8M_40R','raw',7),('8M_40R','rayleigh',8)]:
        window,broaden=mc.intermediate_locator_window(label,kind,scout_id,7,3.,original,band)
        assert not broaden and window==original
