"""Photo continuation must preserve state and fail closed on a fresh start."""
import importlib.util
import math
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

MODULE=Path(__file__).resolve().parents[1]/'pipeline/redgiant_runs.py'
SPEC=importlib.util.spec_from_file_location('redgiant_restart_tested',MODULE)
rg=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(rg)


def test_pinned_preparation_and_execution_require_the_same_node(monkeypatch):
    monkeypatch.setattr(rg.os,'uname',lambda:SimpleNamespace(nodename='typhon-node5.sns.ias.edu'))
    rg.validate_target_node(None)
    rg.validate_target_node('typhon-node5')
    with pytest.raises(ValueError,match='differs from current host'):
        rg.validate_target_node('typhon-node15')
    with pytest.raises(ValueError,match='one plain Slurm node'):
        rg.validate_target_node('typhon-node[5-15]')


def known_photo(path):
    # 6d0b0f2 photo_out.f90 sequential records; only state fields used here.
    sizes=[4,4,508,256,4,20,4,40,104,1280,4,24,4,1712,4,8,120,240,120]
    records=[bytearray(size) for size in sizes]
    struct.pack_into('<i',records[0],0,1)
    for offset,value in ((12,1687),(72,49),(80,760)):
        struct.pack_into('<i',records[2],offset,value)
    for offset,value in ((84,3.),(140,1e6*31557600.),(148,2e5*31557600.)):
        struct.pack_into('<d',records[2],offset,value)
    records[3][:]=b'mesa_49.net'.ljust(256,b' ')
    struct.pack_into('<d',records[11],8,2.5e5*31557600.)
    struct.pack_into('<i',records[18],0,1)
    with path.open('wb') as stream:
        for record in records:
            marker=struct.pack('<i',len(record)); stream.write(marker+record+marker)
    return path


def test_photo_contract_and_corrupt_record(tmp_path):
    path=known_photo(tmp_path/'x760')
    state=rg.photo_metadata_6d0b(path)
    assert (state['model_number'],state['num_zones'],state['species'])==(760,1687,49)
    assert state['net_name']=='mesa_49.net' and state['radius_guard_armed']
    assert state['time_seconds']/31557600.==pytest.approx(1e6)
    assert state['dt_next_seconds']/31557600.==pytest.approx(2.5e5)
    assert not state['using_revised_max_years_for_timestep']
    damaged=bytearray(path.read_bytes()); damaged[8]=99; path.write_bytes(damaged)
    with pytest.raises(ValueError,match='Corrupt'):
        rg.photo_metadata_6d0b(path)


def test_matched_inlists_differ_only_in_spatial_coefficient():
    original="""&star_job
 create_pre_main_sequence_model = .true.
 change_initial_net = .true.
 new_net_name = 'mesa_49.net'
/
&controls
 mesh_delta_coeff = 1.0
 mixing_length_alpha = 2.0
 num_cells_for_smooth_brunt_B = 0
 log_Rsurf_upper_limit = 1.60205999133
/
"""
    control=rg.restart_inlist(original,1.,1e4,16000)
    refined=rg.restart_inlist(original,.25,1e4,16000)
    assert control.replace('mesh_delta_coeff = 1 ','mesh_delta_coeff = 0.25 ')==refined
    assert 'max_years_for_timestep = 10000' in control
    assert 'max_allowed_nz = 16000' in control
    assert 'create_pre_main_sequence_model = .false.' in control
    assert 'change_initial_net = .false.' in control
    assert 'set_initial_dt' not in control and 'limit_initial_dt' not in control
    for unchanged in ("new_net_name = 'mesa_49.net'",'mixing_length_alpha = 2.0',
                      'num_cells_for_smooth_brunt_B = 0','log_Rsurf_upper_limit = 1.60205999133'):
        assert unchanged in control and unchanged in refined


def restart_endpoint(tmp_path):
    case=tmp_path; (case/'LOGS').mkdir()
    photo=known_photo(case/'restart_photo'); metadata=rg.photo_metadata_6d0b(photo)
    names=['model_number','num_zones','star_age','star_mass','log_R','log_dt',
           'center_h1','center_he4','center_c12','center_o16']
    rows=[[761,1700,1001000,3,1.45,3,0,0,.43,.55],
          [762,1701,1002000,3,math.log10(40),3,0,0,.43,.55]]
    history='1 2\nmsun rsun\n1 1\n\n'+' '.join(str(i+1) for i in range(len(names)))+'\n'
    history+=' '.join(names)+'\n'+'\n'.join(' '.join(map(str,row)) for row in rows)+'\n'
    (case/'LOGS/history.data').write_text(history)
    (case/'model.profile').write_text('1 2 3 4 5\nmodel_number star_mass center_h1 center_he4 photosphere_r\n762 3 0 0 40\n')
    (case/'model.mesa').write_text('2 3 40 1 101\n1 0 0 0 0 0 1 0 0 1.6666666666666667\n2 40 3 0 0 0 1 0 0 1.6666666666666667\n')
    (case/'pulse_extras.dat').write_text('# n M R L: 2 3 40 1\n# columns\n1 0 1 1.6666666666666667 0 0 0 0 0 0 0 0\n2 40 1 1.6666666666666667 0 0 0 0 0 0 0 0\n')
    (case/'run.log').write_text(' read restart_photo\ntermination code: log_Rsurf_upper_limit\n')
    info={'parameters':{'log_Rsurf_upper_limit':math.log10(40),'when_to_stop_rtol':1e-6,'when_to_stop_atol':1e-7},
          'restart':{'metadata':metadata,'photo_sha256':rg.digest(photo),
                     'history_state':{'star_age':1e6},'max_years_for_timestep':1e4}}
    return case,info


def test_inherited_guard_is_validated_without_a_new_arming_message(tmp_path):
    case,info=restart_endpoint(tmp_path)
    result=rg.assess(case,info,'log_Rsurf_upper_limit',0)
    assert result['state']=='completed' and result['guard_inherited_from_photo']
    assert result['guard_arming']==[]
    assert all(result['checks'].values())
    (case/'run.log').write_text('create pre-main-sequence model\ntermination code: log_Rsurf_upper_limit\n')
    failed=rg.assess(case,info,'log_Rsurf_upper_limit',0)
    assert failed['state']=='failed_validation'
    assert not failed['checks']['restart_photo_loaded']
    assert not failed['checks']['restart_no_pms_creation']
    assert not failed['checks']['guard_armed']


def test_wrong_restart_model_or_time_is_not_accepted(tmp_path):
    case,info=restart_endpoint(tmp_path)
    path=case/'LOGS/history.data'
    path.write_text(path.read_text().replace('761 1700 1001000','1 1700 100'))
    result=rg.assess(case,info,'log_Rsurf_upper_limit',0)
    assert result['state']=='failed_validation'
    assert not result['checks']['restart_model_number']
    assert not result['checks']['restart_first_accepted_model']


def test_restored_photo_row_cannot_hide_an_excessive_first_step(tmp_path):
    case,info=restart_endpoint(tmp_path)
    path=case/'LOGS/history.data'; lines=path.read_text().splitlines()
    restored='760 1687 1000000 3 1.447 5.3 0 0 .43 .55'
    excessive='761 1700 1020000 3 1.45 4.301029995663981 0 0 .43 .55'
    lines[6:]=[restored,excessive,lines[-1]]
    path.write_text('\n'.join(lines)+'\n')
    result=rg.assess(case,info,'log_Rsurf_upper_limit',0)
    assert result['first_restart_history']['model_number']==760
    assert result['first_accepted_restart_history']['model_number']==761
    assert result['checks']['restart_model_number']
    assert result['checks']['restart_initial_row_age']
    assert result['checks']['restart_first_accepted_model']
    assert not result['checks']['restart_age_and_first_step']
    assert not result['checks']['restart_first_accepted_log_dt']
    assert result['state']=='failed_validation'
