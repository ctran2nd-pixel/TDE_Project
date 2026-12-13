"""Checks for WKB ownership, full-equation preparation, and tamper failure."""
import json
import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import full_l2_batch as batch


def test_inverse_partition_and_padding():
    # Independent integral: uniform inverse-frequency intervals each own at most 300 modes.
    a=84351.30746852329
    windows=sorted(batch.make_windows(a,300), key=lambda x:x['ownership_min'])
    assert len(windows)==278
    assert windows[0]['ownership_min']==1 and windows[-1]['ownership_max']==80
    for left,right in zip(windows,windows[1:]):
        boundary=left['ownership_max']
        assert boundary==right['ownership_min']
        assert not left['ownership_max_inclusive']
        assert math.isclose(a*(1/boundary-1/left['search_max']),5,rel_tol=1e-11)
        assert math.isclose(a*(1/right['search_min']-1/boundary),5,rel_tol=1e-11)
    assert windows[-1]['ownership_max_inclusive']
    assert all(w['estimated_owned_roots']<=300+1e-8 for w in windows)
    assert all(w['n_freq_each']>=max(400,10*w['estimated_search_roots']) for w in windows)
    assert len(batch.make_windows(9872.376221658726,800))==13
    with pytest.raises(ValueError): batch.make_windows(0,300)


def test_preparation_and_hash_guard(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[3]
    model_root=root/'mesa/red_giant/models'
    sdk=Path('/home/zihanz/mesasdk')
    exe=Path('/home/zihanz/mesa/gyre/gyre/bin/gyre')
    if not (model_root/'catalog.json').exists() or not exe.exists() or not sdk.exists():
        pytest.skip('local reference models and GYRE installation are unavailable')
    original=batch.make_windows
    # Small fixture still exercises actual canonical data and child freezing, with no solver.
    monkeypatch.setattr(batch,'make_windows',lambda coefficient,max_roots: original(coefficient,1e9))
    out=tmp_path/'batch'; result=batch.prepare(out,model_root,exe,sdk,sys.executable)
    assert result['prepared']=={'3M_40R':1,'5M_40R':1}
    b=batch.load_batch(out); assert b['maximum_requested_cpus']==72
    for group in b['groups'].values():
        item=group['items'][0]; d=Path(item['campaign']); manifest=json.loads((d/'manifest.json').read_text())
        text=(d/'tasks/l2_baseline/gyre.in').read_text()
        assert manifest['summary_only'] and manifest['baseline_only'] and not manifest['scout_p_isolated']
        assert all(x in text for x in ('alpha_pi = 1.0','alpha_gam = 1.0','alpha_grv = 1.0',"matrix_type = 'BAND'","diff_scheme = 'COLLOC_GL6'"))
    assert batch.status(out)['groups']['3M_40R']['states']=={'prepared':1}
    with (out/'plan.json').open('a') as f: f.write(' ')
    with pytest.raises(ValueError,match='Plan changed'): batch.load_batch(out)
