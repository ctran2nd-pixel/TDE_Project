"""The Couplings container: validation, body binding, EOS parts and archives."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest

from bintides import Binary, TidalBody, load_star
from bintides.couplings import Couplings, archive_paths, archive_stem, body_fingerprint
from bintides.invariants import canonical_quartic, quartic_energy
from bintides.matching.build import build_couplings
from bintides.matching.eos import _shared_grid_indices

rng = np.random.default_rng(3)


@pytest.fixture(scope="module")
def body():
    return TidalBody.from_star(load_star("MAMS1Msun"), kind=[-1, 0, 1])


def sym(t):
    return sum(np.transpose(t, p) for p in itertools.permutations(range(t.ndim))) / math.factorial(t.ndim)


def random_couplings(body, parts=True):
    n = body.n_modes
    beta = sym(rng.normal(size=(n, n)))
    k_parts = {name: sym(rng.normal(size=(n,) * 3)) for name in ("pressure", "gamma1_prime", "gravity")}
    q_parts = {name: canonical_quartic(rng.normal(size=(n,) * 4), rng.normal(size=(n,) * 4))
               for name in ("pressure", "gamma1_prime", "gravity")}
    kappa = sum(k_parts.values())
    a = sum(q[0] for q in q_parts.values())
    b = sum(q[1] for q in q_parts.values())
    p = {name: {"kappa": k_parts[name], "quartic_a": q_parts[name][0], "quartic_b": q_parts[name][1]}
         for name in k_parts} if parts else {}
    return Couplings(n_pg=body.n_pg, fingerprint=body_fingerprint(body), beta=beta, kappa=kappa,
                     quartic_a=a, quartic_b=b, parts=p, provenance={"test": True})


def test_zeros_bind_to_their_body(body):
    c = Couplings.zeros(body)
    c.check(body)
    assert c.has_quartic and c.n_modes == 3
    assert not c.beta.flags.writeable and not c.kappa.flags.writeable


def test_fingerprint_refuses_other_bodies(body):
    c = Couplings.zeros(body)
    star = load_star("MAMS1Msun")
    with pytest.raises(ValueError, match="modes"):
        c.check(TidalBody.from_star(star, kind=[0, 1]))
    with pytest.raises(ValueError, match="fingerprint"):
        c.check(body.rescaled(np.array([1.0, 2.0, 1.0])))
    with pytest.raises(ValueError, match="fingerprint"):
        c.check(TidalBody.from_star(load_star("MAMS1p1Msun"), kind=[-1, 0, 1]))


@pytest.mark.parametrize("bad", ["beta", "kappa", "quartic", "parts", "nan", "shape"])
def test_validation_rejects_malformed(body, bad):
    c = random_couplings(body)
    kw = dict(n_pg=c.n_pg, fingerprint=c.fingerprint, beta=np.array(c.beta), kappa=np.array(c.kappa),
              quartic_a=np.array(c.quartic_a), quartic_b=np.array(c.quartic_b),
              parts={k: dict(v) for k, v in c.parts.items()})
    if bad == "beta":
        kw["beta"][0, 1] += 1.0
    elif bad == "kappa":
        kw["kappa"][0, 1, 2] += 1.0
    elif bad == "quartic":
        kw["quartic_b"] = kw["quartic_b"] + 1.0         # adds a fully symmetric part: not canonical
    elif bad == "parts":
        kw["kappa"] = kw["kappa"] + 1e-6 * sym(rng.normal(size=kw["kappa"].shape))
    elif bad == "nan":
        kw["beta"][0, 0] = np.nan
    elif bad == "shape":
        kw["kappa"] = np.zeros((2, 2, 2))
    with pytest.raises(ValueError):
        Couplings(**kw)


def test_with_parts_and_without_quartic(body):
    c = random_couplings(body)
    fixed = c.with_parts(["pressure", "gravity"])
    assert np.allclose(fixed.kappa, c.parts["pressure"]["kappa"] + c.parts["gravity"]["kappa"])
    assert np.array_equal(fixed.beta, c.beta)
    u = rng.normal(size=(3, 5))
    expect = sum(quartic_energy(c.parts[n]["quartic_a"], c.parts[n]["quartic_b"], u)
                 for n in ("pressure", "gravity"))
    assert quartic_energy(fixed.quartic_a, fixed.quartic_b, u) == pytest.approx(expect, rel=1e-12)
    with pytest.raises(ValueError, match="unknown parts"):
        c.with_parts(["pressure", "eos"])
    cubic = c.without_quartic()
    assert not cubic.has_quartic and np.array_equal(cubic.kappa, c.kappa)


def test_archive_round_trip(body, tmp_path):
    c = random_couplings(body)
    path = c.save(tmp_path / "c1")
    again = Couplings.load(path, body=body)
    for key in ("beta", "kappa", "quartic_a", "quartic_b"):
        assert np.array_equal(getattr(again, key), getattr(c, key))
    for name in c.parts:
        for key in c.parts[name]:
            assert np.array_equal(again.parts[name][key], c.parts[name][key])
    assert again.provenance == c.provenance and again.fingerprint == c.fingerprint
    cubic = c.without_quartic()
    again = Couplings.load(cubic.save(tmp_path / "c2"))
    assert not again.has_quartic


def test_archive_keeps_dotted_stems_and_accepts_explicit_member_paths(body, tmp_path):
    stem = tmp_path / "p2.validation"
    path = Couplings.zeros(body).save(stem)
    npz, meta = archive_paths(stem)
    assert path == npz == tmp_path / "p2.validation.npz"
    assert meta == tmp_path / "p2.validation.json"
    assert archive_stem(path) == archive_stem(meta) == stem
    Couplings.load(path, body=body)
    Couplings.load(meta, body=body)


def test_archive_refuses_wrong_format_or_convention(body, tmp_path):
    path = Couplings.zeros(body).save(tmp_path / "z")
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    for key, value in (("format", "other/1"), ("convention", "something else")):
        bad = dict(meta, **{key: value})
        meta_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            Couplings.load(path)
    meta_path.write_text(json.dumps(meta))
    Couplings.load(path, body=body)


def test_content_hash_binds_nonlinear_binary_and_archive(body, tmp_path):
    c = random_couplings(body)
    zero = Couplings.zeros(body)
    assert c.content_hash != zero.content_hash
    spec = Binary(body, body, nonlinear=(c, c)).spec()
    with pytest.raises(ValueError, match="couplings passed differ"):
        Binary.from_spec(spec, couplings=(zero, zero))

    path = c.save(tmp_path / "hashed")
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    assert meta["content_hash"] == c.content_hash
    meta_path.write_text(json.dumps(dict(meta, content_hash="0" * 64)))
    with pytest.raises(ValueError, match="content hash"):
        Couplings.load(path)
    meta.pop("content_hash")
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="lacks required"):
        Couplings.load(path)
    meta_path.write_text(json.dumps(dict(meta, content_hash=None)))
    with pytest.raises(ValueError, match="lacks required"):
        Couplings.load(path)
    bad_spec = Binary(body, body, nonlinear=(c, c)).spec()
    bad_spec["nonlinear"][0].pop("content_hash")
    with pytest.raises(ValueError, match="lacks required"):
        Binary.from_spec(bad_spec, couplings=(c, c))
    with pytest.raises(ValueError, match="two entries"):
        Binary.from_spec(Binary(body, body, nonlinear=(c, c)).spec(), couplings=(c,))


def test_quartic_and_elimination_are_explicit(body):
    with pytest.raises(ValueError, match="quartic_closure"):
        build_couplings(body, order=4)
    with pytest.raises(NotImplementedError, match="quadratic quadrupole"):
        build_couplings(body, eliminate=True)


def test_mesa_duplicate_interface_rows_keep_their_material_side():
    gyre = np.array([0.0, 0.4, 0.4, 1.0])
    mesa = np.array([0.0, 0.4, 0.4, 1.0])
    assert np.array_equal(_shared_grid_indices(gyre, mesa), np.arange(4))
