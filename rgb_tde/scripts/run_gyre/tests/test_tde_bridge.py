"""Synthetic HDF5 regression tests for the GYRE-to-TDECalculator adapter."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import h5py
import matplotlib as mpl
import numpy as np
import pytest


PIPELINE_DIR = Path(__file__).resolve().parents[1] / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from tde_bridge import (  # noqa: E402
    inspect_gyre_run,
    legacy_detail_filename,
    load_manifest,
    plot_quadrupole_spectrum,
    prepare_tde_directory,
    preflight_tde_project,
    run_tde_calculator,
)
from build_tde_notebook import make_notebook  # noqa: E402


def _write_summary(
    directory: Path,
    *,
    l_values: np.ndarray | None = None,
    n_pg_values: np.ndarray | None = None,
    omega: np.ndarray | None = None,
    ids: np.ndarray | None = None,
) -> None:
    """Write a tiny mixed-degree summary with GYRE-like root datasets."""

    l_values = np.asarray([0, 2, 1, 2, 2] if l_values is None else l_values)
    n_pg_values = np.asarray([0, -1, 0, 0, 1] if n_pg_values is None else n_pg_values)
    omega = np.asarray(
        [2.0, 1.1, 2.3, 1.5, 2.1] if omega is None else omega,
        dtype=np.complex128,
    )
    ids = np.asarray([7, 11, 12, 13, 14] if ids is None else ids)
    count = len(l_values)
    with h5py.File(directory / "summary.h5", "w") as h5:
        h5.attrs["label"] = "synthetic GYRE run"
        h5.attrs["freq_units"] = "CYC_PER_DAY"
        l = h5.create_dataset("l", data=l_values.astype(np.int32))
        l.attrs["description"] = "harmonic degree"
        h5.create_dataset("n_pg", data=n_pg_values.astype(np.int32))
        h5.create_dataset("omega", data=omega)
        h5.create_dataset("M_star", data=np.full(count, 1.9884e33))
        h5.create_dataset("R_star", data=np.full(count, 6.957e10))
        h5.create_dataset("id", data=ids.astype(np.int64))
        h5.create_dataset("freq", data=np.linspace(10.0, 20.0, count))


def _write_detail(
    directory: Path,
    n_pg: int,
    *,
    mode_id: int | None = None,
    legacy: bool = False,
    missing: str | None = None,
    x: np.ndarray | None = None,
    rho: np.ndarray | None = None,
    m_r: np.ndarray | None = None,
    xi_r: np.ndarray | None = None,
    xi_h: np.ndarray | None = None,
    omega: complex | None = None,
    compound_omega: bool = False,
    detail_id: int | None = None,
) -> Path:
    """Write a physical four-point detail file under either supported convention."""

    x = np.linspace(0.0, 1.0, 4) if x is None else np.asarray(x)
    rho = np.array([10.0, 4.0, 1.0, 0.1]) if rho is None else np.asarray(rho)
    m_r = (
        1.9884e33 * np.array([0.0, 0.2, 0.7, 1.0])
        if m_r is None
        else np.asarray(m_r)
    )
    xi_r = np.array([0.0, 0.1, 0.2, 0.3]) if xi_r is None else np.asarray(xi_r)
    xi_h = np.array([0.0, 0.05, 0.1, 0.15]) if xi_h is None else np.asarray(xi_h)
    filename = (
        legacy_detail_filename(n_pg)
        if legacy
        else f"detail.id{mode_id}.l2.n{n_pg:+d}.h5"
    )
    path = directory / filename
    with h5py.File(path, "w") as h5:
        h5.attrs["l"] = 2
        h5.attrs["n_pg"] = n_pg
        mode_omega = {-1: 1.1, 0: 1.5, 1: 2.1}.get(n_pg, 1.0) if omega is None else omega
        if compound_omega:
            h5.attrs["omega"] = np.array(
                (mode_omega.real, mode_omega.imag), dtype=[("re", "<f8"), ("im", "<f8")]
            )
        else:
            h5.attrs["omega"] = mode_omega
        if not legacy:
            h5.attrs["id"] = mode_id if detail_id is None else detail_id
        values = {"x": x, "rho": rho, "M_r": m_r, "xi_r": xi_r, "xi_h": xi_h}
        for name, value in values.items():
            if name == missing:
                continue
            dataset = h5.create_dataset(name, data=value)
            dataset.attrs["units"] = "synthetic"
    return path


def _make_run(tmp_path: Path, *, legacy: bool = False) -> Path:
    """Create a mixed-l source run with three valid l=2 modes."""

    source = tmp_path / "gyre_run"
    source.mkdir(parents=True)
    _write_summary(source)
    for n_pg, mode_id in [(-1, 11), (0, 13), (1, 14)]:
        _write_detail(source, n_pg, mode_id=mode_id, legacy=legacy)
    return source


def test_id_bearing_conversion_filters_summary_and_preserves_hdf5_values(tmp_path: Path) -> None:
    source = _make_run(tmp_path)
    prepared = prepare_tde_directory(source, tmp_path / "stage")

    assert prepared.inspection.selected_n_pg == (-1, 0, 1)
    assert (prepared.directory / "detail.l2.n-1.h5").is_file()
    assert (prepared.directory / "detail.l2.n+0.h5").is_file()
    assert (prepared.directory / "detail.l2.n+1.h5").is_file()
    with h5py.File(source / "summary.h5", "r") as source_h5, h5py.File(
        prepared.summary_path, "r"
    ) as staged_h5:
        assert staged_h5.attrs["label"] == source_h5.attrs["label"]
        assert staged_h5["l"].attrs["description"] == source_h5["l"].attrs["description"]
        assert staged_h5["l"].dtype == source_h5["l"].dtype
        np.testing.assert_array_equal(staged_h5["l"][...], [2, 2, 2])
        np.testing.assert_array_equal(staged_h5["n_pg"][...], [-1, 0, 1])
        np.testing.assert_array_equal(staged_h5["id"][...], [11, 13, 14])
        np.testing.assert_allclose(staged_h5["omega"][...], source_h5["omega"][...][[1, 3, 4]])
    with h5py.File(source / "detail.id13.l2.n+0.h5", "r") as source_h5, h5py.File(
        prepared.directory / "detail.l2.n+0.h5", "r"
    ) as staged_h5:
        np.testing.assert_array_equal(staged_h5["xi_r"][...], source_h5["xi_r"][...])
        assert staged_h5["xi_r"].attrs["units"] == "synthetic"


def test_legacy_detail_names_are_accepted(tmp_path: Path) -> None:
    source = _make_run(tmp_path, legacy=True)
    inspection = inspect_gyre_run(source)
    assert {mode.source_style for mode in inspection.modes} == {"legacy"}
    prepared = prepare_tde_directory(source, tmp_path / "stage")
    assert (prepared.directory / "detail.l2.n+0.h5").is_file()


def test_compound_detail_omega_metadata_is_accepted(tmp_path: Path) -> None:
    source = _make_run(tmp_path)
    (source / "detail.id13.l2.n+0.h5").unlink()
    _write_detail(source, 0, mode_id=13, compound_omega=True)
    assert inspect_gyre_run(source).selected_n_pg == (-1, 0, 1)


def test_nonquadrupole_omega_does_not_block_l2_filtering(tmp_path: Path) -> None:
    source = _make_run(tmp_path)
    with h5py.File(source / "summary.h5", "r+") as h5:
        omega = h5["omega"][...]
        omega[0] = -2.0 + 0.3j  # l=0 row deliberately incompatible with the TDE contract.
        h5["omega"][...] = omega
    inspection = inspect_gyre_run(source)
    assert inspection.selected_n_pg == (-1, 0, 1)


def test_explicit_radial_order_subset_is_recorded_and_requires_f_mode(tmp_path: Path) -> None:
    source = _make_run(tmp_path)
    prepared = prepare_tde_directory(source, tmp_path / "stage", n_pg_min=0, n_pg_max=1)
    manifest = load_manifest(prepared.manifest_path)
    assert manifest["selection"]["n_pg_min"] == 0
    assert manifest["selection"]["n_pg_max"] == 1
    assert manifest["selection"]["selected_n_pg"] == [0, 1]
    with pytest.raises(ValueError, match="f mode"):
        inspect_gyre_run(source, n_pg_min=1)


def test_missing_f_mode_and_duplicate_radial_order_are_rejected(tmp_path: Path) -> None:
    no_f = tmp_path / "no_f"
    no_f.mkdir()
    _write_summary(no_f, n_pg_values=np.array([-2, -1, -3, -4, 1]))
    with pytest.raises(ValueError, match="f mode"):
        inspect_gyre_run(no_f)

    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    _write_summary(duplicate, n_pg_values=np.array([0, -1, 0, -1, 1]))
    with pytest.raises(ValueError, match="duplicate n_pg"):
        inspect_gyre_run(duplicate)


def test_missing_detail_and_required_field_are_rejected(tmp_path: Path) -> None:
    source = _make_run(tmp_path)
    (source / "detail.id14.l2.n+1.h5").unlink()
    with pytest.raises(FileNotFoundError, match="Missing detail"):
        inspect_gyre_run(source)

    source = _make_run(tmp_path / "second")
    (source / "detail.id13.l2.n+0.h5").unlink()
    _write_detail(source, 0, mode_id=13, missing="xi_h")
    with pytest.raises(ValueError, match="xi_h"):
        inspect_gyre_run(source)


def test_detail_array_lengths_and_metadata_must_match_summary(tmp_path: Path) -> None:
    source = _make_run(tmp_path)
    (source / "detail.id14.l2.n+1.h5").unlink()
    _write_detail(source, 1, mode_id=14, xi_r=np.array([0.0, 0.1]))
    with pytest.raises(ValueError, match="length 2, expected 4"):
        inspect_gyre_run(source)

    source = _make_run(tmp_path / "stale_omega")
    with h5py.File(source / "detail.id13.l2.n+0.h5", "r+") as detail:
        detail.attrs["omega"] = 9.0
    with pytest.raises(ValueError, match="does not match summary omega"):
        inspect_gyre_run(source)

    source = _make_run(tmp_path / "stale_id")
    with h5py.File(source / "detail.id13.l2.n+0.h5", "r+") as detail:
        detail.attrs["id"] = 999
    with pytest.raises(ValueError, match="does not match summary id"):
        inspect_gyre_run(source)

    source = _make_run(tmp_path / "wrong_surface_mass")
    (source / "detail.id13.l2.n+0.h5").unlink()
    _write_detail(source, 0, mode_id=13, m_r=np.array([0.0, 0.2, 0.7, 1.0]))
    with pytest.raises(ValueError, match="surface M_r"):
        inspect_gyre_run(source)


def test_no_overwrite_and_manifest_round_trip(tmp_path: Path) -> None:
    source = _make_run(tmp_path)
    destination = tmp_path / "stage"
    first = prepare_tde_directory(source, destination)
    manifest = load_manifest(destination)
    assert manifest["source"]["directory"] == str(source.resolve())
    assert manifest["staged"]["summary_sha256"]
    assert len(manifest["staged"]["detail_mappings"]) == 3
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        prepare_tde_directory(source, destination)
    assert first.manifest_path.is_file()


@pytest.mark.parametrize(
    ("omega", "message"),
    [
        (np.array([2, -1, 2, 1.5, 2.1]), "must be positive"),
        (np.array([2, 1.1 + 0.1j, 2.3, 1.5, 2.1]), "must be real"),
    ],
)
def test_adiabatic_positive_real_omega_is_required(
    tmp_path: Path, omega: np.ndarray, message: str
) -> None:
    source = tmp_path / "bad_omega"
    source.mkdir()
    _write_summary(source, omega=omega)
    with pytest.raises(ValueError, match=message):
        inspect_gyre_run(source)


def test_id_mismatch_complex_eigenfunction_and_structure_mismatch_are_rejected(tmp_path: Path) -> None:
    source = _make_run(tmp_path)
    (source / "detail.id11.l2.n-1.h5").unlink()
    _write_detail(source, -1, mode_id=999)
    with pytest.raises(ValueError, match="possibly different eigenfunction"):
        inspect_gyre_run(source)

    source = _make_run(tmp_path / "complex")
    (source / "detail.id14.l2.n+1.h5").unlink()
    _write_detail(source, 1, mode_id=14, xi_r=np.array([0, 0.1j, 0.2, 0.3]))
    with pytest.raises(ValueError, match="xi_r must be real"):
        inspect_gyre_run(source)

    source = _make_run(tmp_path / "structure")
    (source / "detail.id14.l2.n+1.h5").unlink()
    _write_detail(source, 1, mode_id=14, rho=np.array([9.0, 4.0, 1.0, 0.1]))
    with pytest.raises(ValueError, match="rho differs"):
        inspect_gyre_run(source)


def test_runner_restores_cwd_around_external_legacy_lookup(tmp_path: Path) -> None:
    project = tmp_path / "tde_project"
    project.mkdir()
    (project / "M-gamma.txt").write_text("0.5 1.4\n2.0 1.3\n", encoding="utf-8")
    (project / "TDECalculator.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "class TDECalculator:\n"
        "    def __init__(self, star_name, MBH=1e6, Rp=17, N=1000):\n"
        "        self.cwd = os.getcwd()\n"
        "        self.gamma_text = Path('M-gamma.txt').read_text(encoding='utf-8')\n"
        "        self.star_name, self.MBH, self.Rp, self.N = star_name, MBH, Rp, N\n",
        encoding="utf-8",
    )
    staged_source = _make_run(tmp_path / "staged_source")
    staged = prepare_tde_directory(staged_source, tmp_path / "staged")
    before = Path.cwd()
    result = run_tde_calculator(staged.directory, project, MBH=2.0, Rp=3.0, N=5)
    assert Path.cwd() == before
    assert Path(result.cwd) == project.resolve()
    assert result.gamma_text == "0.5 1.4\n2.0 1.3\n"
    assert Path(result.star_name) == staged.directory.resolve()

    class ExplodingCalculator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            assert Path.cwd() == project.resolve()
            raise RuntimeError("intentional external failure")

    with pytest.raises(RuntimeError, match="intentional external failure"):
        run_tde_calculator(staged.directory, project, calculator_class=ExplodingCalculator)
    assert Path.cwd() == before


def test_tde_gamma_table_preflight_and_mass_domain_guard(tmp_path: Path) -> None:
    project = tmp_path / "tde_project"
    project.mkdir()
    calculator = project / "TDECalculator.py"
    calculator.write_text("class TDECalculator: pass\n", encoding="utf-8")
    gamma_table = project / "M-gamma.txt"
    gamma_table.write_text("2.0 1.5\n3.0 1.4\n", encoding="utf-8")
    preflight = preflight_tde_project(project)
    assert preflight.gamma_mass_domain_solar == (2.0, 3.0)
    assert preflight.calculator_sha256
    assert preflight.gamma_table_sha256

    source = _make_run(tmp_path / "source")
    staged = prepare_tde_directory(source, tmp_path / "staged")
    with pytest.raises(ValueError, match="outside the M-gamma table domain"):
        run_tde_calculator(staged.directory, project, calculator_class=object)

    gamma_table.write_text("2.0 1.5\n1.0 1.4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increasing"):
        preflight_tde_project(project)

    gamma_table.write_text("2.0 1.5\n3.0 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strictly positive"):
        preflight_tde_project(project)


def test_notebook_only_tde_clone_has_a_clear_preflight_error(tmp_path: Path) -> None:
    project = tmp_path / "notebook_only"
    project.mkdir()
    (project / "example.ipynb").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="notebook-only"):
        preflight_tde_project(project)


def test_spectrum_plot_has_no_title_and_preserves_global_rcparams(tmp_path: Path) -> None:
    source = _make_run(tmp_path)
    inspection = inspect_gyre_run(source)
    original_font_size = mpl.rcParams["font.size"]
    figure, axis, report = plot_quadrupole_spectrum(inspection)
    try:
        assert report.plotted_modes == 3
        assert report.masked_nonfinite_modes == 0
        assert axis.get_title() == ""
        assert "dimensionless" in axis.get_ylabel()
        assert mpl.rcParams["font.size"] == original_font_size
    finally:
        figure.clf()


def test_tde_notebook_generator_is_byte_deterministic() -> None:
    """Stable explicit cell IDs prevent nbformat from creating random diffs."""

    import nbformat

    first = nbformat.writes(make_notebook())
    second = nbformat.writes(make_notebook())
    assert first == second
    notebook = nbformat.reads(first, as_version=4)
    assert [cell["id"] for cell in notebook.cells] == [
        f"gyre-tde-{index:02d}" for index in range(1, len(notebook.cells) + 1)
    ]
