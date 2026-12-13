r"""Nonlinear mode couplings of one body: the coefficients and their record.

A :class:`Couplings` holds, for the retained modes of one :class:`TidalBody`
and in its mode order (THEORY.md, Part II):

* ``beta``  -- :math:`\beta_{nm}` of the quadratic quadrupole
  :math:`Q_2=\sum\beta_{nm}{\rm STF}(U_nU_m)`, symmetric, dimensionless;
* ``kappa`` -- :math:`k_{nmp}` of :math:`V_3=\tfrac16\sum k_{nmp}{\rm tr}(U_nU_mU_p)`,
  fully symmetric;
* ``quartic_a``, ``quartic_b`` -- the canonical :math:`(a,b)` of
  :math:`V_4` (:mod:`bintides.invariants`), or ``None`` for a cubic model.

It records where they came from:

* ``parts`` -- named contributions (pressure with the fixed-:math:`\Gamma_1`
  closure, the :math:`\Gamma_1'` and :math:`\Gamma_1''` pieces, self-gravity, ...)
  that must add up to the totals. The pressure terms are linear in the EOS
  derivatives, so keeping them apart makes an EOS closure a choice of which
  parts to sum (:meth:`with_parts`), at no cost and with no rematching.
* ``fingerprint`` -- a hash of the body's mode data. Coefficients belong to
  one model, one mode set, one normalisation and one set of constants; a
  coupling file is refused for any other body (:meth:`check`), including a
  rescaled copy of the same star, which must be re-matched.
* ``provenance`` -- free-form JSON (sources and their hashes, resolution,
  EOS source, software versions).

Archives are ``<stem>.npz`` (arrays) plus ``<stem>.json`` (metadata, strict
JSON), format ``"bintides.Couplings/2"``.  They carry a content hash of the
coefficient arrays, distinct from the body fingerprint, so a nonlinear run
cannot be rebound to different coefficients for the same stellar modes.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .invariants import canonical_quartic

FORMAT = "bintides.Couplings/2"
LEGACY_FORMAT = "bintides.Couplings/1"

#: The convention every coefficient in a :class:`Couplings` follows.
CONVENTION = ("canonical unit-inertia u (THEORY.md section 3), STF basis bintides.stf.BASIS; "
              "Q = sum c U + sum beta STF(U_n U_m); V3 = (1/6) sum k tr(U_n U_m U_p); "
              "V4 = (1/24) sum [a tr(U_n U_m) tr(U_p U_q) + b tr(U_n U_m U_p U_q)], "
              "(a, b) canonical (bintides.invariants)")

_KEYS = ("beta", "kappa", "quartic_a", "quartic_b")


def archive_stem(path) -> Path:
    """Normalize an archive filename to its stem without stripping a dotted stem suffix.

    ``foo.npz`` and ``foo.json`` refer to the same archive stem ``foo``;
    ``foo.v1`` is itself a legitimate stem and refers to ``foo.v1.npz`` plus
    ``foo.v1.json``.
    """
    path = Path(path)
    return path.with_suffix("") if path.suffix in (".npz", ".json") else path


def archive_paths(path) -> tuple[Path, Path]:
    """Return the ``.npz`` and metadata ``.json`` paths for an archive."""
    stem = archive_stem(path)
    return Path(str(stem) + ".npz"), Path(str(stem) + ".json")


def body_fingerprint(body) -> str:
    """SHA-256 of what the coefficients depend on: name, mass, radius, mode data, constants."""
    record = {name: np.asarray(getattr(body, name), dtype=float).tolist()
              for name in ("n_pg", "omega", "norm", "overlap")}
    record.update(name=body.name, mass=float(body.mass), radius=float(body.radius),
                  constants=None if body.units is None else body.units.constants.as_dict())
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _frozen(a) -> np.ndarray | None:
    if a is None:
        return None
    out = np.array(a, dtype=float)
    out.flags.writeable = False
    return out


def _max_asymmetry(t: np.ndarray) -> float:
    return max(float(np.max(np.abs(np.transpose(t, p) - t)))
               for p in itertools.permutations(range(t.ndim)))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class Couplings:
    """Nonlinear coefficients of one body (see the module docstring).

    Construct with :meth:`zeros` or from a matcher; never edit arrays in place
    (they are read-only). The constructor validates shapes, symmetries and the
    canonical form, and that ``parts`` add up to the totals.
    """

    n_pg: np.ndarray
    fingerprint: str
    beta: np.ndarray
    kappa: np.ndarray
    quartic_a: np.ndarray | None = None
    quartic_b: np.ndarray | None = None
    parts: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_pg", np.array(self.n_pg, dtype=int))
        self.n_pg.flags.writeable = False
        for key in _KEYS:
            object.__setattr__(self, key, _frozen(getattr(self, key)))
        frozen_parts = {}
        for name, entries in self.parts.items():
            unknown = set(entries) - set(_KEYS)
            if unknown:
                raise ValueError(f"part {name!r} has unknown entries {sorted(unknown)}")
            frozen_parts[str(name)] = {k: _frozen(v) for k, v in entries.items()}
        object.__setattr__(self, "parts", frozen_parts)
        self._validate()

    # ------------------------------------------------------------------
    @property
    def n_modes(self) -> int:
        return int(self.n_pg.size)

    @property
    def has_quartic(self) -> bool:
        return self.quartic_a is not None

    @classmethod
    def zeros(cls, body, quartic: bool = True) -> Couplings:
        """All couplings zero: the nonlinear model reduces exactly to the linear one."""
        n = body.n_modes
        z4 = np.zeros((n,) * 4) if quartic else None
        return cls(n_pg=body.n_pg, fingerprint=body_fingerprint(body), beta=np.zeros((n, n)),
                   kappa=np.zeros((n,) * 3), quartic_a=z4, quartic_b=z4,
                   provenance={"source": "zeros"})

    # ------------------------------------------------------------------
    def _validate(self) -> None:
        n = self.n_modes
        problems = []
        if len(np.unique(self.n_pg)) != n:
            problems.append("repeated radial order")
        if (self.quartic_a is None) != (self.quartic_b is None):
            problems.append("quartic_a and quartic_b must both be given or both be None")
        shapes = {"beta": (n, n), "kappa": (n,) * 3, "quartic_a": (n,) * 4, "quartic_b": (n,) * 4}
        for key, shape in shapes.items():
            arr = getattr(self, key)
            if arr is None:
                continue
            if arr.shape != shape:
                problems.append(f"{key} has shape {arr.shape}, expected {shape}")
            elif not np.all(np.isfinite(arr)):
                problems.append(f"{key} is not finite")
        if problems:
            raise ValueError("Couplings malformed:\n  - " + "\n  - ".join(problems))

        def scale(a):
            return max(float(np.max(np.abs(a))), 1e-300) if a.size else 1.0

        if n and _max_asymmetry(self.beta) > 1e-13 * scale(self.beta):
            problems.append("beta is not symmetric")
        if n and _max_asymmetry(self.kappa) > 1e-13 * scale(self.kappa):
            problems.append("kappa is not fully symmetric")
        if self.has_quartic and n:
            ca, cb = canonical_quartic(self.quartic_a, self.quartic_b)
            s = max(scale(self.quartic_a), scale(self.quartic_b))
            if max(np.max(np.abs(ca - self.quartic_a)), np.max(np.abs(cb - self.quartic_b))) > 1e-12 * s:
                problems.append("(quartic_a, quartic_b) is not in canonical form; "
                                "use bintides.invariants.canonical_quartic")
        for key in _KEYS:
            pieces = [entries[key] for entries in self.parts.values() if key in entries]
            total = getattr(self, key)
            if not pieces or total is None:
                continue
            if any(p.shape != total.shape for p in pieces):
                problems.append(f"a part of {key} has the wrong shape")
                continue
            gap = float(np.max(np.abs(sum(pieces) - total)))
            # a and b describe one quartic: b's rounding is relative to the scale of both
            related = [k for k in ("quartic_a", "quartic_b") if key.startswith("quartic")] or [key]
            ref = max(max(scale(getattr(self, k)), max(scale(e[k]) for e in self.parts.values() if k in e))
                      for k in related)
            if gap > 1e-12 * ref:
                problems.append(f"parts of {key} add up to the total only to {gap:.3e}")
        if problems:
            raise ValueError("Couplings failed validation:\n  - " + "\n  - ".join(problems))

    def check(self, body) -> None:
        """Raise unless these couplings were made for exactly this body's modes."""
        if not np.array_equal(self.n_pg, body.n_pg):
            raise ValueError(f"couplings are for modes {self.n_pg.tolist()}, body {body.name!r} "
                             f"has {body.n_pg.tolist()}")
        if self.fingerprint != body_fingerprint(body):
            raise ValueError(
                f"couplings fingerprint does not match body {body.name!r}: different model, "
                "constants or eigenfunction normalisation; re-match the couplings for this body")

    @property
    def content_hash(self) -> str:
        """SHA-256 identity of the dynamics, independent of machine-local provenance."""
        digest = hashlib.sha256()
        digest.update(b"bintides.Couplings.content/1\0")
        digest.update(CONVENTION.encode() + b"\0")
        digest.update(self.fingerprint.encode() + b"\0")
        for name, value in (("n_pg", self.n_pg), ("beta", self.beta), ("kappa", self.kappa),
                            ("quartic_a", self.quartic_a), ("quartic_b", self.quartic_b)):
            digest.update(name.encode() + b"\0")
            if value is None:
                digest.update(b"none\0")
                continue
            dtype = "<i8" if name == "n_pg" else "<f8"
            array = np.ascontiguousarray(np.asarray(value, dtype=dtype))
            digest.update(json.dumps(list(array.shape)).encode() + b"\0")
            digest.update(array.tobytes())
        return digest.hexdigest()

    def check_sources(self, body) -> None:
        """Verify source hashes before a pipeline reuses an on-disk cache."""
        self.check(body)
        sources = self.provenance.get("sources", {})
        if sources:
            if body.star is None:
                raise ValueError("cannot validate GYRE source hashes for a body without star files")
            base = Path(body.star.source_dir)
            for name, expected in sources.items():
                path = base / name
                if not path.is_file() or _file_sha256(path) != expected:
                    raise ValueError(f"coupling source hash changed or is missing: {path}; re-match")

    # ------------------------------------------------------------------
    def with_parts(self, include) -> Couplings:
        """The couplings summed over the named ``parts`` only (an EOS closure or a split).

        ``beta`` is kept as is (it has no EOS dependence). Raises for an unknown name.
        """
        include = tuple(include)
        unknown = set(include) - set(self.parts)
        if unknown:
            raise ValueError(f"unknown parts {sorted(unknown)}; have {sorted(self.parts)}")
        totals = {}
        for key in ("kappa", "quartic_a", "quartic_b"):
            if getattr(self, key) is None:
                totals[key] = None
                continue
            totals[key] = sum((self.parts[name][key] for name in include if key in self.parts[name]),
                              np.zeros_like(getattr(self, key)))
        provenance = dict(self.provenance, parts_included=list(include))
        return replace(self, parts={name: self.parts[name] for name in include},
                       provenance=provenance, **totals)

    def without_quartic(self) -> Couplings:
        """The cubic model: same ``beta`` and ``kappa``, no quartic vertex."""
        parts = {name: {k: v for k, v in e.items() if not k.startswith("quartic")}
                 for name, e in self.parts.items()}
        return replace(self, quartic_a=None, quartic_b=None, parts=parts,
                       provenance=dict(self.provenance, quartic_removed=True))

    # ------------------------------------------------------------------
    def save(self, path) -> Path:
        """Write ``<stem>.npz`` and ``<stem>.json``; returns the npz path."""
        from . import __version__
        stem = archive_stem(path)
        npz_path, json_path = archive_paths(stem)
        arrays = {key: getattr(self, key) for key in _KEYS if getattr(self, key) is not None}
        for name, entries in self.parts.items():
            for key, value in entries.items():
                arrays[f"part__{name}__{key}"] = value
        meta = {"format": FORMAT, "version": __version__, "convention": CONVENTION,
                "n_pg": self.n_pg.tolist(), "fingerprint": self.fingerprint,
                "content_hash": self.content_hash,
                "has_quartic": self.has_quartic,
                "parts": {name: sorted(entries) for name, entries in self.parts.items()},
                "provenance": self.provenance}
        text = json.dumps(meta, indent=1, sort_keys=True, allow_nan=False)
        stem.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz_path, **arrays)
        json_path.write_text(text + "\n")
        return npz_path

    @classmethod
    def load(cls, path, body=None) -> Couplings:
        """Read an archive written by :meth:`save`; with ``body``, also :meth:`check` it."""
        stem = archive_stem(path)
        npz_path, json_path = archive_paths(stem)
        meta = json.loads(json_path.read_text())
        archive_format = meta.get("format")
        if archive_format not in (FORMAT, LEGACY_FORMAT):
            raise ValueError(f"{stem}: format {meta.get('format')!r}, expected {FORMAT!r}")
        if meta.get("convention") != CONVENTION:
            raise ValueError(f"{stem}: coefficients follow a different convention")
        with np.load(npz_path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in _KEYS if key in data.files}
            parts = {name: {key: data[f"part__{name}__{key}"] for key in keys}
                     for name, keys in meta["parts"].items()}
        if meta["has_quartic"] != ("quartic_a" in arrays):
            raise ValueError(f"{stem}: quartic flag and stored arrays disagree")
        out = cls(n_pg=meta["n_pg"], fingerprint=meta["fingerprint"], parts=parts,
                  provenance=meta["provenance"], **arrays)
        if archive_format == FORMAT and meta.get("content_hash") is None:
            raise ValueError(f"{stem}: {FORMAT} archive lacks required coefficient content hash")
        if meta.get("content_hash") is not None and meta["content_hash"] != out.content_hash:
            raise ValueError(f"{stem}: coefficient content hash does not match its arrays")
        if body is not None:
            out.check(body)
        return out
