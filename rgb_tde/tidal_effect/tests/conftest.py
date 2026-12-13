"""Shared test-only locations for explicit legacy-reproduction fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from bintides.bodies import available_stars


# The legacy PerTDE collection is intentionally not a bintides default.  It is
# available only to tests that compare frozen legacy arrays, and an alternate
# local checkout can be selected explicitly for those tests.
LEGACY_STAR_DIR = os.path.abspath(os.path.expanduser(os.environ.get(
    "BINTIDES_LEGACY_STAR_DIR", str(Path.home() / "PerTDE_relatistic" / "star-files"))))
HAVE_LEGACY_STARS = bool(available_stars(LEGACY_STAR_DIR))
needs_legacy_stars = pytest.mark.skipif(
    not HAVE_LEGACY_STARS, reason="legacy PerTDE GYRE star files absent")
