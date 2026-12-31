"""Differential test: every .uir test in weeks 1-3 must agree between interp and C backends."""
from __future__ import annotations
import pathlib
import pytest
from uc.errors import AssertFailure, CompileError
from uc.uir import run_uir

TESTS_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
UIR_FILES = sorted(
  p
  for week in ("week01", "week02", "week03")
  for p in (TESTS_ROOT / week).rglob("*.uir")
)


def _outcome(src: str, backend: str) -> str:
  try:
    run_uir(src, backend=backend)
    return "pass"
  except CompileError:
    return "compile-error"
  except AssertFailure:
    return "assert-fail"


@pytest.mark.parametrize("path", UIR_FILES, ids=lambda p: str(p.relative_to(TESTS_ROOT)))
def test_interp_matches_c(path: pathlib.Path):
  src = path.read_text()
  r_interp = _outcome(src, "interp")
  r_c = _outcome(src, "c")
  assert r_interp == r_c, f"{path}: interp={r_interp} vs c={r_c}"
