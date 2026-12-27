"""Entry point called by the UIR test harness.

  week 1: parse -> UOps -> simplify -> verify every prove / assert / assertclose
  week 2: + bufferization, WAR linearizer, interpreter (backend="interp")
  week 3: + loops, C99 renderer, clang CPU runtime (backend="c", default)
"""
from __future__ import annotations
from dataclasses import dataclass
import os
from uc.dtype import dtypes
from uc.errors import CompileError
from uc.interp import run_interp
from uc.linearize import linearize
from uc.parse import parse_uir
from uc.runtime.cpu import run_c
from uc.symbolic import simplify
from uc.uop import Ops
from uc.verify import verify_closed_and_no_vars


@dataclass
class Result:
  kernels: int | None = None


def run_uir(src: str, backend: str | None = None) -> Result:
  prog = parse_uir(src)

  # Compile-time proofs
  for chk in prog.checks:
    if chk.op == "prove":
      res = simplify(chk.args[0])
      if not (res.op is Ops.CONST and res.dtype == dtypes.bool and res.arg is True):
        raise CompileError(f"line {chk.line}: prove failed (simplified to {res!r})")

  assert_checks = [c for c in prog.checks if c.op in ("assert", "assertclose")]
  verify_closed_and_no_vars(assert_checks)

  be = backend or os.environ.get("UC_BACKEND") or "c"
  if be not in ("c", "interp"):
    raise CompileError(f"unknown backend {be!r}")

  if not assert_checks:
    return Result(kernels=0)

  lin = linearize(assert_checks)
  if be == "interp":
    run_interp(lin)
  else:
    run_c(lin)
  return Result(kernels=0)
