"""Entry point called by the UIR test harness.

  week 1: parse -> UOps -> simplify -> verify every assert / assertclose / prove
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from uc.dtype import dtypes
from uc.errors import AssertFailure, CompileError
from uc.parse import parse_uir
from uc.symbolic import simplify
from uc.uop import Ops, UOp


@dataclass
class Result:
  kernels: int | None = None


def _has_var(u: UOp) -> bool:
  return any(n.op is Ops.VAR for n in u.toposort())


def _val_equal(dt, a, b) -> bool:
  if dt == dtypes.f32:
    if math.isnan(a) and math.isnan(b):
      return True
    return a == b
  return a == b


def run_uir(src: str, backend: str | None = None) -> Result:
  prog = parse_uir(src)
  for chk in prog.checks:
    if chk.op == "prove":
      res = simplify(chk.args[0])
      if not (res.op is Ops.CONST and res.dtype == dtypes.bool and res.arg is True):
        raise CompileError(f"line {chk.line}: prove failed (simplified to {res!r})")
      continue

    for a in chk.args:
      if _has_var(a):
        raise CompileError(f"line {chk.line}: {chk.op} depends on a symbolic var")

    sargs = [simplify(a) for a in chk.args]
    for sa in sargs:
      if sa.op is not Ops.CONST:
        raise CompileError(f"line {chk.line}: {chk.op} operand did not reduce to constant: {sa!r}")

    if chk.op == "assert":
      if len(sargs) == 1:
        if not sargs[0].arg:
          raise AssertFailure(f"line {chk.line}: assert failed")
      else:
        a, b = sargs[0].arg, sargs[1].arg
        if not _val_equal(sargs[0].dtype, a, b):
          raise AssertFailure(f"line {chk.line}: assert failed: {a!r} != {b!r}")
    elif chk.op == "assertclose":
      va = np.float32(sargs[0].arg)
      vb = np.float32(sargs[1].arg)
      atol = chk.kw.get("atol", 1e-5)
      rtol = chk.kw.get("rtol", 1e-5)
      with np.errstate(all="ignore"):
        ok = bool(np.abs(va - vb) <= atol + rtol * np.abs(vb)) or bool(
          np.allclose(va, vb, rtol=rtol, atol=atol, equal_nan=True)
        )
      if not ok:
        raise AssertFailure(f"line {chk.line}: assertclose failed: {va!r} vs {vb!r} (atol={atol}, rtol={rtol})")

  return Result(kernels=0)
