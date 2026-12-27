"""Week 2–3: Reference interpreter over Stage 4 LinearProgram (shares exact exec_alu/exec_cast)."""
from __future__ import annotations
import math
import numpy as np
from uc.dtype import dtypes
from uc.errors import AssertFailure
from uc.linearize import (
  AllocStmt, AssertCloseStmt, AssertStmt, ComputeStmt, CopyStmt,
  LinearProgram, LoadStmt, LoopStmt, StoreStmt,
)
from uc.symbolic import exec_alu, exec_cast
from uc.uop import Ops, UOp


def _eq(dt, a, b) -> bool:
  if dt == dtypes.f32:
    if math.isnan(a) and math.isnan(b):
      return True
    return a == b
  return a == b


def run_interp(prog: LinearProgram) -> None:
  """Execute a LinearProgram using numpy arrays for BufferAllocs and exec_alu for scalars."""
  bufs: dict[int, np.ndarray] = {}
  vals: dict[UOp, object] = {}

  def get_val(u: UOp):
    if u.op is Ops.CONST:
      return u.arg
    return vals[u]

  def exec_block(stmts: list) -> None:
    for st in stmts:
      if isinstance(st, AllocStmt):
        if st.init is not None:
          bufs[st.alloc.id] = np.array(st.init, dtype=st.alloc.dtype.np)
        else:
          bufs[st.alloc.id] = np.zeros(st.alloc.size, dtype=st.alloc.dtype.np)
      elif isinstance(st, CopyStmt):
        bufs[st.dst.id] = bufs[st.src.id].copy()
      elif isinstance(st, LoadStmt):
        idx = int(get_val(st.idx))
        raw = bufs[st.alloc.id][idx]
        vals[st.out] = raw.item() if hasattr(raw, "item") else raw
      elif isinstance(st, StoreStmt):
        idx = int(get_val(st.idx))
        v = get_val(st.val)
        bufs[st.alloc.id][idx] = st.alloc.dtype.np(v)
      elif isinstance(st, ComputeStmt):
        u = st.out
        if u.op is Ops.CAST:
          vals[u] = exec_cast(u.src[0].dtype, u.dtype, get_val(u.src[0]))
        elif u.op is Ops.WHERE:
          vals[u] = get_val(u.src[1]) if get_val(u.src[0]) else get_val(u.src[2])
        else:
          vals[u] = exec_alu(u.op, u.src[0].dtype, tuple(get_val(s) for s in u.src))
      elif isinstance(st, LoopStmt):
        r = st.range_uop
        for i in range(st.bound):
          vals[r] = i
          exec_block(st.body)
      elif isinstance(st, AssertStmt):
        if len(st.args) == 1:
          if not bool(get_val(st.args[0])):
            raise AssertFailure(f"line {st.line}: assert failed")
        else:
          a = get_val(st.args[0])
          b = get_val(st.args[1])
          if not _eq(st.args[0].dtype, a, b):
            raise AssertFailure(f"line {st.line}: assert failed: {a!r} != {b!r}")
      elif isinstance(st, AssertCloseStmt):
        va = np.float32(get_val(st.a))
        vb = np.float32(get_val(st.b))
        with np.errstate(all="ignore"):
          ok = bool(np.abs(va - vb) <= st.atol + st.rtol * np.abs(vb)) or bool(
            np.allclose(va, vb, rtol=st.rtol, atol=st.atol, equal_nan=True)
          )
        if not ok:
          raise AssertFailure(
            f"line {st.line}: assertclose failed: {va!r} vs {vb!r} (atol={st.atol}, rtol={st.rtol})"
          )

  exec_block(prog.body)
