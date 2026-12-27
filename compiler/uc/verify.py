"""Phase verifiers (docs/v1-design.md §4): catch bugs at the exact stage boundary."""
from __future__ import annotations
from typing import Iterable
from uc.dtype import dtypes
from uc.errors import CompileError
from uc.ir import ExecScope
from uc.parse import buf_size, is_buffer_uop
from uc.symbolic import bounds
from uc.uop import Ops, UOp


def free_syms(roots: Iterable[UOp]) -> dict[UOp, frozenset[UOp]]:
  """Iterative bottom-up map from each reachable UOp to its unclosed VAR/RANGE symbols."""
  memo: dict[UOp, frozenset[UOp]] = {}
  stack: list[tuple[UOp, bool]] = [(r, False) for r in roots]
  while stack:
    node, expanded = stack.pop()
    if node in memo:
      continue
    if expanded:
      if node.op in (Ops.VAR, Ops.RANGE):
        memo[node] = frozenset((node,))
      else:
        acc: set[UOp] = set()
        for s in node.src:
          acc.update(memo[s])
        if node.op is Ops.END:
          for r in node.src[1:]:
            acc.discard(r)
        memo[node] = frozenset(acc)
      continue
    stack.append((node, True))
    for s in reversed(node.src):
      if s not in memo:
        stack.append((s, False))
  return memo


def verify_closed_and_no_vars(checks) -> None:
  """Pre-simplification check: no VAR in asserts, and no unclosed RANGE in any buffer version read by asserts."""
  roots = [a for chk in checks for a in chk.args]
  if not roots:
    return
  syms = free_syms(roots)
  for chk in checks:
    for a in chk.args:
      if any(s.op is Ops.VAR for s in syms[a]):
        raise CompileError(f"line {chk.line}: {chk.op} depends on a symbolic var")
    seen: set[UOp] = set()
    stack = list(chk.args)
    while stack:
      x = stack.pop()
      if x in seen:
        continue
      seen.add(x)
      if is_buffer_uop(x):
        if any(s.op is Ops.RANGE for s in syms[x]):
          raise CompileError(f"line {chk.line}: reads a store whose range is not closed by `end`")
        continue
      stack.extend(x.src)


def verify_stage3_bounds(roots: Iterable[UOp]) -> None:
  """Post-simplification bounds check: every live LOAD/STORE index must provably fit in [0, buf_size)."""
  visited: set[UOp] = set()
  stack = list(roots)
  while stack:
    node = stack.pop()
    if node in visited:
      continue
    visited.add(node)
    if node.op in (Ops.LOAD, Ops.STORE):
      buf, idx = node.src[0], node.src[1]
      if idx.dtype != dtypes.i32:
        raise CompileError(f"{node.op.name}: index must be i32, got {idx.dtype}")
      lo, hi = bounds(idx)
      n = buf_size(buf)
      if not (0 <= lo and hi < n):
        raise CompileError(
          f"{node.op.name} index out of bounds: proved [{lo}, {hi}], buffer size is {n}"
        )
    stack.extend(node.src)


def verify_stage3_program(prog) -> None:
  """Verify invariants of a Stage 4 LinearProgram before interpretation or C rendering."""
  from uc.linearize import AllocStmt, CopyStmt, LoadStmt, StoreStmt, LoopStmt

  alloc_map = {}
  for a in prog.allocs:
    if a.size <= 0:
      raise CompileError(f"invalid BufferAlloc size {a.size} for buf {a.id}")
    alloc_map[a.id] = a

  def check_stmts(stmts):
    for st in stmts:
      if isinstance(st, AllocStmt):
        if st.alloc.id not in alloc_map:
          raise CompileError(f"AllocStmt for unknown BufferAlloc {st.alloc.id}")
      elif isinstance(st, CopyStmt):
        if st.dst.id not in alloc_map or st.src.id not in alloc_map:
          raise CompileError(f"CopyStmt references unallocated buffer")
        if st.dst.dtype != st.src.dtype or st.dst.size != st.src.size:
          raise CompileError(f"CopyStmt dtype/size mismatch")
      elif isinstance(st, LoadStmt):
        if st.alloc.id not in alloc_map:
          raise CompileError(f"LoadStmt references unallocated buffer {st.alloc.id}")
        if st.out.dtype != st.alloc.dtype:
          raise CompileError(f"LoadStmt dtype mismatch")
      elif isinstance(st, StoreStmt):
        if st.alloc.id not in alloc_map:
          raise CompileError(f"StoreStmt references unallocated buffer {st.alloc.id}")
        if st.val.dtype != st.alloc.dtype:
          raise CompileError(f"StoreStmt dtype mismatch")
      elif isinstance(st, LoopStmt):
        if st.bound <= 0:
          raise CompileError(f"LoopStmt bound must be > 0, got {st.bound}")
        if not isinstance(st.scope, ExecScope):
          raise CompileError(f"LoopStmt invalid ExecScope {st.scope!r}")
        check_stmts(st.body)

  check_stmts(prog.body)
