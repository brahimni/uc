"""Phase verifiers (docs/v1-design.md §4): catch bugs at the exact stage boundary."""
from __future__ import annotations
from typing import Iterable
from uc.dtype import dtypes
from uc.errors import CompileError
from uc.ir import ExecScope
from uc.parse import buf_size, is_buffer_uop, shape_of
from uc.symbolic import bounds
from uc.uop import ALU1_OPS, ALU2_OPS, Ops, UOp

_FORBIDDEN_STAGE1 = frozenset({
  Ops.RANGE, Ops.LOAD, Ops.STORE, Ops.END, Ops.LOCAL_ALLOC, Ops.BARRIER, Ops.ACC,
})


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


def verify_stage1(roots: Iterable[UOp]) -> None:
  """Verify Stage 1 functional tensor IR invariants before rangeify."""
  seen: set[UOp] = set()
  stack = list(roots)
  while stack:
    n = stack.pop()
    if n in seen:
      continue
    seen.add(n)
    if n.op in _FORBIDDEN_STAGE1:
      raise CompileError(f"Stage 1 violation: low-level op {n.op.name} in tensor graph")
    s = shape_of(n)
    if any(d < 0 for d in s):
      raise CompileError(f"Stage 1 violation: negative shape {s} on {n.op.name}")
    if n.op in ALU2_OPS:
      if n.src[0].dtype != n.src[1].dtype or shape_of(n.src[0]) != shape_of(n.src[1]):
        raise CompileError(f"Stage 1 violation: mismatched operands for {n.op.name}")
    elif n.op is Ops.WHERE:
      if not (shape_of(n.src[0]) == shape_of(n.src[1]) == shape_of(n.src[2])):
        raise CompileError(f"Stage 1 violation: WHERE shape mismatch")
      if n.src[0].dtype != dtypes.bool or n.src[1].dtype != n.src[2].dtype:
        raise CompileError(f"Stage 1 violation: WHERE dtype mismatch")
    elif n.op is Ops.REDUCE:
      rop, axes = n.arg
      xs = shape_of(n.src[0])
      if n.src[0].dtype == dtypes.bool:
        raise CompileError("Stage 1 violation: REDUCE on bool")
      if rop not in ("add", "mul", "max", "min"):
        raise CompileError(f"Stage 1 violation: bad REDUCE op {rop!r}")
      if any(not 0 <= a < len(xs) for a in axes):
        raise CompileError(f"Stage 1 violation: REDUCE axes {axes} out of range for shape {xs}")
      if rop in ("max", "min") and any(xs[a] == 0 for a in axes):
        raise CompileError(f"Stage 1 violation: REDUCE {rop} over zero-sized axis")
    elif n.op is Ops.PAD:
      if any(b < 0 or e < 0 for b, e in n.arg):
        raise CompileError("Stage 1 violation: negative PAD")
    elif n.op is Ops.SHRINK:
      xs = shape_of(n.src[0])
      if any(not 0 <= lo <= hi <= d for d, (lo, hi) in zip(xs, n.arg)):
        raise CompileError("Stage 1 violation: invalid SHRINK")
    elif n.op is Ops.PERMUTE:
      xs = shape_of(n.src[0])
      if sorted(n.arg) != list(range(len(xs))):
        raise CompileError("Stage 1 violation: invalid PERMUTE")
    stack.extend(n.src)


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


def _verify_stmts(stmts, alloc_map: dict, acc_map: dict) -> None:
  from uc.linearize import (
    AccumStmt, AllocStmt, CopyStmt, IfStmt, LoadStmt, LoopStmt, ReduceStmt,
    ScatterAddStmt, StoreStmt, ZeroStmt,
  )

  for st in stmts:
    if isinstance(st, AllocStmt):
      if st.alloc.id not in alloc_map:
        raise CompileError(f"AllocStmt for unknown BufferAlloc {st.alloc.id}")
    elif isinstance(st, ZeroStmt):
      if st.alloc.id not in alloc_map:
        raise CompileError(f"ZeroStmt for unknown BufferAlloc {st.alloc.id}")
    elif isinstance(st, ScatterAddStmt):
      if st.alloc.id not in alloc_map:
        raise CompileError(f"ScatterAddStmt references unallocated buffer {st.alloc.id}")
      if st.val.dtype != st.alloc.dtype:
        raise CompileError("ScatterAddStmt dtype mismatch")
      lo, hi = bounds(st.idx)
      if not (0 <= lo and hi < st.alloc.size):
        raise CompileError(f"ScatterAddStmt index out of bounds: [{lo}, {hi}] vs size {st.alloc.size}")
    elif isinstance(st, CopyStmt):
      if st.dst.id not in alloc_map or st.src.id not in alloc_map:
        raise CompileError("CopyStmt references unallocated buffer")
      if st.dst.dtype != st.src.dtype or st.dst.size != st.src.size:
        raise CompileError("CopyStmt dtype/size mismatch")
    elif isinstance(st, LoadStmt):
      if st.alloc.id not in alloc_map:
        raise CompileError(f"LoadStmt references unallocated buffer {st.alloc.id}")
      if st.out.dtype != st.alloc.dtype:
        raise CompileError("LoadStmt dtype mismatch")
      lo, hi = bounds(st.idx)
      if not (0 <= lo and hi < st.alloc.size):
        raise CompileError(f"LoadStmt index out of bounds: [{lo}, {hi}] vs size {st.alloc.size}")
    elif isinstance(st, StoreStmt):
      if st.alloc.id not in alloc_map:
        raise CompileError(f"StoreStmt references unallocated buffer {st.alloc.id}")
      if st.val.dtype != st.alloc.dtype:
        raise CompileError("StoreStmt dtype mismatch")
      lo, hi = bounds(st.idx)
      if not (0 <= lo and hi < st.alloc.size):
        raise CompileError(f"StoreStmt index out of bounds: [{lo}, {hi}] vs size {st.alloc.size}")
    elif isinstance(st, LoopStmt):
      if st.bound <= 0:
        raise CompileError(f"LoopStmt bound must be > 0, got {st.bound}")
      if not isinstance(st.scope, ExecScope):
        raise CompileError(f"LoopStmt invalid ExecScope {st.scope!r}")
      _verify_stmts(st.body, alloc_map, acc_map)
    elif isinstance(st, IfStmt):
      _verify_stmts(st.body, alloc_map, acc_map)
    elif isinstance(st, ReduceStmt):
      if st.out.dtype != st.init.dtype:
        raise CompileError("ReduceStmt init dtype mismatch")
      acc_map[st.out] = st.out.dtype
      _verify_stmts(st.body, alloc_map, acc_map)
    elif isinstance(st, AccumStmt):
      if st.acc not in acc_map:
        raise CompileError("AccumStmt references unknown accumulator")
      if st.val.dtype != acc_map[st.acc]:
        raise CompileError("AccumStmt dtype mismatch")
      if st.rop not in ("add", "mul", "max", "min"):
        raise CompileError(f"AccumStmt invalid op {st.rop!r}")


def verify_stage3_program(prog) -> None:
  """Verify invariants of a Stage 4 LinearProgram before interpretation or C rendering."""
  alloc_map = {}
  for a in prog.allocs:
    if a.size <= 0:
      raise CompileError(f"invalid BufferAlloc size {a.size} for buf {a.id}")
    alloc_map[a.id] = a
  _verify_stmts(prog.body, alloc_map, {})


def verify_stage2(schedule, live_input_ids: set[int], lifespans: dict[int, tuple[int, int]]) -> None:
  """Verify Stage 2 Bufferization & Memory Planner safety invariants (docs/v1-design.md §4)."""
  from uc.ir import MemSpace
  produced: set[int] = set(live_input_ids)
  pooled: list[tuple[int, int, int, int, int, str]] = []  # (id, birth, death, off, end, dev)
  seen_ids: set[int] = set()

  for step, item in enumerate(schedule):
    dev = item.out_alloc.device
    for p in item.input_allocs:
      if p.id not in produced:
        raise CompileError(f"Stage 2 violation: kernel {step} reads unproduced BufferAlloc {p.id}")
      if p.device != dev:
        raise CompileError(f"Stage 2 violation: cross-device edge ({p.device} -> {dev}) without COPY")
      if p.space is not MemSpace.GLOBAL:
        raise CompileError(f"Stage 2 violation: kernel param {p.id} not in GLOBAL space")
    for oa in (item.outs() if hasattr(item, "outs") else [item.out_alloc]):
      if oa.space is not MemSpace.GLOBAL:
        raise CompileError(f"Stage 2 violation: output alloc {oa.id} not in GLOBAL space")
      produced.add(oa.id)
      if oa.id in lifespans and oa.id not in seen_ids:
        seen_ids.add(oa.id)
        b, d = lifespans[oa.id]
        pooled.append((oa.id, b, d, oa.byte_offset, oa.byte_offset + oa.nbytes, dev))

  # Disjointness check: any two pooled buffers overlapping in bytes MUST have disjoint [birth, death]
  for i in range(len(pooled)):
    id1, b1, d1, s1, e1, dev1 = pooled[i]
    for j in range(i + 1, len(pooled)):
      id2, b2, d2, s2, e2, dev2 = pooled[j]
      if dev1 != dev2:
        continue
      bytes_overlap = s1 < e2 and s2 < e1
      life_overlap = not (d1 < b2 or d2 < b1)
      if bytes_overlap and life_overlap:
        raise CompileError(
          f"Stage 2 violation: pooled BufferAllocs {id1} [{b1},{d1}]@{s1}..{e1} and "
          f"{id2} [{b2},{d2}]@{s2}..{e2} overlap in both time and memory!"
        )


def verify_kernel(kernel) -> None:
  """Verify invariants of a Stage 4 single-kernel launch."""
  alloc_map = {}
  for a in kernel.params:
    if a.size <= 0:
      raise CompileError(f"invalid Kernel param size {a.size} for buf {a.id}")
    alloc_map[a.id] = a
  _verify_stmts(kernel.body, alloc_map, {})
