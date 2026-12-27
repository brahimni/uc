"""Week 6: Stage 2 Bufferization, Liveness-Based Memory Planner, and Kernel Execution Scheduler.

Turns a Stage 1 functional tensor DAG into an ordered schedule of `Kernel` launches with:
  * Explicit `BufferAlloc` lifetimes `[birth, death]`
  * Pooled physical arena reuse for non-overlapping intermediates (disable via UC_NO_MEMPLAN=1)
  * `verify_stage1` before partitioning and `verify_stage2` before execution
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import itertools
import math
import os
import weakref
import numpy as np
from uc.dtype import dtypes
from uc.errors import CompileError
from uc.ir import BufferAlloc, MemSpace
from uc.linearize import Kernel, StoreStmt
from uc.parse import shape_of
from uc.rangeify import (
  _KernelCtx, _build_kernel, _flat_index, _launch_kernel, _lower_expr,
  build_scatter_add_kernel,
)
from uc.symbolic import simplify
from uc.uop import ALU1_OPS, ALU2_OPS, Ops, UOp
from uc.verify import verify_stage1, verify_stage2

_alloc_id_ctr = itertools.count(1)
_LIVE_BUFS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def normalize_device(device: str | None) -> str:
  d = device or os.environ.get("UC_DEVICE") or "CPU"
  if d == "CPU":
    return "CPU:0"
  if d == "CUDA":
    return "CUDA:0"
  return d


def np_storage_dtype(dt):
  if dt == dtypes.bf16:
    return np.uint16
  return dt.np


class Buffer:
  """Live physical host/device buffer wrapping a BufferAlloc and its backing storage."""
  __slots__ = ("alloc", "data", "device", "__weakref__")

  def __init__(self, alloc: BufferAlloc, data: np.ndarray, device: str):
    self.alloc = alloc
    self.data = data
    self.device = device
    _LIVE_BUFS[alloc.id] = self

  @classmethod
  def from_numpy(cls, arr: np.ndarray, dtype, device: str) -> Buffer:
    dev = normalize_device(device)
    st_dt = np_storage_dtype(dtype)
    flat = np.ascontiguousarray(arr.reshape(-1), dtype=st_dt)
    alloc = BufferAlloc(next(_alloc_id_ctr), max(1, flat.size), dtype, device=dev, space=MemSpace.GLOBAL)
    return cls(alloc, flat, dev)

  @classmethod
  def zeros(cls, numel: int, dtype, device: str) -> Buffer:
    dev = normalize_device(device)
    st_dt = np_storage_dtype(dtype)
    flat = np.zeros(max(1, numel), dtype=st_dt)
    alloc = BufferAlloc(next(_alloc_id_ctr), max(1, numel), dtype, device=dev, space=MemSpace.GLOBAL)
    return cls(alloc, flat, dev)


def make_leaf_uop(buf: Buffer, shape: tuple[int, ...]) -> UOp:
  """Create a unique Stage 1 leaf UOp backed by a live Buffer (never merges across layers)."""
  return UOp(Ops.TENSOR, buf.alloc.dtype, (), ("buf", buf.alloc.id, tuple(shape)))


@dataclass
class ScheduleItem:
  node: UOp
  kernel: Kernel
  out_alloc: BufferAlloc
  input_allocs: list[BufferAlloc]


@dataclass
class CapturedSchedule:
  """Recorded Stage 2/3 execution plan for `@jit` capture & replay."""
  compiled_kernels: list
  arena_size: int
  intermediate_specs: list[tuple[int, int, object, int]]  # (alloc_id, size, st_dt, byte_offset)
  output_specs: list[tuple[int, int, object]]             # (alloc_id, size, st_dt)
  input_bufs: dict[int, Buffer]
  device: str


_JIT_CAPTURE: list[CapturedSchedule] | None = None


def _align64(n: int) -> int:
  return (n + 63) & ~63


def _plan_arena(schedule: list[ScheduleItem], intermediate_ids: set[int]) -> tuple[dict[int, int], dict[int, tuple[int, int]], int]:
  """Compute liveness [birth, death] and pool byte offsets for dead-slot reuse."""
  birth: dict[int, int] = {}
  death: dict[int, int] = {}
  size_bytes: dict[int, int] = {}

  for i, item in enumerate(schedule):
    oa = item.out_alloc
    if oa.id in intermediate_ids:
      birth[oa.id] = i
      death[oa.id] = i
      size_bytes[oa.id] = _align64(max(1, oa.nbytes))
    for inp in item.input_allocs:
      if inp.id in intermediate_ids:
        death[inp.id] = max(death.get(inp.id, i), i)

  lifespans = {bid: (birth[bid], death[bid]) for bid in birth}
  if os.environ.get("UC_NO_MEMPLAN") == "1":
    offsets: dict[int, int] = {}
    cur = 0
    for bid in sorted(birth):
      offsets[bid] = cur
      cur += size_bytes[bid]
    return offsets, lifespans, cur

  # Greedy best-fit reuse across non-overlapping intermediates
  offsets = {}
  free_blocks: list[tuple[int, int]] = []  # (offset, size)
  in_use: list[tuple[int, int, int]] = []  # (death, offset, size)
  arena_size = 0

  for i, item in enumerate(schedule):
    # Reclaim blocks whose last reader ran strictly before step i
    still_in_use = []
    for d, off, sz in in_use:
      if d < i:
        free_blocks.append((off, sz))
      else:
        still_in_use.append((d, off, sz))
    in_use = still_in_use

    oa = item.out_alloc
    if oa.id in intermediate_ids:
      need = size_bytes[oa.id]
      best_idx = -1
      best_sz = 1 << 62
      for fi, (foff, fsz) in enumerate(free_blocks):
        if fsz >= need and fsz < best_sz:
          best_idx = fi
          best_sz = fsz
      if best_idx >= 0:
        off, fsz = free_blocks.pop(best_idx)
        if fsz > need:
          free_blocks.append((off + need, fsz - need))
      else:
        off = arena_size
        arena_size += need
      offsets[oa.id] = off
      in_use.append((death[oa.id], off, need))

  return offsets, lifespans, arena_size


def realize_uops(targets: list[UOp], device: str = "CPU:0") -> dict[UOp, Buffer]:
  """Compile and run a batch of Stage 1 tensor roots, returning realized Buffers."""
  if not targets:
    return {}
  dev = normalize_device(device)
  verify_stage1(targets)
  target_set = set(targets)

  # Collect reachable nodes up to already-realized leaf Buffers
  nodes: set[UOp] = set()
  users_of: dict[UOp, list[UOp]] = {}
  buf_allocs: dict[UOp, BufferAlloc] = {}
  live_bufs: dict[int, np.ndarray] = {}
  live_input_ids: set[int] = set()

  def _is_live_leaf(u: UOp) -> bool:
    return u.op is Ops.TENSOR and len(u.arg) == 3 and u.arg[0] == "buf"

  stack = list(targets)
  while stack:
    n = stack.pop()
    if n in nodes:
      continue
    nodes.add(n)
    if _is_live_leaf(n):
      bid = n.arg[1]
      b = _LIVE_BUFS.get(bid)
      if b is None:
        raise CompileError(f"referenced Buffer {bid} has been freed")
      buf_allocs[n] = b.alloc
      live_bufs[b.alloc.id] = b.data
      live_input_ids.add(b.alloc.id)
      continue
    if n.op is Ops.TENSOR:
      # Inline constant tensor literal
      shape, flat = n.arg
      arr = np.array(flat, dtype=np_storage_dtype(n.dtype))
      b = Buffer.from_numpy(arr, n.dtype, dev)
      buf_allocs[n] = b.alloc
      live_bufs[b.alloc.id] = b.data
      live_input_ids.add(b.alloc.id)
      continue
    for s in n.src:
      users_of.setdefault(s, []).append(n)
      stack.append(s)

  # Return immediately if every target is already a live leaf Buffer
  result: dict[UOp, Buffer] = {}
  if all(_is_live_leaf(t) for t in targets):
    for t in targets:
      result[t] = _LIVE_BUFS[t.arg[1]]
    return result

  # Decide which nodes to materialize (targets + CONTIGUOUS + SCATTER_ADD + non-fusible REDUCE).
  # Pointwise diamond epilogues like relu(r) = where(0 < r, r, 0), silu(r), and r * r fuse into 1 kernel!
  def _needs_mat_reduce(r: UOp) -> bool:
    seen_fw: set[UOp] = set()
    stk = list(users_of.get(r, ()))
    if r in target_set and stk:
      return True
    hit_targets: set[UOp] = set()
    while stk:
      u = stk.pop()
      if u in seen_fw:
        continue
      seen_fw.add(u)
      if u.op not in ALU1_OPS and u.op not in ALU2_OPS and u.op not in (Ops.CAST, Ops.WHERE, Ops.RESHAPE, Ops.PERMUTE, Ops.FLIP, Ops.SHRINK):
        return True
      if u in target_set:
        hit_targets.add(u)
        if len(hit_targets) > 1 or users_of.get(u):
          return True
      stk.extend(users_of.get(u, ()))
    return False

  mat_nodes: set[UOp] = set()
  for n in nodes:
    if _is_live_leaf(n) or n.op is Ops.TENSOR:
      continue
    if n in target_set or n.op in (Ops.CONTIGUOUS, Ops.SCATTER_ADD):
      mat_nodes.add(n)
    elif n.op is Ops.REDUCE and len(n.arg[1]) > 0 and _needs_mat_reduce(n):
      mat_nodes.add(n)

  # Topologically order materialized nodes (O(V+E))
  mat_order: list[UOp] = []
  seen_m: set[UOp] = set()
  for m in sorted(mat_nodes, key=lambda u: u._id):
    if m in seen_m:
      continue
    stk: list[tuple[UOp, bool]] = [(m, False)]
    while stk:
      nd, exp = stk.pop()
      if exp:
        if nd in mat_nodes:
          mat_order.append(nd)
        continue
      if nd in seen_m:
        continue
      seen_m.add(nd)
      stk.append((nd, True))
      if not _is_live_leaf(nd) and nd.op is not Ops.TENSOR:
        for s in reversed(nd.src):
          if s not in seen_m:
            stk.append((s, False))

  # Create BufferAllocs for materialized nodes (skipping 0-sized)
  intermediate_ids: set[int] = set()
  target_bufs: dict[UOp, Buffer] = {}
  for m in mat_order:
    shape = shape_of(m)
    numel = math.prod(shape)
    if numel == 0:
      b = Buffer.zeros(0, m.dtype, dev)
      buf_allocs[m] = b.alloc
      live_bufs[b.alloc.id] = b.data
      target_bufs[m] = b
      continue
    alloc = BufferAlloc(next(_alloc_id_ctr), numel, m.dtype, device=dev, space=MemSpace.GLOBAL)
    buf_allocs[m] = alloc
    if m not in target_set:
      intermediate_ids.add(alloc.id)

  # Build kernels for each non-empty materialized node
  schedule: list[ScheduleItem] = []
  for ki, m in enumerate(mat_order):
    shape = shape_of(m)
    if math.prod(shape) == 0:
      continue
    out_alloc = buf_allocs[m]
    other_mats = (mat_nodes - {m}) | {n for n in nodes if n.op is Ops.TENSOR}
    if m.op is Ops.SCATTER_ADD:
      k = build_scatter_add_kernel(f"s2_sa_{ki}", m, out_alloc, buf_allocs, other_mats)
    else:
      ctx = _KernelCtx(buf_allocs=buf_allocs)
      out_ranges = tuple(ctx.new_range(d) for d in shape)
      src_node = m.src[0] if m.op is Ops.CONTIGUOUS else m
      val = _lower_expr(src_node, out_ranges, ctx, other_mats)
      if val.dtype == dtypes.i32 or val.dtype == dtypes.bool or val.op is Ops.CONST:
        val = simplify(val)
      flat_out = _flat_index(out_ranges, shape)
      k = _build_kernel(
        f"s2_k_{ki}", out_ranges, [val, flat_out], ctx,
        lambda oa=out_alloc, fo=flat_out, v=val: [StoreStmt(oa, fo, v)],
        extra_params=[out_alloc],
      )
    inp_allocs = [p for p in k.params if p.id != out_alloc.id]
    schedule.append(ScheduleItem(m, k, out_alloc, inp_allocs))

  # Stage 2 Memory Planner: pool offsets for intermediates + Stage 2 verifier
  offsets, lifespans, arena_size = _plan_arena(schedule, intermediate_ids)
  if offsets:
    # Patch byte_offset onto every pooled BufferAlloc
    patched: dict[int, BufferAlloc] = {}
    for item in schedule:
      if item.out_alloc.id in offsets:
        oa2 = replace(item.out_alloc, byte_offset=offsets[item.out_alloc.id])
        patched[oa2.id] = oa2
        item.out_alloc = oa2
    for item in schedule:
      item.input_allocs = [patched.get(p.id, p) for p in item.input_allocs]
      item.kernel = Kernel(item.kernel.name, [patched.get(p.id, p) for p in item.kernel.params], item.kernel.body)

  verify_stage2(schedule, live_input_ids, lifespans)

  # Allocate pooled arena for intermediates & fresh Buffers for targets (np.empty: kernels overwrite output, SCATTER_ADD has ZeroStmt)
  arena = np.empty(max(1, arena_size), dtype=np.uint8) if arena_size > 0 else None
  for item in schedule:
    oa = item.out_alloc
    st_dt = np_storage_dtype(oa.dtype)
    if oa.id in intermediate_ids:
      assert arena is not None
      view = np.frombuffer(arena, dtype=st_dt, count=oa.size, offset=oa.byte_offset)
      live_bufs[oa.id] = view
    else:
      data = np.empty(oa.size, dtype=st_dt)
      target_bufs[item.node] = Buffer(oa, data, dev)
      live_bufs[oa.id] = data

  # Execute kernels in topological order (apply Stage 3 CPU optimizations on C backend)
  backend = os.environ.get("UC_BACKEND") or "c"
  from uc.opt import optimize_kernel
  if backend == "c":
    from uc.runtime.cpu import exec_compiled_kernel_c, prepare_kernel_c
    compiled_kernels = []
    for item in schedule:
      k = optimize_kernel(item.kernel)
      ck = prepare_kernel_c(k)
      compiled_kernels.append(ck)
      exec_compiled_kernel_c(ck, live_bufs)
    if _JIT_CAPTURE is not None:
      inter_specs = [
        (item.out_alloc.id, item.out_alloc.size, np_storage_dtype(item.out_alloc.dtype), item.out_alloc.byte_offset)
        for item in schedule if item.out_alloc.id in intermediate_ids
      ]
      out_specs = [
        (item.out_alloc.id, item.out_alloc.size, np_storage_dtype(item.out_alloc.dtype))
        for item in schedule if item.out_alloc.id not in intermediate_ids
      ]
      inp_bufs: dict[int, Buffer] = {}
      for item in schedule:
        for ia in item.input_allocs:
          if ia.id in live_input_ids and ia.id in _LIVE_BUFS:
            inp_bufs[ia.id] = _LIVE_BUFS[ia.id]
      _JIT_CAPTURE.append(CapturedSchedule(
        compiled_kernels=compiled_kernels,
        arena_size=arena_size,
        intermediate_specs=inter_specs,
        output_specs=out_specs,
        input_bufs=inp_bufs,
        device=dev,
      ))
  else:
    for item in schedule:
      _launch_kernel(item.kernel, live_bufs, backend)

  for t in targets:
    if _is_live_leaf(t):
      result[t] = _LIVE_BUFS[t.arg[1]]
    else:
      result[t] = target_bufs[t]
  return result
