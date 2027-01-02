"""Week 6: Stage 2 Bufferization, Liveness-Based Memory Planner, and Kernel Execution Scheduler.

Turns a Stage 1 functional tensor DAG into an ordered schedule of `Kernel` launches with:
  * Explicit `BufferAlloc` lifetimes `[birth, death]`
  * Pooled physical arena reuse for non-overlapping intermediates (disable via UC_NO_MEMPLAN=1)
  * `verify_stage1` before partitioning and `verify_stage2` before execution
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import heapq
import itertools
import math
import os
import weakref
import numpy as np
from uc.dtype import dtypes
from uc.errors import CompileError
from uc.ir import BufferAlloc, MemSpace
from uc.legalize import legalize_halves
from uc.linearize import Kernel, StoreStmt
from uc.parse import shape_of
from uc.rangeify import (
  _KernelCtx, _build_kernel, _flat_index, _launch_kernel, _lower_expr,
  build_scatter_add_kernel, free_ranges,
)
from uc.runtime import backend_for
from uc.opt_gpu import build_attention_kernel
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
  """Live physical buffer: a BufferAlloc and its storage (numpy on CPU, a CudaArray on CUDA)."""
  __slots__ = ("alloc", "data", "device", "__weakref__")

  def __init__(self, alloc: BufferAlloc, data, device: str):
    self.alloc = alloc
    self.data = data
    self.device = device
    _LIVE_BUFS[alloc.id] = self

  @classmethod
  def from_numpy(cls, arr: np.ndarray, dtype, device: str) -> Buffer:
    dev = normalize_device(device)
    st_dt = np_storage_dtype(dtype)
    flat = np.ascontiguousarray(arr.reshape(-1), dtype=st_dt)
    if flat.size == 0 and not dev.startswith("CPU"):
      flat = np.zeros(1, dtype=st_dt)    # drivers refuse 0-byte allocations
    alloc = BufferAlloc(next(_alloc_id_ctr), max(1, flat.size), dtype, device=dev, space=MemSpace.GLOBAL)
    return cls(alloc, backend_for(dev).upload(flat, dev), dev)

  def host(self) -> np.ndarray:
    """The contents as a flat host array in storage dtype (waits for queued GPU work)."""
    return backend_for(self.device).download(self.data)

  @classmethod
  def zeros(cls, numel: int, dtype, device: str) -> Buffer:
    dev = normalize_device(device)
    st_dt = np_storage_dtype(dtype)
    flat = np.zeros(max(1, numel), dtype=st_dt)
    alloc = BufferAlloc(next(_alloc_id_ctr), max(1, numel), dtype, device=dev, space=MemSpace.GLOBAL)
    return cls(alloc, backend_for(dev).upload(flat, dev), dev)


def make_leaf_uop(buf: Buffer, shape: tuple[int, ...]) -> UOp:
  """Create a unique Stage 1 leaf UOp backed by a live Buffer (never merges across layers)."""
  return UOp(Ops.TENSOR, buf.alloc.dtype, (), ("buf", buf.alloc.id, tuple(shape)))


@dataclass
class ScheduleItem:
  node: UOp
  kernel: Kernel
  out_alloc: BufferAlloc
  input_allocs: list[BufferAlloc]
  extra: list = field(default_factory=list)      # (node, alloc): more outputs the kernel writes (Kernel.side)

  def outs(self) -> list[BufferAlloc]:
    return [self.out_alloc] + [a for _, a in self.extra]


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
    for oa in item.outs():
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

    for oa in item.outs():
      if oa.id not in intermediate_ids:
        continue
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


def _peel_reshape(u: UOp) -> UOp:
  while u.op is Ops.RESHAPE:
    u = u.src[0]
  return u


def _column_sum_source(s: UOp) -> tuple[UOp, int] | None:
  """(Y, k) when S (through reshapes) = sum of Y over Y's first k axes, the rest kept in order -- Y possibly seen
  through one permute (the bias gradient sums dpre^T over its last axis).  Otherwise None."""
  r = _peel_reshape(s)
  if r.op is Ops.ADD:                  # acc + sum(Y): a gradient accumulated over micro-batches (no other reduce)
    red = [x for x in map(_peel_reshape, r.src) if x.op is Ops.REDUCE]
    rest = [x for x in r.src if _peel_reshape(x).op is not Ops.REDUCE]
    if len(red) != 1 or len(rest) != 1 or any(u.op in (Ops.REDUCE, Ops.SCATTER_ADD, Ops.ATTENTION)
                                              for u in rest[0].toposort()):
      return None
    r = red[0]
  if r.op is not Ops.REDUCE or r.arg[0] != "add" or not r.arg[1]:
    return None
  y, axes = r.src[0], tuple(sorted(r.arg[1]))
  order = list(range(len(shape_of(y))))
  if y.op is Ops.PERMUTE:
    y, order = y.src[0], list(y.arg)
  red = [order[a] for a in axes]
  kept = [order[a] for a in range(len(order)) if a not in axes]
  k = len(red)
  if red != list(range(k)) or kept != list(range(k, len(order))) or not kept:
    return None
  if math.prod(shape_of(s)) != math.prod(shape_of(y)[k:]):
    return None
  return y, k


def _column_sum_pairs(mat_order: list[UOp], mat_nodes: set[UOp], users_of: dict) -> dict[UOp, UOp]:
  """{S: M} where S = sum of Y over its leading axes (through reshapes) and M = half(Y), Y elementwise, not stored.

  The tanh-GELU backward: dpre (f32, recomputed from the GEMM output and dh) is summed over the rows for the bias
  gradient and rounded to bf16 for the dX and dW GEMMs.  Two kernels recompute it -- the column sum does so inside
  its serial row loop, where the derivative's ~60 instructions per element made it compute-bound (245 us of
  GPT-2's 423 us per layer).  One kernel computes Y once per element, stores half(Y) and accumulates the sum."""
  pairs: dict[UOp, UOp] = {}
  used: set[UOp] = set()
  for s in mat_order:
    if s in used or (src := _column_sum_source(s)) is None:
      continue
    y, _ = src
    ys = shape_of(y)
    if y in mat_nodes or y.op is Ops.TENSOR or not y.src or y.dtype != dtypes.f32:
      continue
    for m in users_of.get(y, ()):
      if (m in mat_nodes and m not in used and m.op is Ops.CAST and m.dtype in (dtypes.bf16, dtypes.f16)
          and shape_of(m) == ys):
        pairs[s] = m
        used.update((s, m))
        break
  return pairs


def _column_sum_with_store(ki: int, s: UOp, m: UOp, buf_allocs: dict, mat_nodes: set[UOp], nodes: set[UOp]) -> ScheduleItem:
  """One kernel for a _column_sum_pairs pair: S's reduction, with M = half(Y) stored inside its loop (Kernel.side).
  Y's reduced axes lead, so Y[flat] = Y[red_flat * |S| + out_flat] and the store needs no index math beyond that."""
  ctx = _KernelCtx(buf_allocs=buf_allocs)
  shape, (y, k) = shape_of(s), _column_sum_source(s)
  ys = shape_of(y)
  out_alloc, m_alloc = buf_allocs[s], buf_allocs[m]
  others = (mat_nodes - {s, m}) | {n for n in nodes if n.op is Ops.TENSOR}
  out_ranges = tuple(ctx.new_range(d) for d in shape)
  val = _lower_expr(s, out_ranges, ctx, others)
  (ri,) = ctx.reduces
  red = tuple(ri.red_ranges)
  assert tuple(x.arg[0] for x in red) == ys[:k], (red, ys, k)
  flat_out = _flat_index(out_ranges, shape)
  m_idx = simplify(UOp(Ops.ADD, dtypes.i32, (UOp(Ops.MUL, dtypes.i32, (_flat_index(red, ys[:k]),
                                                                           UOp.const(dtypes.i32, math.prod(shape)))), flat_out)))
  m_val = UOp(Ops.CAST, m.dtype, (ri.val,))
  ri.side = ((m_alloc, m_idx, m_val, None),)
  k = _build_kernel(f"s2_k_{ki}", out_ranges, [val, flat_out], ctx,
                    lambda: [StoreStmt(out_alloc, flat_out, val)], extra_params=[out_alloc, m_alloc])
  k = replace(k, side=((m_alloc, m_idx, m_val, red + out_ranges),))
  inp = [p for p in k.params if p.id not in (out_alloc.id, m_alloc.id)]
  return ScheduleItem(s, k, out_alloc, inp, [(m, m_alloc)])


def _attention_bwd_pairs(mat_order: list[UOp]) -> dict[UOp, UOp]:
  """dq node -> the dkv node with the same inputs (the two halves of one attention's backward), when both are
  materialized and the heads are not grouped (grouped dK/dV are summed over a group afterwards)."""
  dkv = {(m.src, m.arg[0]): m for m in mat_order if m.op is Ops.ATTENTION and len(m.arg) > 1 and m.arg[1] == "dkv"}
  out = {}
  for m in mat_order:
    if m.op is Ops.ATTENTION and len(m.arg) > 1 and m.arg[1] == "dq" and (m.src, m.arg[0]) in dkv:
      if shape_of(m.src[0])[1] == shape_of(m.src[1])[1]:
        out[m] = dkv[(m.src, m.arg[0])]
  return out


def _fused_attention_bwd(ki: int, dq: UOp, dkv: UOp, buf_allocs: dict, mat_nodes: set[UOp], nodes: set[UOp]) -> ScheduleItem | None:
  """One program for both halves of an attention backward (opt_gpu._attention_dqkv): the dkv kernel, which also
  accumulates dq.  It runs at dq's place in the order; dkv has the same inputs, so they are ready there too, and
  its users all come later.  None (build them apart) unless the kernel reads q, k, v, dO straight from buffers, or is
  the f32 kernel."""
  from uc.opt_gpu import build_attention_kernel
  dq_alloc, dkv_alloc = buf_allocs[dq], buf_allocs[dkv]
  others = (mat_nodes - {dq, dkv}) | {n for n in nodes if n.op is Ops.TENSOR}
  k = build_attention_kernel(f"s2_attn_{ki}", dkv, dkv_alloc, buf_allocs, others)
  p = k.plan
  f32 = p.half == dtypes.f32                 # the f32 kernel (renderer_cuda._attention_f32) stages its own tiles
  if p.direct is None and not f32:
    return None
  B, H, T, D = shape_of(dq.src[0])
  idx = _flat_index((p.vg, p.vt, p.vd), (B * H, T, D))
  scaled = UOp(Ops.MUL, dtypes.f32, (p.acc, UOp.const(dtypes.f32, D ** -0.5)))
  val = scaled if dq.dtype == dtypes.f32 else UOp(Ops.CAST, dq.dtype, (scaled,))
  # keys per block (dq gets one atomic add per key block): 64 on Hopper (660 vs 686 us a GPT-2 layer's attention,
  # forward and backward), 128 on Ada (640 vs 906 us)
  from uc.runtime import cuda as _rt
  bt = int(os.environ.get("UC_ATTN_BWD_TQ") or (64 if _rt.device(dq_alloc.device).arch >= 90 else 128))
  tq = 64 if f32 else bt if shape_of(dkv)[2] % bt == 0 and bt % p.KT == 0 else p.TQ
  k = replace(k, params=k.params + [dq_alloc], plan=replace(p, dq_out=(dq_alloc, idx, val), TQ=tq))
  inp = [a for a in k.params if a.id not in (dq_alloc.id, dkv_alloc.id)]
  return ScheduleItem(dq, k, dq_alloc, inp, [(dkv, dkv_alloc)])


# GPU: materialized elementwise values of one shape that are computed near each other in the schedule share one map
# kernel with one store each -- AdamW's m, v and parameter (3 kernels per parameter re-reading g, m and v), and other
# siblings.  UC_MAP_GROUP=0 turns it off.
MAP_GROUP = os.environ.get("UC_MAP_GROUP", "1") != "0"
MAP_GROUP_WINDOW = 8                   # how far ahead in the schedule to look for members


def _map_frontier(n: UOp, mat_nodes: set[UOp], members: set[UOp]) -> tuple[set[UOp], bool]:
  """The materialized values n's kernel reads (members are computed in the same kernel: looked through), and
  whether lowering it would build a reduction (then it is not a map)."""
  reads, reduces, seen = set(), False, set()
  stack = list(n.src[:1] if n.op is Ops.CONTIGUOUS else n.src)
  while stack:
    x = stack.pop()
    if x in seen:
      continue
    seen.add(x)
    if x in mat_nodes and x not in members:
      reads.add(x)
      continue
    if x.op is Ops.TENSOR:
      continue
    if x.op in (Ops.REDUCE, Ops.SCATTER_ADD, Ops.ATTENTION, Ops.GATHER):
      reduces = True
    stack.extend(x.src)
  return reads, reduces


def _map_group(ki: int, m: UOp, mat_order: list[UOp], pos: dict[UOp, int], mat_nodes: set[UOp],
               skip) -> list[UOp]:
  """m and the later materialized values that can join its map kernel: elementwise (no reduction), the same shape
  and element size (so the vector map still applies), and ready at m's place -- every value one reads is computed
  before m or is a member.  The kernel runs at m's place: what it reads is there, and its members' users come later
  (the order is topological).  Members read each other in registers: each is lowered with the others inlined."""
  shape, size = shape_of(m), m.dtype.itemsize
  if not m.dtype.is_float or size not in (2, 4):
    return [m]
  members = {m}
  reads, red = _map_frontier(m, mat_nodes, members)
  if red:
    return [m]
  group = [m]
  for n in mat_order[ki + 1: ki + 1 + MAP_GROUP_WINDOW]:
    if skip(n) or not n.dtype.is_float or n.dtype.itemsize != size or shape_of(n) != shape:
      continue
    r, red = _map_frontier(n, mat_nodes, members | {n})
    if red or any(pos[x] >= pos[m] for x in r):
      continue
    group.append(n)
    members.add(n)
  return group


def _strip(u: UOp, ops) -> UOp:
  while u.op in ops:
    u = u.src[0]
  return u


def _row_stats_pairs(mat_order: list[UOp]) -> dict[UOp, UOp]:
  """m -> s for the two statistics of a softmax over the last axis, both materialized: m = max_k x[.., k] and
  s = sum_k exp2((x[.., k] - m) * c) of the same x (log_softmax, logsumexp, cross-entropy).  See RowStatsPlan."""
  maxes = {}
  for m in mat_order:
    if m.op is Ops.REDUCE and m.arg[0] == "max" and m.dtype == dtypes.f32:
      xs = shape_of(m.src[0])
      if len(xs) >= 2 and tuple(m.arg[1]) == (len(xs) - 1,):
        maxes[(m.src[0], m)] = m
  out = {}
  for s_ in mat_order:
    if not (s_.op is Ops.REDUCE and s_.arg[0] == "add" and s_.dtype == dtypes.f32 and s_.src[0].op is Ops.EXP2):
      continue
    mul = s_.src[0].src[0]
    if mul.op is not Ops.MUL:
      continue
    for sub, cst in (mul.src, mul.src[::-1]):
      cst = _strip(cst, (Ops.EXPAND, Ops.RESHAPE))
      if sub.op is not Ops.SUB or cst.op is not Ops.CONST or not cst.arg > 0:
        continue
      x, e = sub.src
      base = _strip(e, (Ops.EXPAND, Ops.RESHAPE, Ops.DETACH))
      m = maxes.get((x, base))
      xs = shape_of(x)
      if m is None or tuple(s_.arg[1]) != (len(xs) - 1,) or shape_of(e) != xs:
        continue
      # e must broadcast m along the last axis alone: its views only add or expand a trailing 1
      views, u = [], e
      while u is not base:
        views.append(u)
        u = u.src[0]
      if all(v.op is Ops.DETACH or shape_of(v) in (xs, xs[:-1] + (1,), xs[:-1]) for v in views):
        out[m] = (s_, float(cst.arg))
        break
  return out


def _row_stats_item(ki: int, m: UOp, s_: UOp, c: float, buf_allocs: dict, mat_nodes: set[UOp], nodes: set[UOp]) -> ScheduleItem | None:
  """One RowStatsPlan kernel writing m and s, at m's place in the order (s reads only x and m, and comes later), or
  None unless x is a half buffer read row by row (x[r, k] at r * C + k) with C a multiple of 8."""
  from uc.opt_gpu import RowStatsPlan, _flatten_add, _linear_coef
  xs = shape_of(m.src[0])
  R, C = math.prod(xs[:-1]), xs[-1]
  if C % 8:
    return None
  ctx = _KernelCtx(buf_allocs=buf_allocs)
  ranges = tuple(ctx.new_range(d) for d in xs)
  others = (mat_nodes - {m, s_}) | {n for n in nodes if n.op is Ops.TENSOR}
  xv = simplify(_lower_expr(m.src[0], ranges, ctx, others))
  if not (xv.op is Ops.CAST and xv.dtype == dtypes.f32 and xv.src[0].op is Ops.LOAD and xv.src[0].dtype in (dtypes.bf16, dtypes.f16)):
    return None
  ld = xv.src[0]
  idx = simplify(ld.src[1])
  flat = _flat_index(ranges, xs)
  terms = _flatten_add(idx)
  if _linear_coef(idx, ranges[-1]) != 1 or any(_linear_coef(idx, r) != _linear_coef(flat, r) for r in ranges) or \
     any(not free_ranges(t) for t in terms):
    return None
  pid = ld.src[0].arg[0]
  x_alloc = next(a for a in ctx.params if a.id == pid)
  if x_alloc.size != R * C:
    return None
  m_alloc, s_alloc = buf_allocs[m], buf_allocs[s_]
  half = "bf16" if ld.dtype == dtypes.bf16 else "f16"
  k = Kernel(f"s2_stats_{ki}", [x_alloc, m_alloc, s_alloc], [], plan=RowStatsPlan(R, C, x_alloc.id, m_alloc.id, s_alloc.id, c, half))
  return ScheduleItem(m, k, m_alloc, [x_alloc], [(s_, s_alloc)])


def _pair_vocab_grad(schedule: list[ScheduleItem]) -> None:
  """Keep half logits in registers across the row reduction and its gradient.

  Move a pointwise consumer up only if every other input is already available.
  The original map expression is reused, including upstream scaling and casts.
  """
  from uc.opt_gpu import RowStatsPlan, _nest
  produced = {a.id: i for i, item in enumerate(schedule) for a in item.outs()}
  remove = set()
  for i, stats in enumerate(schedule):
    p = stats.kernel.plan
    if not isinstance(p, RowStatsPlan) or not 4096 <= p.C <= 65536: continue
    for j in range(i+1, min(i+9, len(schedule))):
      item = schedule[j]
      if (item.extra or item.kernel.plan or item.kernel.side or item.kernel.row_side
          or item.out_alloc.size != p.R*p.C or item.out_alloc.dtype != dtypes.bf16): continue
      ids = {a.id for a in item.input_allocs}
      if not {p.x, p.m, p.s} <= ids or any(produced.get(a, -1) > i for a in ids): continue
      n = _nest(item.kernel)
      shape = tuple(r.arg[0] for r in n.outs)
      if (not shape or shape[-1] != p.C or math.prod(shape) != p.R*p.C or n.cond is not None
          or n.scatter or n.more or n.idx is not _flat_index(n.outs, shape)): continue
      row = _flat_index(n.outs[:-1], shape[:-1])
      loads = [u for u in n.val.toposort() if u.op is Ops.LOAD]
      if any(u.op is Ops.ACC for u in n.val.toposort()): continue
      if any(len(u.src) != 2 or u.src[0].op is not Ops.PARAM or
             u.src[1] is not (n.idx if u.src[0].arg[0] == p.x else row) for u in loads): continue
      extra = [a for a in item.input_allocs if a.id not in (p.x, p.m, p.s)]
      stats.input_allocs.extend(extra)
      stats.extra.append((item.node, item.out_alloc))
      stats.kernel = replace(stats.kernel, params=stats.kernel.params + extra + [item.out_alloc],
                             plan=replace(p, gradient=n))
      remove.add(j)
      break
  schedule[:] = [item for i, item in enumerate(schedule) if i not in remove]


ROW_FUSE_MAX = 4096   # a reduction with no parallel rows may be recomputed by at most this many threads


def _inline_row_reduces(mat_nodes: set[UOp], target_set: set[UOp], users_of: dict, buf_allocs: dict, tensors: set[UOp]) -> None:
  """GPU scheduling rule (week 8): keep a REDUCE inside its consumer's kernel when both work on the same rows.

  softmax(x) = exp(x - max) / sum(exp(x - max)): one block computes max, then sum, then writes its row, so each
  element comes from HBM once and only one kernel launches.  Legal when every reduction of the fused kernel varies
  with the same output ranges (the row): then a block computes each of them exactly once."""
  def materialized_users(r: UOp) -> set[UOp]:
    out, seen, stack = set(), set(), list(users_of.get(r, ()))
    while stack:
      u = stack.pop()
      if u in seen:
        continue
      seen.add(u)
      if u in mat_nodes:
        out.add(u)
      else:
        stack.extend(users_of.get(u, ()))
    return out

  def fits(root: UOp, r: UOp) -> bool:
    shape = shape_of(root)
    if root.op in (Ops.SCATTER_ADD, Ops.ATTENTION) or math.prod(shape) == 0:
      return False
    ctx = _KernelCtx(buf_allocs=buf_allocs)
    outs = tuple(ctx.new_range(d) for d in shape)
    _lower_expr(root.src[0] if root.op is Ops.CONTIGUOUS else root, outs, ctx, (mat_nodes - {r, root}) | tensors)
    memo: dict = {}
    rows = {frozenset(x for x in free_ranges(ri.acc_uop, memo) if x.arg[0] > 1) for ri in ctx.reduces}
    if len(rows) != 1 or not next(iter(rows)) <= set(outs):
      return False
    row = next(iter(rows))
    work = max([math.prod(x.arg[0] for x in outs if x not in row)] + [math.prod(x.arg[0] for x in ri.red_ranges) for ri in ctx.reduces])
    return bool(row) or work <= ROW_FUSE_MAX

  changed = True
  while changed:
    changed = False
    for r in sorted((n for n in mat_nodes if n.op is Ops.REDUCE and n not in target_set), key=lambda u: -u._id):
      roots = materialized_users(r)
      if len(roots) == 1 and fits(next(iter(roots)), r):
        mat_nodes.discard(r)
        changed = True


ROW_LOCAL = os.environ.get("UC_ROW_LOCAL", "1") != "0"


def _row_fits(host: UOp, inl: set[UOp], mat_nodes: set[UOp], buf_allocs: dict, tensors: set[UOp]) -> object:
  """The lowering context of host with the nodes inl computed inside it, if that is a `row` kernel: its reductions all
  vary with the same rows, which are output ranges, and it has output columns of its own.  Else None."""
  shape = shape_of(host)
  if host.op in (Ops.SCATTER_ADD, Ops.ATTENTION, Ops.REDUCE) or math.prod(shape) == 0:
    return None
  ctx = _KernelCtx(buf_allocs=buf_allocs)
  outs = tuple(ctx.new_range(d) for d in shape)
  _lower_expr(host.src[0] if host.op is Ops.CONTIGUOUS else host, outs, ctx, (mat_nodes - inl - {host}) | tensors)
  memo: dict = {}
  rows = {frozenset(x for x in free_ranges(ri.acc_uop, memo) if x.arg[0] > 1) for ri in ctx.reduces}
  if len(rows) != 1:
    return None
  row = next(iter(rows))
  if not row or not row <= set(outs) or row == {x for x in outs if x.arg[0] > 1}:
    return None
  return ctx


def _unstore_row_locals(mat_nodes: set[UOp], target_set: set[UOp], users_of: dict, buf_allocs: dict,
                        tensors: set[UOp], keep: set[UOp]) -> bool:
  """GPU scheduling rule: an elementwise value given a buffer for having several uses (_materialize_expensive_pointwise)
  whose uses all sit in one `row` kernel -- inside its reductions and in its output -- is recomputed there instead.
  A layernorm backward's variance term, coef(row) * (x - mean), is read by the sum that gives the mean's gradient and
  again by dx: one block per row does both, reading x from L1 the second time, where the buffer cost a write and a
  read of the whole tensor and a second kernel.  Returns whether anything changed (_inline_row_reduces may then find
  reductions with one reader left)."""
  def readers(t: UOp) -> set[UOp]:
    out, seen, stack = set(), set(), list(users_of.get(t, ()))
    while stack:
      u = stack.pop()
      if u in seen:
        continue
      seen.add(u)
      if u in mat_nodes:
        out.add(u)
      else:
        stack.extend(users_of.get(u, ()))
    return out
  changed = False
  for t in sorted(mat_nodes, key=lambda u: -u._id):
    if (t in target_set or t in keep or t.op in (Ops.REDUCE, Ops.CONTIGUOUS, Ops.SCATTER_ADD, Ops.ATTENTION)
        or t.op is Ops.TENSOR or not t.src):
      continue
    rs = readers(t)
    if len(rs) != 1:
      continue
    host = next(iter(rs))
    if shape_of(host) != shape_of(t) or host in keep:
      continue
    if _row_fits(host, {t}, mat_nodes, buf_allocs, tensors) is not None:
      mat_nodes.discard(t)
      changed = True
  return changed


ROW_SIDE = os.environ.get("UC_ROW_SIDE", "1") != "0"
ROW_SIDE_FULL = os.environ.get("UC_ROW_SIDE_FULL", "1") != "0"    # 0: absorb reductions only, not elementwise values


def _row_side_reduces(mat_nodes: set[UOp], users_of: dict, buf_allocs: dict, tensors: set[UOp],
                      exclude: set[UOp]) -> dict[UOp, list[UOp]]:
  """GPU scheduling rule: a stored value with several readers -- a row reduction, or an elementwise value of the
  reader's shape -- is computed inside the first reader that works on the same rows, which also stores it for the
  others: a reduction once per row (Kernel.row_side), an elementwise value beside its own output.  Returns host ->
  absorbed nodes.

  A layernorm's mean and variance are read by its normalized output and again by the backward, so
  _inline_row_reduces (one reader) keeps them: three kernels, each reading x from memory.  Here the kernel of the
  bf16 row the next GEMM reads computes both, and also writes what the backward reads (the f32 normalized row, or the
  residual stream x + a + b feeding it): one pass over x.  Legal when the host's reductions all vary with the same
  rows and it has columns of its own (a `row` kernel), each absorbed reduction is one accumulator at one index, each
  absorbed elementwise value is computed at the host's own index, and no other reader is an ancestor of the host
  (the readers are ordered after it: _order_after_hosts).  An absorbed host passes its nodes on to its new host.
  Repeated until nothing changes: a value may fit only once the reductions it needs are in the same kernel."""
  absorbed: dict[UOp, UOp] = {}
  hosts: dict[UOp, list[UOp]] = {}

  def readers(r: UOp) -> set[UOp]:
    out, seen, stack = set(), set(), list(users_of.get(r, ()))
    while stack:
      u = stack.pop()
      if u in seen:
        continue
      seen.add(u)
      if u in mat_nodes and u not in absorbed:
        out.add(u)
      else:
        stack.extend(users_of.get(u, ()))
    return out

  def fits(host: UOp, inl: set[UOp]) -> bool:
    if host in exclude or (ctx := _row_fits(host, inl, mat_nodes, buf_allocs, tensors)) is None:
      return False
    outs = next(k[1] for k in ctx.memo if k[0] is (host.src[0] if host.op is Ops.CONTIGUOUS else host))
    for r in inl:
      keys = [k for k in ctx.memo if k[0] is r]
      if r.op is Ops.REDUCE:
        if len(keys) != 1 or ctx.memo[keys[0]].op is not Ops.ACC:
          return False
      elif not any(k[1] == outs for k in keys):
        return False
    return True

  def candidate(n: UOp) -> bool:
    if n in exclude or n in absorbed:
      return False
    if n.op is Ops.REDUCE:
      return True
    return ROW_SIDE_FULL and n.op not in (Ops.CONTIGUOUS, Ops.SCATTER_ADD, Ops.ATTENTION, Ops.TENSOR) and bool(n.src)

  changed = True
  while changed:
    changed = False
    for r in sorted((n for n in mat_nodes if candidate(n)), key=lambda u: -u._id):
      users = readers(r)
      if len(users) < 2:
        continue
      for host in sorted(users, key=lambda u: u._id):
        if r.op is not Ops.REDUCE and shape_of(host) != shape_of(r):
          continue
        before = set(host.toposort())
        if any(w in before for w in users if w is not host):
          continue
        inl = set(hosts.get(host, ())) | {r} | set(hosts.get(r, ()))
        if fits(host, inl):
          for x in hosts.pop(r, []) + [r]:
            hosts.setdefault(host, []).append(x)
            absorbed[x] = host
          changed = True
          break
  return hosts


def _order_after_hosts(mat_order: list[UOp], mat_nodes: set[UOp], host_of: dict[UOp, UOp]) -> list[UOp]:
  """mat_order, re-sorted so that every kernel reading an absorbed reduction's buffer runs after the reduction's host
  (which writes it); otherwise in the same order.  An absorbed reduction has no kernel: it is placed after its host,
  and the host takes over its inputs.  _row_side_reduces checked no other reader is an ancestor of the host, so the
  order exists."""
  def frontier(m: UOp) -> set[UOp]:
    found, seen, stack = set(), set(), list(m.src) if m.op is not Ops.TENSOR else []
    while stack:
      u = stack.pop()
      if u in seen:
        continue
      seen.add(u)
      if u in mat_nodes:
        found.add(u)
      elif u.op is not Ops.TENSOR:
        stack.extend(u.src)
    return found
  front = {m: frontier(m) for m in mat_order}
  deps: dict[UOp, set[UOp]] = {}
  for m in mat_order:
    if m in host_of:
      deps[m] = {host_of[m]}
      continue
    ds, todo = set(), list(front[m])
    while todo:                           # the host reads what its absorbed reductions read
      d = todo.pop()
      if host_of.get(d) is m:
        todo.extend(x for x in front.get(d, ()) if x not in ds)
      else:
        ds.add(d)
    deps[m] = ds
  pos = {m: i for i, m in enumerate(mat_order)}
  users: dict[UOp, list[UOp]] = {m: [] for m in mat_order}
  indeg = {m: 0 for m in mat_order}
  for m, ds in deps.items():
    for d in ds:
      if d in users:
        users[d].append(m)
        indeg[m] += 1
  ready = [(pos[m], m._id, m) for m in mat_order if indeg[m] == 0]
  heapq.heapify(ready)
  out = []
  while ready:
    _, _, m = heapq.heappop(ready)
    out.append(m)
    for u in users[m]:
      indeg[u] -= 1
      if indeg[u] == 0:
        heapq.heappush(ready, (pos[u], u._id, u))
  assert len(out) == len(mat_order), "row-side reductions: cyclic order"
  return out


def _row_side_item(ki: int, m: UOp, rs: list[UOp], buf_allocs: dict, mat_nodes: set[UOp], nodes: set[UOp]) -> ScheduleItem:
  """m's kernel with the nodes rs inlined and also stored: a reduction at its own index once per row
  (Kernel.row_side), an elementwise value beside m's own store."""
  ctx = _KernelCtx(buf_allocs=buf_allocs)
  shape = shape_of(m)
  out_ranges = tuple(ctx.new_range(d) for d in shape)
  others = (mat_nodes - set(rs) - {m}) | {n for n in nodes if n.op is Ops.TENSOR}
  val = _lower_expr(m.src[0] if m.op is Ops.CONTIGUOUS else m, out_ranges, ctx, others)
  out_alloc, flat_out = buf_allocs[m], _flat_index(out_ranges, shape)
  row_side, beside = [], []
  for r in rs:
    if r.op is Ops.REDUCE:                 # once per row
      (key,) = [k for k in ctx.memo if k[0] is r]
      row_side.append((buf_allocs[r], simplify(_flat_index(key[1], shape_of(r))), ctx.memo[key]))
    else:                                  # an elementwise value of m's shape, at m's own index
      beside.append((buf_allocs[r], ctx.memo[(r, out_ranges)]))
  allocs = [out_alloc] + [buf_allocs[r] for r in rs]
  k = _build_kernel(f"s2_k_{ki}", out_ranges, [val, flat_out] + [v for _, v in beside], ctx,
                    lambda: [StoreStmt(out_alloc, flat_out, val)] + [StoreStmt(a, flat_out, v) for a, v in beside],
                    extra_params=allocs)
  k = replace(k, row_side=tuple(row_side))
  ids = {a.id for a in allocs}
  return ScheduleItem(m, k, out_alloc, [p for p in k.params if p.id not in ids], [(r, buf_allocs[r]) for r in rs])


RECOMPUTE_MAX = int(os.environ.get("UC_RECOMPUTE_MAX", "24"))   # fused ALU ops a value may cost before it gets a buffer
# GPU, a value read only by elementwise kernels: storing and re-reading it costs ~8 bytes per element of HBM traffic,
# recomputing it ~1 ALU op per op of cost, and an H100 does ~20 f32 ops per byte it moves
RECOMPUTE_MAP_MAX = int(os.environ.get("UC_RECOMPUTE_MAP_MAX", "512"))
RECOMPUTE_INPUTS_MAX = int(os.environ.get("UC_RECOMPUTE_INPUTS_MAX", "4"))   # GPU: buffers a multi-reader value may read
_FREE = (Ops.RESHAPE, Ops.PERMUTE, Ops.EXPAND, Ops.SHRINK, Ops.FLIP, Ops.PAD, Ops.CAST, Ops.CONTIGUOUS, Ops.DETACH)


def _materialize_expensive_pointwise(targets: list[UOp], nodes: set[UOp], users_of: dict, mat_nodes: set[UOp],
                                     gpu: bool = False) -> None:
  """Fusing an elementwise value into its consumers is free only if it is computed once.  It is recomputed once per
  consumer, and inside a reduction once per reduction step of every output (a GEMM operand: once per output tile).
  In a whole training step (one @jit graph) the residual stream x + a1 + m1 + a2 + ... then costs every layer again
  in every later layer.  So: give an elementwise value its own buffer when its fused cost (ALU ops down to the
  nearest buffer, counting shared subexpressions each time they are recomputed) exceeds RECOMPUTE_MAX and it is
  read more than once or by a reduction.  Movement ops cost nothing.  UC_RECOMPUTE_MAX=0 turns this off."""
  if RECOMPUTE_MAX <= 0 and not gpu:
    return
  order: list[UOp] = []
  seen: set[UOp] = set()
  for t in targets:
    for u in t.toposort():
      if u in nodes and u not in seen:
        seen.add(u)
        order.append(u)
  def reaches_reduce(u: UOp) -> bool:   # through movement and elementwise ops, up to the first buffer
    # On a GPU only a reduction that reads u through a broadcast (a GEMM operand: re-read once per output tile)
    # multiplies its recomputation; a column or row sum of u itself reads each element once (or once per pass).
    stack, vis = [(x, False) for x in users_of.get(u, ())], set()
    while stack:
      x, bcast = stack.pop()
      if (x, bcast) in vis:
        continue
      vis.add((x, bcast))
      if x.op is Ops.REDUCE:
        if bcast or not gpu:
          return True
        continue
      if gpu and x.op is Ops.CAST and x.dtype in (dtypes.bf16, dtypes.f16) and x.src[0].dtype == dtypes.f32:
        continue      # a half cast feeding a GEMM is stored by _materialize_gemm_operands: the chain behind it runs once
      if x not in mat_nodes and (x.op in _FREE or x.op in ALU1_OPS or x.op in ALU2_OPS or x.op is Ops.WHERE):
        stack.extend((y, bcast or x.op is Ops.EXPAND) for y in users_of.get(x, ()))
    return False
  cost: dict[UOp, int] = {}
  biggest_in: dict[UOp, int] = {}       # largest buffer the fused value reads: a buffer bigger than that is a broadcast
  ins: dict[UOp, frozenset] = {}        # the buffers the fused value reads (GPU: re-reading them is the real cost)
  # GPU: the distinct ALU ops of the fused value.  One kernel computes a shared subexpression once, so its cost
  # there is the size of the DAG, not of the tree (the GELU backward reuses its pieces: tree 518, DAG ~60).
  dag: dict[UOp, frozenset] = {}
  numel = lambda u: math.prod(shape_of(u))
  for u in order:
    if gpu and u.op is Ops.REDUCE and u.arg[0] == "add":      # its operands come earlier in `order`: costs are known
      _materialize_gemm_operands(u, cost, mat_nodes)
    if u in mat_nodes or u.op is Ops.TENSOR or not u.src:
      cost[u], biggest_in[u] = 0, numel(u) if u.dtype is not None else 0
      ins[u] = frozenset((u,)) if (u in mat_nodes or u.op is Ops.TENSOR) else frozenset()
      dag[u] = frozenset()
      continue
    own = 1 if (u.op in ALU1_OPS or u.op in ALU2_OPS or u.op is Ops.WHERE) else 0
    c = own + sum(cost.get(s, 0) for s in u.src)
    big = max((biggest_in.get(s, 0) for s in u.src), default=0)
    reads = frozenset().union(*(ins.get(s, frozenset()) for s in u.src))
    if len(reads) > 64:
      reads = frozenset(list(reads)[:65])
    if gpu:
      ops = frozenset().union(*(dag.get(s, frozenset()) for s in u.src)) | (frozenset((u,)) if own else frozenset())
      if len(ops) > 2 * RECOMPUTE_MAP_MAX:      # bound the sets: past this it is "expensive" either way
        ops = frozenset(list(ops)[:2 * RECOMPUTE_MAP_MAX + 1])
      dag[u] = ops
    red = own and RECOMPUTE_MAX > 0 and c > RECOMPUTE_MAX and reaches_reduce(u)
    limit = max(RECOMPUTE_MAP_MAX, RECOMPUTE_MAX) if gpu else RECOMPUTE_MAX   # elementwise users only: cheap on a GPU
    cm = len(dag[u]) if gpu else c
    # GPU: a value read by several kernels that itself reads many buffers (the residual stream x + a1 + m1 + ...)
    # costs every reader all those reads again: store it
    wide = gpu and len(reads) > RECOMPUTE_INPUTS_MAX
    if (own and RECOMPUTE_MAX > 0 and numel(u) <= big
        and (red or ((cm > limit or wide) and len(set(users_of.get(u, ()))) > 1))):
      mat_nodes.add(u)
      c, big, reads = 0, numel(u), frozenset((u,))
      if gpu:
        dag[u] = frozenset()
    cost[u], biggest_in[u], ins[u] = c, big, reads


GEMM_OPERAND_OPS = int(os.environ.get("UC_GEMM_OPERAND_OPS", "2"))   # fused ALU ops a reused GEMM operand may cost
GEMM_OPERAND_REUSE = 256


def _store_narrowed_reduces(mat_nodes: set[UOp], target_set: set[UOp], users_of: dict) -> None:
  """A reduction whose only user rounds it to bf16/f16 (autocast's bf16(x @ W) accumulates in f32): store the
  rounded value instead.  Same values for every reader, half the bytes written and read, and the rounding runs in
  the reduction's epilogue instead of in each reader."""
  for r in [m for m in mat_nodes if m.op is Ops.REDUCE and m not in target_set]:
    us = users_of.get(r, [])
    if len(set(us)) == 1 and us[0].op is Ops.CAST and us[0].dtype in (dtypes.bf16, dtypes.f16) and r.dtype == dtypes.f32:
      mat_nodes.discard(r)
      mat_nodes.add(us[0])


def _reshape_strides(shape: tuple, strides: tuple, new: tuple) -> tuple | None:
  """Strides of `new` viewing (shape, strides) without a copy, or None: PyTorch's computeStride.  Dims can merge
  only where memory is contiguous across them (stride[i] == stride[i+1] * shape[i+1])."""
  if math.prod(shape) != math.prod(new):
    return None
  if not shape or not new:
    return tuple(1 for _ in new)
  out = [0] * len(new)
  view_d, base, t_numel, v_numel = len(new) - 1, strides[-1], 1, 1
  for td in range(len(shape) - 1, -1, -1):
    t_numel *= shape[td]
    if td == 0 or (shape[td - 1] != 1 and strides[td - 1] != t_numel * base):
      while view_d >= 0 and (v_numel < t_numel or new[view_d] == 1):
        out[view_d] = v_numel * base
        v_numel *= new[view_d]
        view_d -= 1
      if v_numel != t_numel:
        return None
      if td > 0:
        base, t_numel, v_numel = strides[td - 1], 1, 1
  return tuple(out) if view_d == -1 else None


def _unstrided_view(u: UOp) -> UOp | None:
  """The first RESHAPE, walking up from the buffer under u's movement ops, that no strides can express (it merges
  dims that are not adjacent in memory, like a head-split (B, H, T, D) read as (B*T, H*D)), else None.  Casts
  between halves and f32 keep the layout; PAD and FLIP end the walk."""
  chain = []
  while u.op in (Ops.RESHAPE, Ops.PERMUTE, Ops.SHRINK, Ops.EXPAND, Ops.CONTIGUOUS, Ops.DETACH) or (
      u.op is Ops.CAST and u.dtype == dtypes.f32 and u.src[0].dtype in (dtypes.bf16, dtypes.f16)):
    chain.append(u)
    u = u.src[0]
  shape = shape_of(u)
  strides = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
  for n in reversed(chain):
    if n.op is Ops.PERMUTE:
      shape, strides = tuple(shape[i] for i in n.arg), tuple(strides[i] for i in n.arg)
    elif n.op is Ops.SHRINK:
      shape = tuple(e - b for b, e in n.arg)
    elif n.op is Ops.EXPAND:
      strides = tuple(0 if s != t else st for s, t, st in zip(shape, n.arg, strides))
      shape = tuple(n.arg)
    elif n.op is Ops.RESHAPE:
      new = _reshape_strides(shape, strides, tuple(n.arg))
      if new is None:
        return n
      shape, strides = tuple(n.arg), new
  return None


def _materialize_gemm_operands(r: UOp, cost: dict[UOp, int], mat_nodes: set[UOp]) -> None:
  """A GEMM tile loads each element of A once per output tile along N (and B once per tile along M): an operand
  computed inline is recomputed N / 128 times.  GPT-2's lm_head recomputed the final layernorm 393 times.  Store a
  half operand that costs GEMM_OPERAND_OPS or more ALU ops, or is a cast to half (autocast's bf16 copy of an f32
  weight, computed once per step like torch.autocast's), and is reused GEMM_OPERAND_REUSE or more times, so the
  GEMM reads it straight into the tensor cores.  Only halves: f32 copies pushed GPT-2's f32 run past 80 GB."""
  x = r.src[0]
  while x.op in (Ops.RESHAPE, Ops.PERMUTE):
    x = x.src[0]
  if x.op is not Ops.MUL or GEMM_OPERAND_OPS <= 0:
    return
  def root(u: UOp) -> UOp:          # below the broadcast and legalize's f32 widening of a half value
    while True:
      if u.op in (Ops.RESHAPE, Ops.PERMUTE, Ops.EXPAND, Ops.SHRINK, Ops.FLIP, Ops.PAD, Ops.CONTIGUOUS, Ops.DETACH):
        u = u.src[0]
      elif u.op is Ops.CAST and u.dtype == dtypes.f32 and u.src[0].dtype in (dtypes.bf16, dtypes.f16):
        u = u.src[0]
      else:
        return u
  big = math.prod(shape_of(x))
  for side in x.src:
    v = _unstrided_view(side)
    if v is not None and v.dtype in (dtypes.bf16, dtypes.f16) and big // max(1, math.prod(shape_of(v))) >= GEMM_OPERAND_REUSE:
      mat_nodes.add(v)            # a contiguous copy (one pass) lets the GEMM read it with cp.async
      continue
    o = root(side)
    if o in mat_nodes or o.op is Ops.TENSOR or not o.src or o.dtype not in (dtypes.bf16, dtypes.f16):
      continue                     # f32 operands: a stored copy costs 4 bytes per element, and f32 GEMMs skip the tensor cores
    narrowed = o.op is Ops.CAST and o.src[0].dtype not in (dtypes.bf16, dtypes.f16)   # autocast's bf16(w): an f32 read
    if (cost.get(o, 0) >= GEMM_OPERAND_OPS or narrowed) and big // max(1, math.prod(shape_of(o))) >= GEMM_OPERAND_REUSE:
      mat_nodes.add(o)


def realize_uops(targets: list[UOp], device: str = "CPU:0") -> dict[UOp, Buffer]:
  """Compile and run a batch of Stage 1 tensor roots, returning realized Buffers."""
  if not targets:
    return {}
  verify_stage1(targets)
  legal = legalize_halves(targets)
  res = _realize(legal, device)
  return {t: res[l] for t, l in zip(targets, legal)}


def _realize(targets: list[UOp], device: str) -> dict[UOp, Buffer]:
  dev = normalize_device(device)
  gpu = dev.startswith("CUDA")
  target_set = set(targets)

  # Collect reachable nodes up to already-realized leaf Buffers
  nodes: set[UOp] = set()
  users_of: dict[UOp, list[UOp]] = {}
  buf_allocs: dict[UOp, BufferAlloc] = {}
  live_bufs: dict[int, object] = {}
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
      if b.device != dev:
        raise CompileError(f"tensor on {b.device} used in a computation on {dev}: move it with .to() first")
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
    if n in target_set or n.op in (Ops.CONTIGUOUS, Ops.SCATTER_ADD, Ops.ATTENTION):
      mat_nodes.add(n)
      if n.op is Ops.ATTENTION:          # the backward's row statistics are read per tile, not recomputed
        mat_nodes.update(x for x in n.src[3:] if x.op is Ops.REDUCE)
        if gpu:                          # q, k, v, dO: a computed operand (autocast's bf16(x @ W + b)) gets a buffer, so
          for x in n.src[:4]:            # the kernel streams it with cp.async; K and V are read by every query block
            while x.op in (Ops.RESHAPE, Ops.PERMUTE, Ops.SHRINK, Ops.EXPAND, Ops.CONTIGUOUS, Ops.DETACH):
              x = x.src[0]
            if x.op is not Ops.TENSOR and not _is_live_leaf(x) and x.src:
              mat_nodes.add(x)
    elif n.op is Ops.REDUCE and len(n.arg[1]) > 0 and _needs_mat_reduce(n):
      mat_nodes.add(n)

  _materialize_expensive_pointwise(targets, nodes, users_of, mat_nodes, gpu)
  _store_narrowed_reduces(mat_nodes, target_set, users_of)

  if gpu and os.environ.get("UC_OPT") != "0":
    for n in nodes:                         # placeholders: the rule only looks at loop structure
      if n in mat_nodes and n not in buf_allocs:
        buf_allocs[n] = BufferAlloc(-n._id - 1, max(1, math.prod(shape_of(n))), n.dtype, device=dev)
    tensors = {n for n in nodes if n.op is Ops.TENSOR}
    _inline_row_reduces(mat_nodes, target_set, users_of, buf_allocs, tensors)
    if ROW_LOCAL:       # attention's operands and statistics keep their buffers (read per tile by its kernels)
      attn_in = {x for n in mat_nodes if n.op is Ops.ATTENTION for x in n.src}
      attn_in |= {y for x in list(attn_in) for y in [_strip(x, (Ops.RESHAPE, Ops.PERMUTE, Ops.SHRINK, Ops.EXPAND, Ops.CONTIGUOUS, Ops.DETACH))]}
      while _unstore_row_locals(mat_nodes, target_set, users_of, buf_allocs, tensors, attn_in):
        _inline_row_reduces(mat_nodes, target_set, users_of, buf_allocs, tensors)
  row_hosts: dict[UOp, list[UOp]] = {}
  if gpu and ROW_SIDE and os.environ.get("UC_OPT") != "0":
    # softmax statistics keep their one-pass kernel (RowStatsPlan); attention reads its statistics per tile
    keep = {n for pair in _row_stats_pairs(sorted(mat_nodes, key=lambda u: u._id)).items() for n in (pair[0], pair[1][0])}
    keep |= {x for n in mat_nodes if n.op is Ops.ATTENTION for x in n.src}
    row_hosts = _row_side_reduces(mat_nodes, users_of, buf_allocs, {n for n in nodes if n.op is Ops.TENSOR}, keep)
  row_host_of = {r: h for h, rs in row_hosts.items() for r in rs}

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

  if row_host_of:
    mat_order = _order_after_hosts(mat_order, mat_nodes, row_host_of)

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

  # GPU: a column sum and a stored copy of the same unstored value share one kernel (see _column_sum_pairs)
  pairs = (_column_sum_pairs(mat_order, mat_nodes, users_of)
           if gpu and os.environ.get("UC_OPT") != "0" and os.environ.get("UC_COLSUM_STORE", "1") != "0" else {})
  pairs = {s: m for s, m in pairs.items() if not {s, m} & (set(row_hosts) | set(row_host_of))}
  partner = {**pairs, **{m: s for s, m in pairs.items()}}
  done: set[UOp] = set()
  # Fused dQ uses unordered floating-point reductions across key blocks. The
  # separate dQ kernel owns a query tile and visits keys in a fixed order.
  fused_bwd = os.environ.get("UC_ATTN_FUSED_BWD", "1") != "0" and os.environ.get("UC_DETERMINISTIC") != "1"
  attn_pairs = _attention_bwd_pairs(mat_order) if gpu and fused_bwd else {}
  stats_pairs = _row_stats_pairs(mat_order) if gpu and os.environ.get("UC_ROW_STATS", "1") != "0" else {}

  # Build kernels for each non-empty materialized node
  schedule: list[ScheduleItem] = []
  pos = {n: i for i, n in enumerate(mat_order)}
  special = lambda n: (n in done or n in partner or n in attn_pairs or n in stats_pairs or n in row_hosts or
                       n in row_host_of or n.op in (Ops.SCATTER_ADD, Ops.ATTENTION) or math.prod(shape_of(n)) == 0)
  for ki, m in enumerate(mat_order):
    shape = shape_of(m)
    if math.prod(shape) == 0 or m in done or m in row_host_of:    # absorbed: its host's kernel writes it
      continue
    if m in row_hosts:                     # a row kernel that also stores the row statistics it computes
      schedule.append(_row_side_item(ki, m, row_hosts[m], buf_allocs, mat_nodes, nodes))
      continue
    if m in partner:                       # the first of a pair: build the sum, with the copy as its side store
      s_node = m if m in pairs else partner[m]
      c_node = pairs[s_node]
      done.update((s_node, c_node))
      schedule.append(_column_sum_with_store(ki, s_node, c_node, buf_allocs, mat_nodes, nodes))
      continue
    out_alloc = buf_allocs[m]
    other_mats = (mat_nodes - {m}) | {n for n in nodes if n.op is Ops.TENSOR}
    if m in attn_pairs:                    # dq and [dK | dV] of one attention: one fused kernel writes both
      item = _fused_attention_bwd(ki, m, attn_pairs[m], buf_allocs, mat_nodes, nodes)
      if item is not None:
        done.add(attn_pairs[m])
        schedule.append(item)
        continue
    if m in stats_pairs and stats_pairs[m][0] not in done:   # softmax's max and sum: one pass (RowStatsPlan)
      item = _row_stats_item(ki, m, *stats_pairs[m], buf_allocs, mat_nodes, nodes)
      if item is not None:
        done.add(stats_pairs[m][0])
        schedule.append(item)
        continue
    if m.op is Ops.SCATTER_ADD:
      k = build_scatter_add_kernel(f"s2_sa_{ki}", m, out_alloc, buf_allocs, other_mats)
    elif m.op is Ops.ATTENTION:
      k = build_attention_kernel(f"s2_attn_{ki}", m, out_alloc, buf_allocs, other_mats)
    else:
      group = ([m] if not (gpu and MAP_GROUP and os.environ.get("UC_OPT") != "0" and m.op is not Ops.CONTIGUOUS)
               else _map_group(ki, m, mat_order, pos, mat_nodes, lambda n: special(n) or n.op is Ops.CONTIGUOUS))
      if len(group) > 1:                   # one map kernel, one store per member (see _map_group)
        ctx = _KernelCtx(buf_allocs=buf_allocs)
        out_ranges = tuple(ctx.new_range(d) for d in shape)
        inner = (mat_nodes - set(group)) | {n for n in nodes if n.op is Ops.TENSOR}
        vals = [_lower_expr(g, out_ranges, ctx, inner) for g in group]
        if not ctx.reduces:
          flat_out = _flat_index(out_ranges, shape)
          allocs = [buf_allocs[g] for g in group]
          k = _build_kernel(f"s2_k_{ki}", out_ranges, vals + [flat_out], ctx,
                            lambda: [StoreStmt(a, flat_out, v) for a, v in zip(allocs, vals)], extra_params=allocs)
          done.update(group[1:])
          ids = {a.id for a in allocs}
          # members are inlined into each other: the kernel never reads a buffer it writes (that would race)
          assert not any(u.op is Ops.LOAD and u.src[0].op is Ops.PARAM and u.src[0].arg[0] in ids
                         for u in {x for v in vals for x in v.toposort()}), f"map group {ki} reads its own output"
          schedule.append(ScheduleItem(m, k, out_alloc, [p for p in k.params if p.id not in ids],
                                       [(g, a) for g, a in zip(group[1:], allocs[1:])]))
          continue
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

  if gpu and os.getenv("UC_VOCAB_FUSE") == "1":
    _pair_vocab_grad(schedule)

  # Stage 2 Memory Planner: pool offsets for intermediates + Stage 2 verifier
  offsets, lifespans, arena_size = _plan_arena(schedule, intermediate_ids)
  if offsets:
    # Patch byte_offset onto every pooled BufferAlloc
    patched: dict[int, BufferAlloc] = {}
    for item in schedule:
      for oa in item.outs():
        if oa.id in offsets:
          patched[oa.id] = replace(oa, byte_offset=offsets[oa.id])
      item.out_alloc = patched.get(item.out_alloc.id, item.out_alloc)
      item.extra = [(nd, patched.get(a.id, a)) for nd, a in item.extra]
    for item in schedule:
      item.input_allocs = [patched.get(p.id, p) for p in item.input_allocs]
      item.kernel = replace(item.kernel, params=[patched.get(p.id, p) for p in item.kernel.params],
                            side=tuple((patched.get(a.id, a), i, v, r) for a, i, v, r in item.kernel.side),
                            row_side=tuple((patched.get(a.id, a), i, v) for a, i, v in item.kernel.row_side))

  verify_stage2(schedule, live_input_ids, lifespans)

  # Allocate the pooled arena for intermediates & fresh Buffers for targets (uninitialized: kernels overwrite them)
  be = backend_for(dev)
  arena = be.alloc(arena_size, np.uint8, dev) if arena_size > 0 else None
  for item in schedule:
    for nd, oa in [(item.node, item.out_alloc)] + item.extra:
      st_dt = np_storage_dtype(oa.dtype)
      if oa.id in intermediate_ids:
        live_bufs[oa.id] = be.view(arena, st_dt, oa.size, oa.byte_offset)
      else:
        live_bufs[oa.id] = be.alloc(oa.size, st_dt, dev)
        target_bufs[nd] = Buffer(oa, live_bufs[oa.id], dev)

  # Compile and launch in topological order
  if os.environ.get("UC_BACKEND") == "interp" and not gpu:
    for item in schedule:
      _launch_kernel(item.kernel, live_bufs, "interp")
  else:
    compiled_kernels = []
    for item in schedule:
      ck = be.compile_kernel(item.kernel, dev)
      compiled_kernels.append(ck)
      be.exec_kernel(ck, live_bufs)
    if _JIT_CAPTURE is not None:
      outs = [oa for item in schedule for oa in item.outs()]
      _JIT_CAPTURE.append(CapturedSchedule(
        compiled_kernels=compiled_kernels,
        arena_size=arena_size,
        intermediate_specs=[(o.id, o.size, np_storage_dtype(o.dtype), o.byte_offset) for o in outs if o.id in intermediate_ids],
        output_specs=[(o.id, o.size, np_storage_dtype(o.dtype)) for o in outs if o.id not in intermediate_ids],
        input_bufs={ia.id: _LIVE_BUFS[ia.id] for item in schedule for ia in item.input_allocs
                    if ia.id in live_input_ids and ia.id in _LIVE_BUFS},
        device=dev,
      ))

  for t in targets:
    if _is_live_leaf(t):
      result[t] = _LIVE_BUFS[t.arg[1]]
    else:
      result[t] = target_bufs[t]
  return result
