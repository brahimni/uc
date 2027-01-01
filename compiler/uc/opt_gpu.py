"""Weeks 8-9: map one Kernel onto the GPU's axes.  Kernel in, GpuProgram (one or more launches) out.

The IR is week 7's: binding a range to hardware is giving it another ExecScope.  BLOCK_X ranges become blockIdx.x,
THREAD_X ranges are shared out among the threads of a block, and a reduction over a THREAD_X range is finished by
the block together.  Everything maps to gridDim.x, because y and z stop at 65535 (test_big_grid).

  map        one thread per output element; reductions run serially inside the thread
  row        one block per row (the output ranges the reductions vary with): its threads share each reduction, then
             share the row's elements.  sum(axis=-1), softmax, layernorm
  two_stage  a full reduction: every block reduces a chunk, then one block reduces the partial results
  gemm       a contraction sum_k a(b,m,k) * b(b,n,k): tiles staged through shared memory, register tiles per thread.
             On bf16/f16 inputs the inner tile is a tensor-core instruction (week 9).  a and b are index expressions,
             so implicit-GEMM convolutions, padding and permutes need nothing special.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import functools
import itertools
import math
import os
import random
from uc.dtype import DType, dtypes
from uc.errors import CompileError
from uc.ir import BufferAlloc, ExecScope
from uc.legalize import HALVES
from uc.linearize import ComputeStmt, IfStmt, Kernel, LoadStmt, LoopStmt, ScatterAddStmt, StoreStmt
from uc.parse import shape_of
from uc.rangeify import _RED_INIT, _KernelCtx, _ReduceInfo, _build_kernel, _flat_index, _lower_expr, _unravel_index, free_ranges
from uc.symbolic import _flatten_add, exec_alu, simplify
from uc.uop import ALU1_OPS, ALU2_OPS, Ops, UOp
from uc.verify import _verify_stmts

BLOCK = 256                 # threads per block when there is enough work
TWO_STAGE_MIN = 8192        # below this one block does the whole reduction
_ids = itertools.count(1_000_000)
_tmp_ids = itertools.count(1)


@dataclass(frozen=True)
class GemmPlan:
  """C[b,m,n] = epilogue(sum_k a(b,m,k) * b(b,n,k)), in tiles of MT x NT outputs and KT of K per step."""
  B: int; M: int; N: int; K: int
  vb: UOp; vm: UOp; vn: UOp; vk: UOp          # the RANGEs the expressions below are written in
  a: UOp; b: UOp                              # f32, or raw bf16/f16 when `half` is set
  a_fast_k: bool; b_fast_k: bool              # which tile axis is contiguous in memory: load along it (coalescing)
  half: DType | None                          # tensor cores on this type; None = f32 on the ordinary cores
  MT: int; NT: int; KT: int
  acc: UOp; alloc: BufferAlloc; idx: UOp; val: UOp
  # both operands read straight from half buffers, buf[c0 + cb*vb + cx*vx + ck*vk]: (param id, c0, cb, cx, ck) each.
  # The renderer then copies tiles with cp.async, 16 bytes at a time, two stages deep.
  direct: tuple | None = None
  # Hopper (sm_90a): TMA copies + wgmma, warp-specialized and persistent; `stages` deep.  m_fast: the output is
  # contiguous along m (the epilogue walks m with consecutive threads).  Needs `direct`.
  tma: bool = False
  stages: int = 0
  m_fast: bool = False
  store_tma: bool = False       # half output at c0 + cb*vb + cm*vm + vn: rounded in registers, written by TMA stores
  splits: int = 1               # split-K: work unit (tile, vs) sums k-steps [vs*nk/splits, (vs+1)*nk/splits)
  vs: UOp | None = None
  pingpong: bool = False        # consumer warpgroups take whole 64 x NT tiles in turn: one's epilogue overlaps the
                                # other's mainloop (cooperative: both share each 128 x NT tile, 64 rows each)
  f32_terms: int = 1            # an f32 GEMM as bf16 terms (_gemm_f32_split): K counts them, the work does not
  promote: bool = False         # TMA: two-level accumulation, each k-tile's MMAs summed into registers by FADDs
  # TMA: pairs of blocks (a cluster of 2) take pairs of tiles that share one operand's tile -- "b": tiles (m0, n0)
  # and (m0 + MT, n0); "a": (m0, n0) and (m0, n0 + NT) -- and each copies half of it into both blocks' shared memory
  # (TMA multicast): that operand crosses from L2 once per pair
  cluster: int = 1
  share: str = ""

  @property
  def flops(self) -> int: return 2 * self.B * self.M * self.N * self.K // self.f32_terms


@dataclass(frozen=True)
class RowStatsPlan:
  """Softmax statistics of rows of a half buffer x (R rows of C, contiguous): m = max_k x[r, k] and
  s = sum_k exp2((x[r, k] - m) * c), in one pass -- the online softmax: a running (max, sum) pair, the sum rescaled
  by exp2((m_old - m_new) * c) when the max grows.  The max-then-sum pair of two row kernels read the row twice;
  GPT-2's loss reads 16384 x 50304 logits.  One block of 256 threads per row, 16-byte loads."""
  R: int
  C: int
  x: int                       # buffer ids
  m: int
  s: int
  c: float                     # log2(e) for exp
  half: str                    # "bf16" | "f16"
  gradient: _Nest | None = None

  @property
  def flops(self) -> int:
    return 4 * self.R * self.C


@dataclass(frozen=True)
class AttentionPlan:
  """One block per 64 queries (or, for dkv, 64 keys) of one head; the other side streams through shared memory.

  mode  fwd  O = softmax(Q K^T / sqrt(D)) V                         online softmax (FlashAttention)
        lse  L = logsumexp(Q K^T / sqrt(D)) per query row, in f32   the statistic the backward pass needs
        fwdlse  [O | L] in f32, (B, H, T, E + 1): both from one pass  training: no second pass for L
        dq   dQ = dS K / sqrt(D)                                    FlashAttention-2 backward, query-major
        dkv  [dK | dV], packed along the last axis:                 FlashAttention-2 backward, key-major
             dV = P^T dO,  dK = dS^T Q / sqrt(D)
  with P = exp(S - L) recomputed from L, dP = dO V^T and dS = P * (dP - delta), delta = rowsum(dO * O)."""
  G: int; T: int; S: int; D: int; E: int      # heads * batch, queries, keys, key width, value width
  vg: UOp; vt: UOp; vs: UOp; vd: UOp; ve: UOp
  q: UOp; k: UOp; v: UOp
  causal: bool
  half: DType
  acc: UOp; alloc: BufferAlloc; idx: UOp; val: UOp
  TQ: int = 64; KT: int = 32
  R: int = 1                                  # pipelined forward: 16-row query tiles per warp (K, V fragments reused R times)
  mode: str = "fwd"
  do: UOp | None = None                       # dO(vg, vt, ve), lse(vg, vt), delta(vg, vt): the backward modes' inputs
  lse: UOp | None = None
  delta: UOp | None = None
  idx2: UOp | None = None                     # dkv: where dV goes (idx is where dK goes)
  # q, k, v read straight from half buffers, buf[base(vg) + row_stride*row + col]: (param id, base, row_stride)
  # each, or None.  The renderer then streams K/V tiles with cp.async, two stages deep.
  direct: tuple | None = None
  # dkv fused with dq (schedule._fused_attention_bwd): dq's buffer and expression store(vg, vt, vd); the program adds
  # dS K into dq_acc (f32, zeroed first) with atomics, then a map stores dq from it.  dq_acc is set when mapping.
  dq_out: tuple | None = None                 # (BufferAlloc, idx(vg, vt, vd), val(acc))
  dq_acc: BufferAlloc | None = None
  wgmma: bool = False                         # sm_90 forward: renderer_cuda._attention_wgmma (TQ = 64 per warpgroup)
  # sm_90 fused dq: each warp stages its 16 x D dq slab in shared memory in accumulator order and adds it into dq_acc
  # with one bulk reduce (cp.reduce.async.bulk); dq_acc is then laid out in that order (attention_dq_bulk_index)
  dq_bulk: bool = False
  # sm_90 forward, warp-specialized (renderer_cuda._attention_ws): a producer warpgroup copies Q once and K, V tiles
  # with TMA into `stages` buffers; TQ / 64 consumer warpgroups share them.  tcoords: per tensor map (q, k, v), what
  # each dimension's coordinate is -- ("d",) the column, ("t",) the row, ("g",) vg, ("h", H) vg % H, ("b", H) vg / H
  ws: bool = False
  stages: int = 0
  tcoords: tuple = ()
  overlap: bool = False                       # ws: FlashAttention-3's intra-warpgroup overlap (S_j beside P_(j-1) V)
  # (c0, cg) when the output goes to rows alloc[c0 + cg vg + W row + col] one after another: fwdlse's f32 [O | L]
  # (W = E + 1, row vt, col ve or E; the ws forward) or dkv's [dK | dV], f32 or cast to the buffer's half type (W =
  # D + E, row vs, col vd or D + ve; the mma backward).  A block's rows are then one contiguous run, staged in shared
  # memory and written by one bulk copy.
  rows_out: tuple | None = None

  @property
  def flops(self) -> int:     # one T x S x width product per matmul: QK^T, PV, dO V^T, dS K, P^T dO, dS^T Q
    w = {"fwd": self.D + self.E, "fwdlse": self.D + self.E, "lse": self.D, "dq": 2 * self.D + self.E,
         "dkv": 2 * (self.D + self.E) + (self.D if self.dq_out else 0)}[self.mode]
    return 2 * self.G * self.T * self.S * w // (2 if self.causal else 1)


@dataclass(frozen=True)
class TensorMap:
  """A TMA descriptor over a half buffer, encoded at launch from the buffer's address: dims innermost first, in
  elements; strides (one per outer dim) in bytes; box: the tile one copy moves; swizzle 3 = 128-byte swizzle."""
  param: int
  offset: int
  dims: tuple
  strides: tuple
  box: tuple
  swizzle: int = 3


@dataclass(frozen=True)
class Launch:
  kernel: Kernel
  grid: int
  block: int
  smem: int = 0                 # dynamic shared memory, bytes
  tmaps: tuple = ()             # TensorMaps, passed after the buffers
  cluster: int = 1              # blocks per thread block cluster (the Hopper GEMM's pairs: GemmPlan.cluster)


@dataclass(frozen=True)
class GpuProgram:
  launches: list[Launch]
  temps: list[BufferAlloc]
  kind: str = ""                     # which mapping produced it (map, row, two_stage, gemm, attention): for profiles


@dataclass(frozen=True)
class _Nest:
  """A kernel as one expression: for outs (if cond): alloc[idx] = val   (or += when scatter)."""
  outs: tuple[UOp, ...]
  alloc: BufferAlloc
  idx: UOp
  val: UOp
  cond: UOp | None = None
  scatter: bool = False
  side: tuple = ()               # stores inside the nest's one reduction: (alloc, idx, val, cond or None), see Kernel.side
  more: tuple = ()               # more stores beside the first, same loops and cond: (alloc, idx, val) (schedule._map_group)


def _nest(k: Kernel) -> _Nest:
  outs, cond, body = [], None, k.body
  while True:
    stores = [st for st in body if isinstance(st, (StoreStmt, ScatterAddStmt))]
    if stores:
      st = stores[0]
      side = tuple((a, i, v, None) for a, i, v, _ in k.side)
      if len(stores) > 1 and (any(isinstance(x, ScatterAddStmt) for x in stores) or side):
        raise CompileError(f"kernel {k.name}: several stores are mapped only as plain maps")
      more = tuple((x.alloc, x.idx, x.val) for x in stores[1:])
      return _Nest(tuple(outs), st.alloc, st.idx, st.val, cond, isinstance(st, ScatterAddStmt), side, more)
    inner = next((st for st in body if isinstance(st, (LoopStmt, IfStmt))), None)
    if inner is None:
      raise CompileError(f"kernel {k.name} has no store to map onto the GPU")
    if isinstance(inner, LoopStmt):
      outs.append(inner.range_uop)
    else:
      cond = inner.cond
    body = inner.body


# ---------------------------------------------------------------------------
# Expression helpers
# ---------------------------------------------------------------------------
def _c(v: int) -> UOp: return UOp.const(dtypes.i32, v)
def _add(a: UOp, b: UOp) -> UOp: return UOp(Ops.ADD, dtypes.i32, (a, b))
def _mul(a: UOp, c: int) -> UOp: return UOp(Ops.MUL, dtypes.i32, (a, _c(c)))
def _range(bound: int, scope: ExecScope) -> UOp: return UOp(Ops.RANGE, dtypes.i32, (), (bound, next(_ids), scope))
def _bound(ranges) -> int: return math.prod(r.arg[0] for r in ranges)
def _unravel(ranges, flat: UOp) -> dict[UOp, UOp]: return dict(zip(ranges, _unravel_index(flat, tuple(r.arg[0] for r in ranges))))
def _threads(n: int) -> int: return min(BLOCK, (max(n, 1) + 31) // 32 * 32)


def _nodes(roots, op: Ops) -> list[UOp]:
  return sorted({n for r in roots for n in r.toposort() if n.op is op}, key=lambda u: u._id)


def _subst(root: UOp, new: dict[UOp, UOp], acc_ranges: dict[UOp, tuple[UOp, ...]] | None = None) -> UOp:
  """Replace nodes of `root`, giving ACCs in `acc_ranges` new reduction ranges, then simplify the index math."""
  out = dict(new)
  for n in root.toposort():
    if n in out:
      continue
    src = tuple(out[s] for s in n.src)
    if n.op is Ops.ACC and acc_ranges and n in acc_ranges:
      src = (src[0], *acc_ranges[n])
    out[n] = n if all(a is b for a, b in zip(src, n.src)) and len(src) == len(n.src) else UOp(n.op, n.dtype, src, n.arg)
  return simplify(out[root])


def _build(name: str, params: list[BufferAlloc], outs: list[UOp], n: _Nest, row_side: tuple = ()) -> Kernel:
  """row_side: (alloc, idx, val) stored after the loops inside outs[0] (a `row` kernel's block: once per row)."""
  roots = ([n.val, n.idx] + [x for _, i, v in n.more for x in (v, i)] + ([n.cond] if n.cond is not None else [])
           + [x for _, i, v in row_side for x in (v, i)])
  side_roots = [x for (_, i, v, c) in n.side for x in (i, v) + ((c,) if c is not None else ())]
  used = ({p.arg[0] for p in _nodes(roots + side_roots, Ops.PARAM)} | {n.alloc.id} | {a.id for a, *_ in n.side}
          | {a.id for a, *_ in n.more} | {a.id for a, *_ in row_side})
  ctx = _KernelCtx(buf_allocs={})
  for a in params:
    if a.id in used:
      ctx.param_for(a)
  accs = _nodes(roots, Ops.ACC)
  if n.side and len(accs) != 1:
    raise CompileError(f"kernel {name}: side stores need exactly one reduction, got {len(accs)}")
  for acc in accs:
    ctx.reduces.append(_ReduceInfo(acc, acc.arg[0], UOp.const(acc.dtype, _RED_INIT[(acc.arg[0], acc.dtype)]), acc.src[1:],
                                   acc.src[0], n.side))
  stores = [(ScatterAddStmt if n.scatter else StoreStmt)(n.alloc, n.idx, n.val)] + [StoreStmt(a, i, v) for a, i, v in n.more]
  tails = {0: lambda: [StoreStmt(a, i, v) for a, i, v in row_side]} if row_side else None
  return _build_kernel(name, tuple(outs), roots, ctx, lambda: stores if n.cond is None else [IfStmt(n.cond, stores)],
                       level_tails=tails)


def _linear_coef(idx: UOp, r: UOp) -> int | None:
  """c if idx == c*r + (terms without r), else None."""
  c = 0
  for t in _flatten_add(idx):
    if t is r:
      c += 1
    elif t.op is Ops.MUL and t.src[0] is r and t.src[1].op is Ops.CONST:
      c += t.src[1].arg
    elif r in free_ranges(t):
      return None
  return c


def _reads_contiguously(e: UOp, r: UOp) -> bool:
  return any(_linear_coef(ld.src[1], r) == 1 for ld in _nodes([e], Ops.LOAD))


def _eval_index(u: UOp, env: dict[UOp, int], memo: dict) -> int | None:
  """An integer index expression at one point; None if it reads memory (a gather) or uses an unknown op."""
  if u in memo:
    return memo[u]
  if u.op is Ops.CONST:
    v = u.arg
  elif u.op is Ops.RANGE:
    v = env.get(u, 0)
  elif u.op in (ALU1_OPS | ALU2_OPS) or u.op is Ops.WHERE:
    args = [_eval_index(s, env, memo) for s in u.src]
    if any(a is None for a in args):
      return None
    v = exec_alu(u.op, u.dtype, tuple(args))
  else:
    return None
  memo[u] = v
  return v


def _mostly_contiguous(e: UOp, r: UOp, samples: int = 32) -> bool:
  """When range r steps by 1, does some load of e step by exactly 1 element, at 3 in 4 random points?  Catches
  layouts _linear_coef cannot: a head-split view (o // 64 * 65536 + o % 64, contiguous in runs of 64) and a
  concatenation (one clamped load per piece; at any point the live piece steps by 1)."""
  rng, bound = random.Random(0), r.arg[0]
  loads = [ld.src[1] for ld in _nodes([e], Ops.LOAD)]
  rs = sorted({x for idx in loads for x in idx.toposort() if x.op is Ops.RANGE}, key=lambda u: u._id)
  if bound < 2 or r not in rs:
    return False
  hits = 0
  for _ in range(samples):
    env = {x: rng.randrange(x.arg[0]) for x in rs}
    env[r] = rng.randrange(bound - 1)
    for idx in loads:
      a, b = _eval_index(idx, env, {}), _eval_index(idx, {**env, r: env[r] + 1}, {})
      if a is not None and b is not None and b - a == 1:
        hits += 1
        break
  return hits * 4 >= samples * 3


def _contiguous_loads(e: UOp, r: UOp, samples: int = 16, among: UOp | None = None) -> int:
  """Over random points, how many (point, load) pairs step by exactly 1 element when range r does.  Counted per
  point, so a concatenation (one live piece per point) scores one per point, like a plain load.  With `among`,
  only loads whose index varies with that range count."""
  rng, bound = random.Random(0), r.arg[0]
  loads = [ld.src[1] for ld in _nodes([e], Ops.LOAD)]
  if among is not None:
    loads = [i for i in loads if among in free_ranges(i)]
  rs = sorted({x for idx in loads for x in idx.toposort() if x.op is Ops.RANGE}, key=lambda u: u._id)
  if bound < 2 or r not in rs:
    return 0
  hits = 0
  for _ in range(samples):
    env = {x: rng.randrange(x.arg[0]) for x in rs}
    env[r] = rng.randrange(bound - 1)
    for idx in loads:
      a, b = _eval_index(idx, env, {}), _eval_index(idx, {**env, r: env[r] + 1}, {})
      hits += a is not None and b is not None and b - a == 1
  return hits


def expr_stmts(roots: list[UOp], params: list[BufferAlloc]) -> list:
  """Loads and computes, in dependency order, that evaluate `roots`."""
  allocs = {a.id: a for a in params}
  out, seen = [], set()
  for root in roots:
    for n in root.toposort():
      if n in seen or n.op in (Ops.CONST, Ops.RANGE, Ops.PARAM, Ops.ACC):
        continue
      seen.add(n)
      out.append(LoadStmt(n, allocs[n.src[0].arg[0]], n.src[1]) if n.op is Ops.LOAD else ComputeStmt(n))
  return out


# ---------------------------------------------------------------------------
# Mappings
# ---------------------------------------------------------------------------
MAP_UNROLL = int(os.environ.get("UC_MAP_UNROLL", "4"))
MAP_UNROLL_MIN = 1 << 20         # elements: below this a map is launch-bound, and fewer blocks would idle SMs


MAP_VEC = os.environ.get("UC_MAP_VEC", "1") != "0"


def vec_rest(idx: UOp, rv: UOp, V: int) -> UOp | None:
  """idx == rest + rv with rest a multiple of V (every other term a multiple of V): rest.  Then V consecutive lanes
  read or write one aligned V-element vector (allocations and arena offsets are 64-byte aligned).  Else None."""
  rest, seen = [], 0
  for t in _flatten_add(simplify(idx)):
    if t is rv:
      seen += 1
    elif rv in free_ranges(t):
      return None
    elif t.op is Ops.CONST:
      if int(t.arg) % V:
        return None
      rest.append(t)
    elif t.op is Ops.MUL and t.src[1].op is Ops.CONST and int(t.src[1].arg) % V == 0:
      rest.append(t)
    else:
      return None
  return simplify(functools.reduce(_add, rest, _c(0))) if seen == 1 else None


def _map_vec(k: Kernel, n: _Nest, block: int) -> GpuProgram | None:
  """`map` with each thread on V consecutive elements of the innermost output axis (16 bytes of the output: 8
  halves or 4 floats), which the renderer reads and writes as vectors: torch's elementwise kernels move 16 bytes a
  thread, uc's moved 2 (GPT-2's GELU ran at 1.3 TB/s).  Only when the store is such a vector; loads that are
  not stay scalar.  Threads then map over the outputs / V as in `map`."""
  V = 16 // n.alloc.dtype.itemsize if n.alloc.dtype.itemsize in (2, 4) else 0
  if not (MAP_VEC and V and n.outs and n.cond is None and not n.scatter and n.outs[-1].arg[0] % V == 0):
    return None
  accs = _nodes([n.val], Ops.ACC)
  if accs and (len(accs) > 1 or len(accs[0].src) != 2 or _nodes([accs[0].src[0]], Ops.ACC)):
    return None   # a reduction per element: only one serial loop, which the renderer runs outside the lanes
  total = _bound(n.outs) // V
  if total < 2048 or total % block:
    return None
  rl, rv = n.outs[-1], _range(V, ExecScope.SIMD)
  rh = _range(rl.arg[0] // V, ExecScope.SERIAL)
  probe = {rl: _add(_mul(rh, V), rv)}
  if any(vec_rest(_subst(i, probe), rv, V) is None for i in (n.idx, *(i for _, i, _ in n.more))) or \
     any(a.dtype.itemsize != n.alloc.dtype.itemsize for a, _, _ in n.more):
    return None
  u = MAP_UNROLL if MAP_UNROLL > 1 and total * V >= MAP_UNROLL_MIN and total % (block * MAP_UNROLL) == 0 else 1
  grid = total // (block * u)
  rb, rt, ru = _range(grid, ExecScope.BLOCK_X), _range(block, ExecScope.THREAD_X), _range(u, ExecScope.UNROLL)
  flat = simplify(_add(_add(_mul(rb, block * u), _mul(ru, block)), rt))
  m = _unravel(n.outs[:-1] + (rh,), flat)
  m = {**{r: m[r] for r in n.outs[:-1]}, rl: _add(_mul(m[rh], V), rv)}
  side = tuple((a, _subst(i, m), _subst(v, m), _subst(c, m) if c is not None else None) for a, i, v, c in n.side)
  mapped = _Nest((), n.alloc, _subst(n.idx, m), _subst(n.val, m), None, False, side, _more(n, m))
  return GpuProgram([Launch(_build(k.name, k.params, [rb, rt, ru, rv], mapped), grid, block)], [])


def _map(k: Kernel, n: _Nest, block: int = BLOCK) -> GpuProgram:
  total = _bound(n.outs)
  block = min(block, _threads(total))
  if (vec := _map_vec(k, n, block)) is not None:
    return vec
  u = MAP_UNROLL if MAP_UNROLL > 1 and total >= MAP_UNROLL_MIN and total % (block * MAP_UNROLL) == 0 else 1
  if u > 1:
    # Each thread handles u elements block-strided apart: every load stays coalesced, and u of them are in flight
    # per thread instead of one (2-byte elements, one per thread, reached ~1.3 TB/s of the H100's ~3).
    grid = total // (block * u)
    rb, rt, rv = _range(grid, ExecScope.BLOCK_X), _range(block, ExecScope.THREAD_X), _range(u, ExecScope.UNROLL)
    flat = simplify(_add(_add(_mul(rb, block * u), _mul(rv, block)), rt))
    m = _unravel(n.outs, flat)
    side = tuple((a, _subst(i, m), _subst(v, m), _subst(c, m) if c is not None else None) for a, i, v, c in n.side)
    mapped = _Nest((), n.alloc, _subst(n.idx, m), _subst(n.val, m), _subst(n.cond, m) if n.cond is not None else None,
                   n.scatter, side, _more(n, m))
    return GpuProgram([Launch(_build(k.name, k.params, [rb, rt, rv], mapped), grid, block)], [])
  grid = -(-total // block)
  rb, rt = _range(grid, ExecScope.BLOCK_X), _range(block, ExecScope.THREAD_X)
  flat, cond = _add(_mul(rb, block), rt), n.cond
  if grid * block != total:      # the last block is partly empty: clamp what those threads read, drop what they write
    inside = UOp(Ops.CMPLT, dtypes.bool, (flat, _c(total)))
    cond = inside if cond is None else UOp(Ops.AND, dtypes.bool, (inside, cond))
    flat = UOp(Ops.MIN, dtypes.i32, (flat, _c(total - 1)))
  m = _unravel(n.outs, simplify(flat))
  side = tuple((a, _subst(i, m), _subst(v, m), _and(_subst(c, m) if c is not None else None, cond)) for a, i, v, c in n.side)
  mapped = _Nest((), n.alloc, _subst(n.idx, m), _subst(n.val, m), _subst(cond, m) if cond is not None else None, n.scatter,
                 side, _more(n, m))
  return GpuProgram([Launch(_build(k.name, k.params, [rb, rt], mapped), grid, block)], [])


def _more(n: _Nest, m: dict) -> tuple:
  return tuple((a, _subst(i, m), _subst(v, m)) for a, i, v in n.more)


def _and(a: UOp | None, b: UOp | None) -> UOp | None:
  return b if a is None else a if b is None else UOp(Ops.AND, dtypes.bool, (a, b))


def _side_map(k: Kernel) -> GpuProgram:
  """A kernel's side store (Kernel.side) as a map of its own: one thread per element of the stored value."""
  launches = []
  for alloc, idx, val, ranges in k.side:
    launches += _map(k, _Nest(tuple(ranges), alloc, idx, val)).launches
  return GpuProgram(launches, [])


DET_SCALE = 2 ** 40         # UC_DETERMINISTIC fixed point: |partial sums| < 2^23, resolution 2^-40


def _scatter(k: Kernel, n: _Nest) -> GpuProgram:
  """Zero the output, then one thread per source element adds it in with an atomic.  Float atomics commit in
  whatever order the hardware picks, so f32 sums differ in the last bits from run to run (the embedding gradient).
  UC_DETERMINISTIC=1: add round-toward-zero(v * 2^40) as int64 into a temporary instead; integer addition is
  associative, so the result is bit-identical every run and is rounded to f32 once, at the end."""
  rz = _range(n.alloc.size, ExecScope.SERIAL)
  if os.environ.get("UC_DETERMINISTIC") != "1" or n.val.dtype != dtypes.f32:
    zero = _Nest((rz,), n.alloc, rz, UOp.const(n.val.dtype, 0))
    return GpuProgram(_map(k, zero).launches + _map(k, n).launches, [])
  i64 = dtypes.i64
  tmp = BufferAlloc(-next(_tmp_ids), n.alloc.size, i64, device=n.alloc.device)
  kt = Kernel(k.name, k.params + [tmp], k.body)
  fixed = UOp(Ops.CAST, i64, (UOp(Ops.MUL, dtypes.f32, (n.val, UOp.const(dtypes.f32, float(DET_SCALE)))),))
  add = _Nest(n.outs, tmp, n.idx, fixed, n.cond, True)
  back = UOp(Ops.MUL, dtypes.f32, (UOp(Ops.CAST, dtypes.f32, (UOp(Ops.LOAD, i64, (UOp(Ops.PARAM, i64, (), (tmp.id, tmp.size)), rz)),)),
                                   UOp.const(dtypes.f32, 1.0 / DET_SCALE)))
  launches = (_map(kt, _Nest((rz,), tmp, rz, UOp.const(i64, 0))).launches + _map(kt, add).launches
              + _map(kt, _Nest((rz,), n.alloc, rz, back)).launches)
  return GpuProgram(launches, [tmp])


ROW_VEC = int(os.environ.get("UC_ROW_VEC", "4"))      # lanes per thread in `row` loops (0: scalar)


def _row(k: Kernel, n: _Nest, row: frozenset[UOp], accs: list[UOp]) -> GpuProgram:
  """One block per row.  Its output columns and each reduction become one flat loop shared out among the block's
  threads -- with ROW_VEC lanes per thread (ExecScope.SIMD, as in `map`) when every loop's length allows, so the
  renderer reads a row's contiguous operands as 16-byte (f32) or 8-byte (half) vectors."""
  rows = [r for r in n.outs if r in row or r.arg[0] == 1]
  inner = [r for r in n.outs if r not in rows]
  grid = _bound(rows)
  rb, outs = _range(grid, ExecScope.BLOCK_X), []
  m = _unravel(rows, rb)
  outs.append(rb)
  lens = ([_bound(inner)] if inner else []) + [_bound(a.src[1:]) for a in accs]
  V = ROW_VEC if ROW_VEC > 1 and all(x % ROW_VEC == 0 and x >= 32 * ROW_VEC for x in lens) else 1

  def flat_loop(ranges) -> tuple[tuple[UOp, ...], UOp]:
    if V == 1:
      rt = _range(_bound(ranges), ExecScope.THREAD_X)
      return (rt,), rt
    rt, rv = _range(_bound(ranges) // V, ExecScope.THREAD_X), _range(V, ExecScope.SIMD)
    return (rt, rv), _add(_mul(rt, V), rv)
  if inner:
    loop, flat = flat_loop(inner)
    outs += loop
    m.update(_unravel(inner, flat))
  acc_ranges = {}
  for a in accs:                 # each reduction becomes one flat loop, shared out among the block's threads
    acc_ranges[a], flat = flat_loop(a.src[1:])
    m.update(_unravel(a.src[1:], flat))
  more = tuple((a, _subst(i, m), _subst(v, m, acc_ranges)) for a, i, v in n.more)
  mapped = _Nest((), n.alloc, _subst(n.idx, m), _subst(n.val, m, acc_ranges), more=more)
  # row statistics stored once per row, after the block's loops: every thread holds the reduced value, and all of
  # them store the same word (uc.schedule._row_side_reduces)
  row_side = tuple((a, _subst(i, m), _subst(v, m, acc_ranges)) for a, i, v in k.row_side)
  block = _threads(max(lens) // V)
  return GpuProgram([Launch(_build(k.name, k.params, outs, mapped, row_side), grid, block)], [])


ROW_STATS_BLOCK = 256          # threads per row of RowStatsPlan
WARP_ROWS = 8                  # rows per block in `warp_row`: one warp each, 256 threads
WARP_ROW_MAX_RED = int(os.environ.get("UC_WARP_ROW_MAX_RED", "256"))


def _warp_row(k: Kernel, n: _Nest, row: frozenset[UOp], accs: list[UOp]) -> GpuProgram:
  """Short row reductions over many rows (attention's delta = rowsum(dO * O): 196608 rows of 64): one warp per row,
  8 rows per block, reduced with shuffles alone.  `row` gave each row a whole block of 64 threads, with a block-wide
  reduction and a block launch per 64 elements."""
  grid = _bound(n.outs) // WARP_ROWS
  rb, rw = _range(grid, ExecScope.BLOCK_X), _range(WARP_ROWS, ExecScope.THREAD_Y)
  m = _unravel(list(n.outs), simplify(_add(_mul(rb, WARP_ROWS), rw)))
  acc_ranges = {}
  for a in accs:
    acc_ranges[a] = (_range(_bound(a.src[1:]), ExecScope.WARP),)
    m.update(_unravel(a.src[1:], acc_ranges[a][0]))
  mapped = _Nest((), n.alloc, _subst(n.idx, m), _subst(n.val, m, acc_ranges))
  return GpuProgram([Launch(_build(k.name, k.params, [rb, rw], mapped), grid, WARP_ROWS * 32)], [])


def _two_stage(k: Kernel, n: _Nest, accs: list[UOp]) -> GpuProgram:
  launches, temps, m2 = [], [], {r: _c(0) for r in n.outs}
  for i, a in enumerate(accs):
    total = _bound(a.src[1:])
    grid = min(1024, -(-total // (BLOCK * 16)))
    chunk = -(-total // grid)
    init = UOp.const(a.dtype, _RED_INIT[(a.arg[0], a.dtype)])
    rb, rt = _range(grid, ExecScope.BLOCK_X), _range(chunk, ExecScope.THREAD_X)
    flat = _add(_mul(rb, chunk), rt)
    inside = UOp(Ops.CMPLT, dtypes.bool, (flat, _c(total)))
    m = {**{r: _c(0) for r in n.outs}, **_unravel(a.src[1:], simplify(UOp(Ops.MIN, dtypes.i32, (flat, _c(total - 1)))))}
    # threads past the end contribute the identity: they must still take part in the shuffles
    val = simplify(UOp(Ops.WHERE, a.dtype, (inside, _subst(a.src[0], m), init)))
    tmp = BufferAlloc(-next(_tmp_ids), grid, a.dtype, device=n.alloc.device)
    temps.append(tmp)
    part = _Nest((), tmp, rb, UOp(Ops.ACC, a.dtype, (val, rt), a.arg))
    launches.append(Launch(_build(f"{k.name}_part{i}", k.params + [tmp], [rb], part), grid, BLOCK))
    rg = _range(grid, ExecScope.THREAD_X)
    m2[a] = UOp(Ops.ACC, a.dtype, (UOp(Ops.LOAD, a.dtype, (UOp(Ops.PARAM, a.dtype, (), (tmp.id, grid)), rg)), rg), a.arg)
  final = _Nest((), n.alloc, _subst(n.idx, m2), _subst(n.val, m2))
  launches.append(Launch(_build(k.name, k.params + temps, [], final), 1, _threads(max(t.size for t in temps))))
  return GpuProgram(launches, temps)


SPLIT_MIN_RED = 512         # split a reduction across blocks only when it is at least this long ...
SPLIT_TARGET_BLOCKS = 528   # ... into enough slices for about 4 blocks per SM of an H100 (132 SMs)


def _split(k: Kernel, n: _Nest, accs: list[UOp]) -> GpuProgram:
  """Few outputs, long reductions that read along an output axis (column sums: bias and layernorm-weight gradients).
  One thread per output, as in `map`, would leave most of the GPU idle: GPT-2's qkv bias gradient ran 9 blocks over
  16384 rows each.  Cut every reduction into S slices: thread (s, o) sums slice s of output o into tmp[s, o]
  (consecutive threads, consecutive outputs: the reads coalesce), then a map adds the S partials of each output in
  order, which keeps the result deterministic, and applies the epilogue."""
  outs = _bound(n.outs)
  V = 16 // n.alloc.dtype.itemsize if MAP_VEC and n.outs and n.outs[-1].arg[0] % (16 // n.alloc.dtype.itemsize) == 0 else 1
  # slices: enough threads (each covers V outputs when the slices vectorize) to fill SPLIT_TARGET_BLOCKS blocks
  S = max(1, min(-(-SPLIT_TARGET_BLOCKS * BLOCK * V // outs), max(_bound(a.src[1:]) for a in accs) // (64 // V)))
  strides = [math.prod(r.arg[0] for r in n.outs[i + 1:]) for i in range(len(n.outs))]
  flat_out = simplify(functools.reduce(_add, (_mul(r, st) for r, st in zip(n.outs, strides)), _c(0)))
  launches, temps, m2 = [], [], {}
  for i, a in enumerate(accs):
    total = _bound(a.src[1:])
    chunk = -(-total // S)
    init = UOp.const(a.dtype, _RED_INIT[(a.arg[0], a.dtype)])
    rs, rc = _range(S, ExecScope.SERIAL), _range(chunk, ExecScope.SERIAL)
    flat = _add(_mul(rs, chunk), rc)
    inside = UOp(Ops.CMPLT, dtypes.bool, (flat, _c(total)))
    m = _unravel(a.src[1:], simplify(UOp(Ops.MIN, dtypes.i32, (flat, _c(total - 1)))))
    val = simplify(UOp(Ops.WHERE, a.dtype, (inside, _subst(a.src[0], m), init)))
    tmp = BufferAlloc(-next(_tmp_ids), S * outs, a.dtype, device=n.alloc.device)
    temps.append(tmp)
    side = tuple((sa, _subst(si, m), _subst(sv, m), _and(_subst(sc, m) if sc is not None else None, inside))
                 for sa, si, sv, sc in n.side)        # the value the column sum reads, stored once per element
    part = _Nest((rs, *n.outs), tmp, simplify(_add(_mul(rs, outs), flat_out)), UOp(Ops.ACC, a.dtype, (val, rc), a.arg),
                 side=side)
    launches += _map(Kernel(f"{k.name}_part{i}", k.params + [tmp], k.body), part).launches
    rg = _range(S, ExecScope.SERIAL)
    ld = UOp(Ops.LOAD, a.dtype, (UOp(Ops.PARAM, a.dtype, (), (tmp.id, tmp.size)), simplify(_add(_mul(rg, outs), flat_out))))
    m2[a] = UOp(Ops.ACC, a.dtype, (ld, rg), a.arg)
  final = _Nest(n.outs, n.alloc, n.idx, _subst(n.val, m2))
  launches += _map(Kernel(k.name, k.params + temps, k.body), final).launches
  return GpuProgram(launches, temps)


GEMM_PIPE = os.environ.get("UC_GEMM_PIPE", "1") != "0"
GEMM_TMA = os.environ.get("UC_GEMM_TMA", "1") != "0"
GEMM_TMA_STORE = os.environ.get("UC_GEMM_TMA_STORE", "1") != "0"
GEMM_SPLIT_K = os.environ.get("UC_GEMM_SPLIT_K", "1") != "0"
GEMM_PINGPONG = os.environ.get("UC_GEMM_PINGPONG", "0") != "0"
GEMM_CLUSTER = os.environ.get("UC_GEMM_CLUSTER", "1")        # 0: off; 1: by the rule in _gemm_tma; all: every legal one
TMA_SMEM_MAX = 227 * 1024   # sm_90 opt-in limit per block
TMA_STAGING = 2 * 64 * 72 * 4  # the epilogue's f32 staging: 64 rows x 64 columns (+8 pad) per consumer warpgroup
GEMM_PIPE_KT = 32           # two stages of 128 x (32 + 8) halves per operand: 40 KB, under the 48 KB of static shared


def _direct_operand(e: UOp, vb: UOp, vx: UOp, vk: UOp) -> tuple | None:
  """e == buf[c0 + cb*vb + cx*vx + ck*vk], a half buffer contiguous along x or k, with every row of 8 halves 16-byte
  aligned (allocations are 64-byte aligned): (param id, c0, cb, cx, ck).  Otherwise None."""
  if e.op is not Ops.LOAD or e.dtype not in HALVES or e.src[0].op is not Ops.PARAM:
    return None
  coef, c0 = {vb: 0, vx: 0, vk: 0}, 0
  for t in _flatten_add(simplify(e.src[1])):
    if t.op is Ops.CONST:
      c0 += int(t.arg)
    elif t in coef:
      coef[t] += 1
    elif t.op is Ops.MUL and t.src[0] in coef and t.src[1].op is Ops.CONST:
      coef[t.src[0]] += int(t.src[1].arg)
    else:
      return None
  cb, cx, ck = coef[vb], coef[vx], coef[vk]
  if ck != 1 and cx != 1:
    return None
  if (cx if ck == 1 else ck) % 8 or cb % 8 or c0 % 8 or min(cb, cx, ck) < 0:
    return None
  return (e.src[0].arg[0], c0, cb, cx, ck)


def tma_smem(MT: int, NT: int, stages: int, store_tma: bool = False) -> int:
  groups = max(2, MT // 64)      # consumer warpgroups, each with its own staging (ping-pong: two of 64 rows)
  staging = groups * 64 * NT * 2 if store_tma else groups * TMA_STAGING // 2
  return stages * (MT + NT) * 64 * 2 + staging + 1024 + 1024     # tiles, epilogue staging, 1 KB alignment, mbarriers


def _tma_maps(d: tuple, X: int, K: int, B: int, XT: int) -> TensorMap:
  pid, c0, cb, cx, ck = d
  inner, outer, stride, box = (K, X, cx, (64, XT)) if ck == 1 else (X, K, ck, (64, 64))
  dims, strides = (inner, outer), (2 * stride,)
  if B > 1 and cb:
    dims, strides, box = dims + (B,), strides + (2 * cb,), box + (1,)
  return TensorMap(pid, c0, dims, strides, box)


def _out_map(p: GemmPlan) -> TensorMap | None:
  """The output as a TMA store target: a half buffer written at c0 + cb*vb + cm*vm + vn, 16-byte aligned rows."""
  if p.alloc.dtype not in HALVES:
    return None
  idx = simplify(p.idx)
  cm, cn = _linear_coef(idx, p.vm), _linear_coef(idx, p.vn)
  cb = _linear_coef(idx, p.vb) if p.B > 1 else 0
  if cn != 1 or cm is None or cb is None or cm % 8 or cb % 8 or cm < p.N:
    return None
  rest = [t for t in _flatten_add(idx) if not (free_ranges(t) & {p.vm, p.vn, p.vb})]
  if any(t.op is not Ops.CONST for t in rest):
    return None
  c0 = sum(int(t.arg) for t in rest)
  if c0 % 8 or c0 < 0:
    return None
  dims, strides, box = (p.N, p.M), (2 * cm,), (64, 64)
  if p.B > 1:
    if not cb:
      return None
    dims, strides, box = dims + (p.B,), strides + (2 * cb,), box + (1,)
  return TensorMap(p.alloc.id, c0, dims, strides, box, swizzle=3)


# flop/s of one block alone on an SM, by tile (measured at GPT-2's weight-gradient shapes, H100); all the blocks
# together top out near TMA_TOTAL_RATE, so a part-filled wave runs each block faster than a full one
TMA_BLOCK_RATE = {(128, 256): 6.2e12, (128, 192): 5.9e12, (128, 128): 5.2e12, (192, 192): 6.3e12, (192, 128): 5.6e12,
                  (128, 64): 3.6e12}
TMA_TOTAL_RATE = 700e12
TMA_MT192 = os.environ.get("UC_GEMM_MT192", "1") != "0"


def _tma_shape(p: GemmPlan, sms: int, pingpong: bool = False, allow_split: bool = True) -> tuple[int, int, int]:
  """(MT, NT, splits) by a model of the time: waves of work units, each block at min(its rate alone, the total rate
  / blocks running), plus the split-K partials' trip through memory (written and read once, f32).
  UC_GEMM_FORCE=NT,S or MT,NT,S overrides (experiments)."""
  if (force := os.environ.get("UC_GEMM_FORCE")):
    v = [int(x) for x in force.split(",")]
    mt, nt, s_ = (v if len(v) == 3 else [64 if pingpong else 128] + v)
    if p.M % mt == 0 and p.N % nt == 0 and p.K // 64 >= s_:
      return mt, nt, s_
  best = None
  for (MT, NT), rate in TMA_BLOCK_RATE.items():
    if getattr(p, "promote", False) and NT > (192 if MT == 128 else 128):   # two accumulator arrays per thread
      continue
    if pingpong:
      if MT != 128:
        continue
      MT, rate = 64, rate / 2
    if p.M % MT or p.N % NT or (MT == 192 and not TMA_MT192):
      continue
    tiles = p.B * (p.M // MT) * (p.N // NT)
    for S in range(1, 17):
      if S > 1 and (p.K // 64 // S < 4 or not GEMM_SPLIT_K or not allow_split or S * p.B * p.M * p.N >= 2**31):
        break
      units = tiles * S
      waves = -(-units // sms)
      r = min(rate, TMA_TOTAL_RATE / min(units, sms))
      t = waves * 2 * MT * NT * (p.K / S) / r + (S > 1) * (2 * S * p.B * p.M * p.N * 4 / 2.5e12 + 8e-6)
      if best is None or t < best[0] * 0.99:
        best = (t, MT, NT, S)
  return best[1], best[2], best[3]


def _gemm_tma(k: Kernel, n: _Nest, p: GemmPlan, sms: int, flat: tuple, allow_split: bool = True) -> GpuProgram:
  """flat: (vb, vm, vn) as expressions of the nest's output ranges, for split-K's final pass."""
  pingpong = GEMM_PINGPONG and not p.promote
  MT, NT, S = _tma_shape(p, sms, pingpong, allow_split)
  m_fast = _linear_coef(simplify(p.idx), p.vm) == 1 and _linear_coef(simplify(p.idx), p.vn) != 1
  p = replace(p, MT=MT, NT=NT, KT=64, tma=True, m_fast=m_fast, pingpong=pingpong)
  temps, final = [], []
  if S > 1:                     # partial sums in tmp[vs, vb, vm, vn]; a map adds them in order and runs the epilogue
    vs = _range(S, ExecScope.SERIAL)
    tmp = BufferAlloc(-next(_tmp_ids), S * p.B * p.M * p.N, dtypes.f32, device=n.alloc.device)
    temps.append(tmp)
    # the partials follow the output's layout: a weight gradient stored contiguous along M (w^T) gets partials
    # [s][b][n][m], so the final pass reads them coalesced (n-fast partials, read along m, ran 3x slower)
    if m_fast:
      flat_of = lambda s_, b_, m_, n_: simplify(_add(_mul(_add(_mul(_add(_mul(s_, p.B), b_), p.N), n_), p.M), m_))
    else:
      flat_of = lambda s_, b_, m_, n_: simplify(_add(_mul(_add(_mul(_add(_mul(s_, p.B), b_), p.M), m_), p.N), n_))
    acc = p.acc
    p = replace(p, alloc=tmp, idx=flat_of(vs, p.vb, p.vm, p.vn), val=acc, splits=S, vs=vs, m_fast=m_fast)
    rg = _range(S, ExecScope.SERIAL)
    ld = UOp(Ops.LOAD, dtypes.f32, (UOp(Ops.PARAM, dtypes.f32, (), (tmp.id, tmp.size)), flat_of(rg, *flat)))
    summed = UOp(Ops.ACC, dtypes.f32, (ld, rg), ("add", 0))
    gemm_acc = _nodes([n.val], Ops.ACC)[0]
    final = _map(Kernel(k.name, k.params + [tmp], k.body), _Nest(n.outs, n.alloc, n.idx, _subst(n.val, {gemm_acc: summed}))).launches
    k = Kernel(k.name, k.params + [tmp], k.body)
  out = _out_map(p) if GEMM_TMA_STORE else None
  stages = max(s for s in range(2, 9) if tma_smem(MT, NT, s, out is not None) <= TMA_SMEM_MAX)
  if (force_s := os.environ.get("UC_GEMM_STAGES")):                    # experiments: fewer stages than fit
    stages = min(stages, int(force_s))
  p = replace(p, stages=stages, store_tma=out is not None)
  units = p.B * (p.M // MT) * (p.N // NT) * S
  share = _gemm_share(p, S, sms)
  if share:
    p = replace(p, cluster=2, share=share)
  # a shared operand contiguous along k arrives in two copies of half its rows, one from each block of the pair
  xt = [MT // 2 if share == "a" and p.direct[0][4] == 1 else MT, NT // 2 if share == "b" and p.direct[1][4] == 1 else NT]
  maps = (_tma_maps(p.direct[0], p.M, p.K, p.B, xt[0]), _tma_maps(p.direct[1], p.N, p.K, p.B, xt[1])) + ((out,) if out else ())
  block = 128 * (1 + (2 if pingpong else MT // 64))            # a producer warpgroup + a consumer per 64 rows
  grid = max(p.cluster, min(units, sms) // p.cluster * p.cluster)
  return GpuProgram([Launch(Kernel(k.name, k.params, [], plan=p), grid, block,
                            tma_smem(MT, NT, stages, out is not None), maps, p.cluster)] + final, temps)


def _gemm_share(p: GemmPlan, splits: int, sms: int) -> str:
  """Which operand a pair of blocks shares (GemmPlan.share), or "": the one with the larger tile, B when the tile is
  wider than tall, if the tiles pair up evenly along the other axis.  Pairs only pay when the operands' traffic
  from L2 limits the GEMM: rule 1 takes them when a tile's k-loop is long (K >= 2048)."""
  if GEMM_CLUSTER == "0" or splits > 1 or p.pingpong or p.promote or p.B * (p.M // p.MT) * (p.N // p.NT) < 2 * sms:
    return ""
  share = "b" if p.NT >= p.MT else "a"
  if (p.M // p.MT) % 2 if share == "b" else (p.N // p.NT) % 2:
    return ""
  return share if GEMM_CLUSTER == "all" or p.K >= 2048 else ""


def match_gemm(k: Kernel, n: _Nest, accs: list[UOp], arch: int, sms: int = 1) -> GpuProgram | None:
  """Recognize sum_k x*y where x and y each vary with output ranges the other doesn't."""
  if len(accs) != 1 or n.scatter or n.cond is not None:
    return None
  acc = accs[0]
  if acc.arg[0] != "add" or acc.dtype != dtypes.f32 or acc.src[0].op is not Ops.MUL:
    return None
  x, y = acc.src[0].src
  ks, memo = acc.src[1:], {}
  fx, fy = free_ranges(x, memo), free_ranges(y, memo)
  if not (fx & set(ks)) or not (fy & set(ks)) or _nodes([x, y], Ops.ACC):
    return None
  ns = [r for r in n.outs if r in fy and r not in fx]
  bs = [r for r in n.outs if r in fx and r in fy]
  ms = [r for r in n.outs if r not in ns and r not in bs]
  B, M, N, K = _bound(bs), _bound(ms), _bound(ns), _bound(ks)
  if M < 16 or N < 16 or K < 4:
    return None
  if M % 128 and N % 128 == 0 and M % 64 == 0 and arch >= 90:
    # the tiles take 128 rows of M: C = A B as C^T = B^T A^T, the same outputs with the operands' roles swapped
    x, y, ms, ns, M, N = y, x, ns, ms, N, M
  strip = lambda e: e.src[0] if e.op is Ops.CAST and e.src[0].dtype in HALVES else None
  hx, hy = strip(x), strip(y)
  half = hx.dtype if hx is not None and hy is not None and hx.dtype == hy.dtype and arch >= 80 else None
  if half is not None:
    x, y = hx, hy
  vb, vm, vn, vk = (_range(d, ExecScope.SERIAL) for d in (B, M, N, K))
  m = {**_unravel(bs, vb), **_unravel(ms, vm), **_unravel(ns, vn)}
  mk = {**m, **_unravel(ks, vk)}
  hole = UOp(Ops.ACC, dtypes.f32, (), ("add", 0))      # the finished sum, bound by the renderer
  a, b = _subst(x, mk), _subst(y, mk)
  if (half is None and F32_SPLIT and GEMM_TMA and arch >= 90 and M % 128 == 0 and N % 64 == 0
      and M * N >= F32_SPLIT_MIN_HM * (M + N) and _f32_chunks(B, M, N, K) is not None):
    fl = lambda rs: simplify(_flat_index(tuple(rs), tuple(r.arg[0] for r in rs))) if rs else _c(0)
    return _gemm_f32_split(k, n, B, M, N, K, vb, vm, vn, vk, a, b, hole, m, sms, (fl(bs), fl(ms), fl(ns)))
  MT, NT, KT, direct = 128 if M > 64 else 64, 128 if N > 64 else 64, 64 if half else 32, None
  if half is not None and GEMM_PIPE and M % MT == 0 and N % NT == 0 and K % GEMM_PIPE_KT == 0:
    da, db = _direct_operand(a, vb, vm, vk), _direct_operand(b, vb, vn, vk)
    if da is not None and db is not None:
      KT, direct = GEMM_PIPE_KT, (da, db)
  p = GemmPlan(B, M, N, K, vb, vm, vn, vk, a, b, _reads_contiguously(a, vk), _reads_contiguously(b, vk), half,
               MT, NT, KT, hole, n.alloc, _subst(n.idx, m), _subst(n.val, {**m, acc: hole}), direct)
  _verify_stmts(expr_stmts([p.a, p.b, p.idx, p.val], k.params), {q.id: q for q in k.params}, {})
  _verify_stmts([StoreStmt(p.alloc, p.idx, p.val)], {q.id: q for q in k.params}, {})
  if (GEMM_TMA and arch >= 90 and direct is not None and M % 128 == 0 and N % 64 == 0 and K % 64 == 0
      and all(d[1] < 2**31 for d in direct)):
    fl = lambda rs: simplify(_flat_index(tuple(rs), tuple(r.arg[0] for r in rs))) if rs else _c(0)
    return _gemm_tma(k, n, p, sms, (fl(bs), fl(ms), fl(ns)))
  grid = B * -(-M // p.MT) * -(-N // p.NT)
  block = (p.MT // 64) * (p.NT // 32) * 32 if half else (p.MT // 8) * (p.NT // 8)
  return GpuProgram([Launch(Kernel(k.name, k.params, [], plan=p), grid, block)], [])


# f32 GEMMs on the bf16 tensor cores.  An f32 value is the sum of three bf16 values, x = h + m + l (8 + 8 + 8
# mantissa bits: f32 has 24), each the rounding of what the previous ones leave.  Of the nine products the six down
# to 2^-24 of the leading one are kept -- the same order as f32's own rounding -- and the three smaller dropped:
#   a b ~ am bm + al bh + ah bl + am bh + ah bm + ah bh          (smallest first: they are summed in this order)
# Every product of two bf16 values is exact in f32, and the tensor cores accumulate in f32, so the result has
# f32-class error (not bit-equal to a sequential f32 sum: no two f32 GEMM libraries are).  As one GEMM: the six terms
# become a seventh, innermost axis t of K -- A'[.., k, t] = (term of A for product t), B' alike -- and the bf16 TMA
# GEMM sums over K' = 6 K.  UC_F32_GEMM=simt keeps the f32 GEMMs on the ordinary cores.
F32_SPLIT = os.environ.get("UC_F32_GEMM", "bf16x6") == "bf16x6"
F32_TERMS = 6
F32_SPLIT_MAX = 2**31              # elements per split operand (int32 indices); larger GEMMs run in K chunks
# Writing and reading the splits moves ~24 (M + N) K bytes; the bf16 GEMM does 12 M N K flops at ~400 TF/s; SIMT
# does 2 M N K at ~12 TF/s.  The splits pay off when M N / (M + N) is past ~100: all of GPT-2's weight GEMMs and
# attention's Q K^T (512), not its 64-wide P V (60: measured 30k -> 26k tok/s of f32 training with it split).
F32_SPLIT_MIN_HM = 100
F32_A_TERM = (1, 2, 0, 1, 0, 0)     # per product t: which of (h, m, l) of A, and of B
F32_B_TERM = (1, 0, 2, 0, 1, 0)


def gemm_plan(prog: GpuProgram) -> GemmPlan:
  """The GEMM launch's plan (an f32 GEMM on bf16 terms runs its operand splits first)."""
  return next(l.kernel.plan for l in prog.launches if isinstance(l.kernel.plan, GemmPlan))


def _bf16_terms(x: UOp) -> tuple[UOp, UOp, UOp]:
  """x = h + m + l in bf16, each the round-to-nearest of the remainder so far (the subtractions are exact)."""
  cast = lambda v, dt: UOp(Ops.CAST, dt, (v,))
  h = cast(x, dtypes.bf16)
  r1 = UOp(Ops.SUB, dtypes.f32, (x, cast(h, dtypes.f32)))
  mid = cast(r1, dtypes.bf16)
  r2 = UOp(Ops.SUB, dtypes.f32, (r1, cast(mid, dtypes.f32)))
  return h, mid, cast(r2, dtypes.bf16)


def _split_layout(B: int, X: int, K: int, kfast: bool) -> tuple:
  """Where the split map stores the terms of operand element (b, x, k), term t, and where the GEMM reads position k'
  of row (b, x).  k-fast operands: [b][x][k/8][t][8], so each thread reads 8 consecutive k as vectors and writes 8
  terms as one; else [b][k/8][t][8][x], so a weight gradient's x^T reads and writes coalesce.  The GEMM sums every
  position of a row's 6 K, so only A' and B' agreeing on the order matters: both order a row as (k/8, t, k%8), set
  by K alone (formal/gpu.py proves it for both layouts).
  Returns (outs, rk, rt, store index over outs, load(vb, vx, vk2) -> index)."""
  T = F32_TERMS
  L = 8 if K % 8 == 0 else 1
  rb, rx, rkb, rt, rkl = (_range(d, ExecScope.SERIAL) for d in (B, X, K // L, T, L))
  rk = _add(_mul(rkb, L), rkl) if L > 1 else rkb
  if kfast:
    outs = (rb, rx, rkb, rt, rkl) if L > 1 else (rb, rx, rkb, rt)
    idx = (_add(_mul(_add(_mul(_add(_mul(_add(_mul(rb, X), rx), K // L), rkb), T), rt), L), rkl) if L > 1 else
           _add(_mul(_add(_mul(_add(_mul(rb, X), rx), K), rkb), T), rt))
    load = lambda vb, vx, vk2: simplify(_add(_mul(_add(_mul(vb, X), vx), K * T), vk2))
  else:
    outs = (rb, rkb, rt, rkl, rx) if L > 1 else (rb, rkb, rt, rx)
    idx = (_add(_mul(_add(_mul(_add(_mul(_add(_mul(rb, K // L), rkb), T), rt), L), rkl), X), rx) if L > 1 else
           _add(_mul(_add(_mul(_add(_mul(rb, K), rkb), T), rt), X), rx))
    load = lambda vb, vx, vk2: simplify(_add(_mul(_add(_mul(vb, K * T), vk2), X), vx))
  return outs, rk, rt, simplify(idx), load


def _split_operand(k: Kernel, e: UOp, vb: UOp, vx: UOp, vk: UOp, B: int, X: int, K: int, terms: tuple, device: str,
                   buf: BufferAlloc | None = None):
  """A map writing the bf16 terms of operand e(vb, vx, vk) to a new buffer (layout: _split_layout).  Returns
  (launches, the buffer, the operand as a load of it in (vb, vx, vk2), vk2 the GEMM's range over K' = 6 K)."""
  T = F32_TERMS
  buf = buf or BufferAlloc(-next(_tmp_ids), B * X * K * T, dtypes.bf16, device=device)
  kfast = _reads_contiguously(e, vk) or not _reads_contiguously(e, vx)
  outs, rk, rt, idx, load = _split_layout(B, X, K, kfast)
  val = _subst(e, {vb: outs[0], vx: outs[1] if kfast else outs[-1], vk: rk})
  parts = _bf16_terms(val)
  sel = parts[terms[-1]]
  for t in range(T - 2, -1, -1):               # t == 0 ? term(0) : t == 1 ? term(1) : ...
    sel = UOp(Ops.WHERE, dtypes.bf16, (UOp(Ops.CMPEQ, dtypes.bool, (rt, _c(t))), parts[terms[t]], sel))
  launches = _map(Kernel(f"{k.name}_split", k.params + [buf], k.body), _Nest(outs, buf, idx, sel)).launches
  vk2 = _range(K * T, ExecScope.SERIAL)
  op = UOp(Ops.LOAD, dtypes.bf16, (UOp(Ops.PARAM, dtypes.bf16, (), (buf.id, buf.size)), load(vb, vx, vk2)))
  return launches, buf, op, vk2


def _f32_chunks(B: int, M: int, N: int, K: int) -> int | None:
  """How many K chunks keep each split operand under 2^31 elements (int32 indices), each chunk's K' a multiple of
  64; None if no count up to 16 does."""
  for C in range(1, 17):
    if K % C == 0 and (F32_TERMS * K // C) % 64 == 0 and F32_TERMS * B * max(M, N) * (K // C) < F32_SPLIT_MAX:
      return C
  return None


def _gemm_f32_split(k: Kernel, n: _Nest, B: int, M: int, N: int, K: int, vb: UOp, vm: UOp, vn: UOp, vk: UOp,
                    a: UOp, b: UOp, hole: UOp, m: dict, sms: int, flat: tuple) -> GpuProgram:
  """Operand splits then one bf16 TMA GEMM.  When a split operand would pass 2^31 elements (lm_head's gradients:
  6 x 50304 x 16384), K is cut into C chunks: each chunk's splits and GEMM write f32 partials tmp[c], and a map adds
  the C partials in order and runs the epilogue (as split-K's final pass)."""
  C = _f32_chunks(B, M, N, K)
  Kc, acc = K // C, _nodes([n.val], Ops.ACC)[0]
  launches, temps, tmp = [], [], None
  if C > 1:
    tmp = BufferAlloc(-next(_tmp_ids), C * B * M * N, dtypes.f32, device=n.alloc.device)
    temps.append(tmp)
  flat_bmn = simplify(_add(_mul(_add(_mul(vb, M), vm), N), vn))
  # one pair of split buffers for every chunk: launches run in order, so a chunk's splits overwrite them only after
  # the previous chunk's GEMM has read them
  ba = BufferAlloc(-next(_tmp_ids), B * M * Kc * F32_TERMS, dtypes.bf16, device=n.alloc.device)
  bb = BufferAlloc(-next(_tmp_ids), B * N * Kc * F32_TERMS, dtypes.bf16, device=n.alloc.device)
  temps += [ba, bb]
  for c in range(C):
    vkc = _range(Kc, ExecScope.SERIAL)
    at = {vk: _add(vkc, _c(c * Kc))} if C > 1 else {vk: vkc}
    la, _, a2, vk2 = _split_operand(k, simplify(_subst(a, at)), vb, vm, vkc, B, M, Kc, F32_A_TERM, n.alloc.device, ba)
    lb, _, b2, vk2b = _split_operand(k, simplify(_subst(b, at)), vb, vn, vkc, B, N, Kc, F32_B_TERM, n.alloc.device, bb)
    b2 = _subst(b2, {vk2b: vk2})
    da, db = _direct_operand(a2, vb, vm, vk2), _direct_operand(b2, vb, vn, vk2)
    assert da is not None and db is not None, "split operands are plain loads"
    if C > 1:     # this chunk's bare sum into tmp[c] (no split-K of its own: the chunks are the splits)
      kc = Kernel(f"{k.name}_c{c}", k.params + [ba, bb, tmp], k.body)
      alloc, idx, val = tmp, simplify(_add(_c(c * B * M * N), flat_bmn)), hole
    else:
      kc = Kernel(k.name, k.params + [ba, bb], k.body)
      alloc, idx, val = n.alloc, _subst(n.idx, m), _subst(n.val, {**m, acc: hole})
    p = GemmPlan(B, M, N, Kc * F32_TERMS, vb, vm, vn, vk2, a2, b2, da[4] == 1, db[4] == 1, dtypes.bf16, 128, 128, 64,
                 hole, alloc, idx, val, (da, db), f32_terms=F32_TERMS, promote=True)
    prog = _gemm_tma(kc, n, p, sms, flat, allow_split=C == 1)
    launches += la + lb + prog.launches
    temps += prog.temps
  if C > 1:                     # the chunks' partials, added in order, then the epilogue
    rc = _range(C, ExecScope.SERIAL)
    fb, fm, fn = flat
    ld = UOp(Ops.LOAD, dtypes.f32, (UOp(Ops.PARAM, dtypes.f32, (), (tmp.id, tmp.size)),
                                   simplify(_add(_mul(rc, B * M * N), _add(_mul(_add(_mul(fb, M), fm), N), fn)))))
    summed = UOp(Ops.ACC, dtypes.f32, (ld, rc), ("add", 0))
    launches += _map(Kernel(k.name, k.params + [tmp], k.body), _Nest(n.outs, n.alloc, n.idx, _subst(n.val, {acc: summed}))).launches
  return GpuProgram(launches, temps)


# ---------------------------------------------------------------------------
# Fused attention (week 9)
# ---------------------------------------------------------------------------
ATTENTION_MAX_DIM = 128     # q, k and v tiles share 48 KB, and the output accumulators must fit in registers
ATTENTION_BWD_MAX_DIM = 64  # the backward kernels stage two layouts of two operands: wider heads need > 48 KB


def attention_mode(node: UOp) -> str:
  return node.arg[1] if len(node.arg) > 1 else "fwd"


ATTN_PIPE = os.environ.get("UC_ATTN_PIPE", "1") != "0"
ATTN_BWD_PIPE = os.environ.get("UC_ATTN_BWD_PIPE", "1") != "0"
ATTN_TQ = int(os.environ.get("UC_ATTN_TQ", "64"))       # queries per block of the pipelined forward (64 or 128)
ATTN_R = int(os.environ.get("UC_ATTN_R", "1"))          # its 16-row query tiles per warp: TQ / (16 R) warps a block


ATTN_F32_BLOCK = 256     # f32 attention (renderer_cuda._attention_f32): 16 x 16 threads, each 4 rows x 4 columns


def attention_f32_ok(D: int, E: int) -> bool:
  """Head widths the f32 kernel tiles: 16 lanes a row, up to 4 columns each."""
  return D % 16 == 0 and E % 16 == 0 and D <= 64 and E <= 64


def attention_f32_smem(p) -> int:
  """[d][row] tiles pitch 68, [d][col] tiles pitch 65, f32 words (see renderer_cuda._attention_f32)."""
  D, E = p.D, p.E
  if p.mode in ("dq", "dkv"):
    return 4 * (D * 68 + E * 68 + D * 65 + E * 65 + 64 * 68 + 128)
  return 4 * (D * 68 + D * 65 + (0 if p.mode == "lse" else 64 * E + 64 * 68))


def attention_fwd_smem(p) -> int:
  """The pipelined forward's dynamic shared memory: the Q tile and two stages of K (and V) tiles, rows padded by 8."""
  return 2 * (p.TQ * (p.D + 8) + 2 * p.KT * (p.D + 8) + (0 if p.mode == "lse" else 2 * p.KT * (p.E + 8)))


def attention_bwd_smem(p) -> int:
  """Dynamic shared memory of the pipelined backward: own rows (64 x (D+8), 64 x (E+8)), two stages of the streamed
  rows, and (dkv) two stages of the 64 queries' lse and delta."""
  return 2 * (p.TQ * (p.D + 8) + p.TQ * (p.E + 8) + 2 * p.KT * (p.D + 8) + 2 * p.KT * (p.E + 8)) + \
    (16 * p.KT if p.mode == "dkv" else 0) + (2 * p.TQ * (p.KT + 8) if p.dq_out else 0) + \
    (attention_dq_stage_pad(p) + 2 * 4 * p.KT * p.D if p.dq_bulk else 0)     # fused dq: dS^T tile, 2 dq slabs a slice


ATTN_DQ_BULK = os.environ.get("UC_ATTN_DQ_BULK", "1") != "0"


def attention_dq_stage_pad(p) -> int:
  """Bytes between the end of the dS^T tile and the 128-aligned dq staging slabs (renderer_cuda._attention_bwd_pipe)."""
  end = 2 * (p.TQ * (p.D + 8) + p.TQ * (p.E + 8) + 2 * p.KT * (p.D + 8) + 2 * p.KT * (p.E + 8)) + 16 * p.KT + \
    2 * p.TQ * (p.KT + 8)
  return -end % 128


def attention_dq_bulk_ok(p, arch: int) -> bool:
  """The bulk dq reduce applies on sm_90 when the warps split the tile's 16-query slices evenly (TQ a multiple of KT;
  with more warps than slices, each takes a whole number of 8-column groups) and the slabs are whole 16-byte chunks."""
  W, nq = p.TQ // 16, p.KT // 16
  return ATTN_DQ_BULK and arch >= 90 and p.mode == "dkv" and p.direct is not None and p.half in HALVES and \
    W % nq == 0 and p.D % (8 * (W // nq)) == 0 and p.T % 16 == 0


def attention_dq_bulk_index(vg: UOp, vt: UOp, vd: UOp, T: int, D: int) -> UOp:
  """Where dq[vg, vt, vd] sits in a bulk-reduced dq_acc: slabs of 16 query rows x D, each in mma accumulator order
  ((column group of 8) x lane x 4 registers), lane = 4 (row % 8) + (col % 8) / 2, register = 2 (row / 8) + col % 2."""
  i32 = lambda op, a, b: UOp(op, dtypes.i32, (a, b))
  r = i32(Ops.MOD, vt, _c(16))
  slab = i32(Ops.ADD, i32(Ops.MUL, vg, _c(T // 16)), i32(Ops.DIV, vt, _c(16)))
  lane = i32(Ops.ADD, i32(Ops.MUL, i32(Ops.MOD, r, _c(8)), _c(4)), i32(Ops.DIV, i32(Ops.MOD, vd, _c(8)), _c(2)))
  reg = i32(Ops.ADD, i32(Ops.MUL, i32(Ops.DIV, r, _c(8)), _c(2)), i32(Ops.MOD, vd, _c(2)))
  frag = i32(Ops.ADD, i32(Ops.MUL, i32(Ops.ADD, i32(Ops.MUL, i32(Ops.DIV, vd, _c(8)), _c(32)), lane), _c(4)), reg)
  return simplify(i32(Ops.ADD, i32(Ops.MUL, slab, _c(16 * D)), frag))
ATTN_WGMMA = os.environ.get("UC_ATTN_WGMMA", "1") != "0"
ATTN_WGMMA_TQ = int(os.environ.get("UC_ATTN_WGMMA_TQ", "64"))     # queries per block: 64 per warpgroup
ATTN_WGMMA_KT = int(os.environ.get("UC_ATTN_WGMMA_KT", "128"))    # keys per tile (64 or 128)


def attention_wgmma_plan(p: "AttentionPlan", arch: int) -> "AttentionPlan | None":
  """The wgmma forward for plan p, or None: sm_90, q/k/v straight from half buffers, D = E = 64 (one 128-byte
  swizzled row), whole query and key tiles."""
  if not (ATTN_WGMMA and arch >= 90 and p.direct is not None and p.mode in ("fwd", "lse", "fwdlse")
          and p.half in HALVES and p.D == 64 and p.E == 64):
    return None
  tq, kt = ATTN_WGMMA_TQ, ATTN_WGMMA_KT
  if p.T % tq or p.S % kt:
    tq, kt = 64, 64
  if p.T % tq or p.S % kt:
    return None
  return replace(p, wgmma=True, TQ=tq, KT=kt, R=1)


ATTN_WS = os.environ.get("UC_ATTN_WS", "1") != "0"
ATTN_WS_KT = int(os.environ.get("UC_ATTN_WS_KT", "128"))       # keys per tile
ATTN_WS_STAGES = int(os.environ.get("UC_ATTN_WS_STAGES", "3"))
ATTN_WS_OVERLAP = os.environ.get("UC_ATTN_WS_OVERLAP", "1") != "0"
ATTN_WS_ROWS = os.environ.get("UC_ATTN_WS_ROWS", "1") != "0"
ATTN_BWD_ROWS = os.environ.get("UC_ATTN_BWD_ROWS", "1") != "0"    # the mma dkv kernel's staged [dK | dV] rows


def _attention_tmap(d: tuple, vg: UOp, G: int, rows: int, box_rows: int) -> tuple | None:
  """A TMA map over one of q, k, v read straight from a half buffer (AttentionPlan.direct: param, base(vg), row
  stride), and the coordinate of each of its dimensions (AttentionPlan.tcoords), or None.  The base must be
  c0 + cg vg, or c0 + cb (vg / H) + ch (vg % H) (GPT-2's q, k, v: heads side by side in the qkv GEMM's rows).  The
  64 columns are the innermost dimension; the others are ordered by stride."""
  pid, base, rs = d
  c0, terms = 0, {}
  for t in _flatten_add(simplify(base)):
    if t.op is Ops.CONST:
      c0 += t.arg
      continue
    x, c = (t.src[0], t.src[1].arg) if t.op is Ops.MUL and t.src[1].op is Ops.CONST else (t, 1)
    if x is vg:
      kind = ("g",)
    elif x.op in (Ops.DIV, Ops.MOD) and x.src[0] is vg and x.src[1].op is Ops.CONST:
      kind = ("b" if x.op is Ops.DIV else "h", x.src[1].arg)
    else:
      return None
    if kind[0] in terms:
      return None
    terms[kind[0]] = (kind, c)
  dims = [(("t",), rows, rs)]
  if set(terms) == {"g"}:
    dims.append((("g",), G, terms["g"][1]))
  elif set(terms) == {"b", "h"}:
    H = terms["h"][0][1]
    if terms["b"][0][1] != H or G % H:
      return None
    dims += [(("h", H), H, terms["h"][1]), (("b", H), G // H, terms["b"][1])]
  elif terms or G != 1:
    return None
  dims.sort(key=lambda x: x[2])
  if c0 * 2 % 16 or any(s * 2 % 16 or s < 64 for _, _, s in dims):
    return None
  tm = TensorMap(pid, c0, (64,) + tuple(n for _, n, _ in dims), tuple(2 * s for _, _, s in dims),
                 (64,) + tuple(box_rows if k == ("t",) else 1 for k, _, _ in dims))
  return tm, (("d",),) + tuple(k for k, _, _ in dims)


def _affine_terms(e: UOp, vars_: tuple) -> tuple[int, dict] | None:
  """e = c0 + sum c_v v over distinct v in vars_, as (c0, {v: c_v}), or None."""
  c0, terms = 0, {}
  for t in _flatten_add(simplify(e)):
    if t.op is Ops.CONST:
      c0 += t.arg
      continue
    x, c = (t.src[0], t.src[1].arg) if t.op is Ops.MUL and t.src[1].op is Ops.CONST else (t, 1)
    if x not in vars_ or x in terms:
      return None
    terms[x] = c
  return c0, terms


def _attention_rows_out(p: "AttentionPlan") -> tuple | None:
  """AttentionPlan.rows_out for a fwdlse or dkv plan, or None."""
  cast = p.val.op is Ops.CAST and p.val.src[0] is p.acc and p.val.dtype == p.alloc.dtype and p.alloc.dtype in HALVES
  if p.mode not in ("fwdlse", "dkv") or p.idx2 is None or not (
      (p.val is p.acc and p.alloc.dtype == dtypes.f32) or (p.mode == "dkv" and cast)):
    return None
  # fwdlse: idx = [row vt, col ve], idx2 = [vt, E]; dkv: idx = [vs, vd], idx2 = [vs, D + ve]
  row, c1, c2v, w, off = (p.vt, p.ve, None, p.E + 1, p.E) if p.mode == "fwdlse" else (p.vs, p.vd, p.ve, p.D + p.E, p.D)
  a, b = _affine_terms(p.idx, (p.vg, row, c1)), _affine_terms(p.idx2, (p.vg, row) + ((c2v,) if c2v is not None else ()))
  if a is None or b is None:
    return None
  (c0, t1), (c2, t2) = a, b
  cg = t1.get(p.vg, 0)
  want2 = {k: v for k, v in t1.items() if k is not c1}
  if c2v is not None:
    want2[c2v] = 1
  if t1.get(row) != w or t1.get(c1) != 1 or t2 != want2 or c2 != c0 + off:
    return None
  es = p.alloc.dtype.itemsize
  if c0 * es % 16 or cg * es % 16 or p.alloc.byte_offset % 16:
    return None
  return c0, cg


def attention_ws_plan(p: "AttentionPlan", arch: int) -> "tuple[AttentionPlan, tuple] | None":
  """The warp-specialized forward (renderer_cuda._attention_ws) and its TMA maps (q, k, v), or None: sm_90, fwd or
  fwdlse, q/k/v straight from half buffers in a layout a map covers, D = E = 64, 128-query blocks, whole key tiles."""
  kt = ATTN_WS_KT
  if not (ATTN_WS and ATTN_WGMMA and arch >= 90 and p.direct is not None and p.mode in ("fwd", "fwdlse")
          and p.half in HALVES and p.D == 64 and p.E == 64 and p.T % 128 == 0 and p.S % kt == 0):
    return None
  maps = [_attention_tmap(d, p.vg, p.G, n, box) for d, n, box in zip(p.direct, (p.T, p.S, p.S), (128, kt, kt))]
  if any(m is None for m in maps):
    return None
  return (replace(p, wgmma=True, ws=True, TQ=128, KT=kt, R=1, stages=ATTN_WS_STAGES, tcoords=tuple(c for _, c in maps),
                   overlap=ATTN_WS_OVERLAP, rows_out=_attention_rows_out(p) if ATTN_WS_ROWS else None),
          tuple(m for m, _ in maps))


def attention_ws_smem(p) -> int:
  """Two Q buffers (TQ rows), `stages` K and V tiles (KT rows), 128 bytes a row; rows_out: the staged output rows,
  TQ x (E + 1) f32; mbarriers; 1024 to align."""
  rows = p.TQ * (p.E + 1) * 4 if p.rows_out else 0
  return 128 * (2 * p.TQ + 2 * p.stages * p.KT) + rows + 8 * (4 + 3 * p.stages) + 1024


ATTN_WGMMA_BWD = os.environ.get("UC_ATTN_WGMMA_BWD", "0") == "1"    # off: slower than mma.sync so far (582 vs 481 us)


def attention_wgmma_bwd_plan(p: "AttentionPlan", arch: int) -> "AttentionPlan | None":
  """The wgmma fused backward (renderer_cuda._attention_wgmma_dkv) for a fused dkv plan, or None: sm_90, q/k/v/dO
  straight from half buffers, D = E = 64, 64-row tiles."""
  # Default only on the measured training shape. Explicit tuning still
  # requires two complete 64-key groups and the bulk dQ path.
  measured = (p.G == 192 and p.T == p.S == 1024 and p.half == dtypes.bf16
              and p.causal and p.rows_out is not None and arch == 90)
  ws = os.environ.get("UC_ATTN_WS_BWD", str(int(measured))) == "1" and p.dq_bulk and p.S % 128 == 0
  if not (ATTN_WGMMA and (ATTN_WGMMA_BWD or ws) and arch >= 90 and p.direct is not None and p.mode == "dkv"
          and p.dq_out is not None and p.half in HALVES and p.D == 64 and p.E == 64 and p.T % 64 == 0 and p.S % 64 == 0):
    return None
  # 128 keys a block, two warpgroups (renderer_cuda._attention_wgmma_dkv2): needs the bulk dq reduce
  keys = 128 if (ws or ATTN_WGMMA_BWD2) and p.dq_bulk and p.S % 128 == 0 else 64
  return replace(p, wgmma=True, ws=ws, stages=int(os.getenv("UC_ATTN_WS_BWD_STAGES", "3")) if ws else 0, TQ=keys, KT=64, R=1)


ATTN_WGMMA_BWD2 = os.environ.get("UC_ATTN_WGMMA_BWD2", "0") == "1"    # off: 492 us vs 455 (one warpgroup) on the H100
ATTN_WGMMA_BWD_STAGES = int(os.environ.get("UC_ATTN_WGMMA_BWD_STAGES", "2"))    # Q/dO tiles in flight (dkv2)


def attention_wgmma_bwd2_layout(p) -> tuple:
  """(stages, byte offsets of K, V, Q[NST], dO[NST], dS^T, lse/delta, the two dq buffers, the end) of
  renderer_cuda._attention_wgmma_dkv2's shared memory, from a 1024-aligned base."""
  nst = p.stages if p.ws else ATTN_WGMMA_BWD_STAGES
  if not 2 <= nst <= 6: raise ValueError("backward stages must be in [2, 6]")
  ok, ov, oq = 0, 16384, 32768
  oo = oq + nst * 8192
  os_ = oo + nst * 8192
  ol = os_ + 16384
  ob = -(-(ol + nst * 512) // 128) * 128
  return nst, (ok, ov, oq, oo, os_, ol, ob, ob + 32768)


def attention_wgmma_bwd_smem(p) -> int:
  """K, V, Q[2], dO[2], dS^T (64 rows of 128 bytes each), lse/delta [2][64] f32 each, (bulk dq) four 4 KB dq
  slabs, plus 1024 to align."""
  if p.TQ == 128:
    return attention_wgmma_bwd2_layout(p)[1][-1] + 1024
  return 7 * 8192 + 4 * 64 * 4 + (4 * 4096 if p.dq_bulk else 0) + 1024


def attention_wgmma_smem(p) -> int:
  """Q (TQ rows) and two stages of K and V (KT rows), 128 bytes a row, plus 1024 to align the base for the swizzle."""
  return 128 * (p.TQ + 2 * p.KT * (1 if p.mode == "lse" else 2)) + 1024


ATTN_PIPE_KT = 64           # keys per tile: Q 64 x 72 + two stages of K and V 64 x 72 halves = 45 KB of shared
ATTN_FWD_KT = int(os.environ.get("UC_ATTN_KT", str(ATTN_PIPE_KT)))    # the pipelined forward's (64 or 128)


def _row_operand(e: UOp, vg: UOp, vrow: UOp, vcol: UOp) -> tuple | None:
  """e == buf[base + rs*vrow + vcol], base any expression in vg whose every term is a multiple of 8 elements, rs a
  multiple of 8: rows of a tile are 16-byte aligned (allocations are 64-byte aligned).  (param id, base, rs)."""
  if e.op is not Ops.LOAD or e.dtype not in HALVES or e.src[0].op is not Ops.PARAM:
    return None
  rs, cc, base = 0, 0, []
  for t in _flatten_add(simplify(e.src[1])):
    if t is vrow or t is vcol:
      rs, cc = (rs + 1, cc) if t is vrow else (rs, cc + 1)
    elif t.op is Ops.MUL and t.src[0] in (vrow, vcol) and t.src[1].op is Ops.CONST:
      rs, cc = (rs + t.src[1].arg, cc) if t.src[0] is vrow else (rs, cc + t.src[1].arg)
    elif vrow in free_ranges(t) or vcol in free_ranges(t):
      return None
    elif (t.op is Ops.CONST and t.arg % 8 == 0) or (t.op is Ops.MUL and t.src[1].op is Ops.CONST and t.src[1].arg % 8 == 0):
      base.append(t)
    else:
      return None
  if cc != 1 or rs % 8 or rs <= 0:
    return None
  b = functools.reduce(_add, base, _c(0))
  return (e.src[0].arg[0], simplify(b), rs)


def build_attention_kernel(name: str, node: UOp, out: BufferAlloc, buf_allocs: dict, mats: set[UOp]) -> Kernel:
  mode = attention_mode(node)
  q, k, v = node.src[:3]
  (B, H, T, D), (_, Hk, S, _), E = shape_of(q), shape_of(k), shape_of(v)[3]
  ctx = _KernelCtx(buf_allocs=buf_allocs)
  vg, vt, vs, vd, ve = (_range(d, ExecScope.SERIAL) for d in (B * H, T, S, D, E))
  b, h = _unravel_index(vg, (B, H))
  hk = simplify(UOp(Ops.DIV, dtypes.i32, (h, _c(H // Hk))))          # grouped-query attention is index math
  low = lambda u, ix: simplify(_lower_expr(u, ix, ctx, mats))
  qe, ke, ve_ = low(q, (b, h, vt, vd)), low(k, (b, hk, vs, vd)), low(v, (b, hk, vs, ve))
  do = lse = delta = idx2 = None
  if mode in ("dq", "dkv"):
    do, lse, delta = low(node.src[3], (b, h, vt, ve)), low(node.src[4], (b, h, vt)), low(node.src[5], (b, h, vt))
  ctx.param_for(out)
  hole = UOp(Ops.ACC, dtypes.f32, (), ("add", 0))
  half = q.dtype
  val = hole if node.dtype == dtypes.f32 else UOp(Ops.CAST, node.dtype, (hole,))
  if mode == "fwd":
    idx = _flat_index((vg, vt, ve), (B * H, T, E))
  elif mode == "fwdlse":                        # O at [.., e], L at [.., E]
    idx = _flat_index((vg, vt, ve), (B * H, T, E + 1))
    idx2 = simplify(_add(_mul(_add(_mul(vg, T), vt), E + 1), _c(E)))
  elif mode == "lse":
    idx = _flat_index((vg, vt), (B * H, T))
  elif mode == "dq":
    idx = _flat_index((vg, vt, vd), (B * H, T, D))
  else:
    row = _add(_mul(_add(_mul(vg, S), vs), D + E), _c(D))
    idx, idx2 = simplify(_add(_mul(_add(_mul(vg, S), vs), D + E), vd)), simplify(_add(row, ve))
  direct = None
  if ATTN_PIPE and D % 16 == 0 and E % 16 == 0 and D <= 64 and E <= 64 and T % 64 == 0 and S % ATTN_PIPE_KT == 0 \
     and (mode in ("fwd", "lse", "fwdlse") or ATTN_BWD_PIPE):
    ops = (_row_operand(qe, vg, vt, vd), _row_operand(ke, vg, vs, vd), _row_operand(ve_, vg, vs, ve))
    if mode in ("dq", "dkv"):
      ops += (_row_operand(do, vg, vt, ve),)
    if all(o is not None for o in ops):
      direct = ops
  fwd_pipe = direct is not None and mode in ("fwd", "lse", "fwdlse")
  tq = ATTN_TQ if fwd_pipe and T % ATTN_TQ == 0 else 64
  r = ATTN_R if fwd_pipe and tq % (16 * ATTN_R) == 0 else 1
  kt = ATTN_FWD_KT if fwd_pipe and S % ATTN_FWD_KT == 0 else ATTN_PIPE_KT
  if half == dtypes.f32:
    tq, kt, r = 64, 64, 1
  p = AttentionPlan(B * H, T, S, D, E, vg, vt, vs, vd, ve, qe, ke, ve_, node.arg[0], half,
                    hole, out, idx, val, TQ=tq, KT=kt if direct or half == dtypes.f32 else 32, R=r, mode=mode, do=do, lse=lse,
                    delta=delta, idx2=idx2, direct=direct)
  allocs = {a.id: a for a in ctx.params}
  exprs = [e for e in (qe, ke, ve_, do, lse, delta, idx, idx2) if e is not None]
  stores = [StoreStmt(out, i, val) for i in (idx, idx2) if i is not None]
  _verify_stmts(expr_stmts(exprs, ctx.params) + stores, allocs, {})
  return Kernel(name, list(ctx.params), [], plan=p)


def _attention_dqkv(k: Kernel, p: AttentionPlan, arch: int = 80) -> GpuProgram:
  """The fused backward: zero dq_acc; the dkv kernel, which also adds dS K / sqrt(D) into dq_acc with atomics (each
  query row gets one add per 64-key block); then dq = val(dq_acc) into dq's own buffer.  FlashAttention-2's shape:
  S and dP are computed once per (key block, query tile), not once for dK/dV and again for dQ."""
  dq_alloc, dq_idx, dq_val = p.dq_out
  acc = BufferAlloc(-next(_tmp_ids), p.G * p.T * p.D, dtypes.f32, device=dq_alloc.device)
  r = _range(p.G * p.T * p.D, ExecScope.SERIAL)
  zero = _map(Kernel(f"{k.name}_dq0", [acc], []), _Nest((r,), acc, r, UOp.const(dtypes.f32, 0.0))).launches
  bulk = attention_dq_bulk_ok(p, arch)         # both the mma.sync and the wgmma backward (64-key blocks)
  rows = _attention_rows_out(p) if ATTN_BWD_ROWS and arch >= 90 and p.half != dtypes.f32 else None   # bulk copy: sm_90
  kd = replace(k, params=k.params + [acc], plan=replace(p, dq_acc=acc, dq_bulk=bulk, rows_out=rows))
  if (wp := attention_wgmma_bwd_plan(kd.plan, arch)) is not None:
    main = Launch(replace(kd, plan=wp), p.G * (p.S // wp.TQ), 2 * wp.TQ + (128 if wp.ws else 0), attention_wgmma_bwd_smem(wp))
  elif p.half == dtypes.f32:
    main = Launch(kd, p.G * -(-p.S // 64), ATTN_F32_BLOCK, attention_f32_smem(p))
  else:
    main = Launch(kd, p.G * -(-p.S // p.TQ), p.TQ // 16 * 32, attention_bwd_smem(kd.plan))
  vg, vt, vd = (_range(n, ExecScope.SERIAL) for n in (p.G, p.T, p.D))
  at = attention_dq_bulk_index(vg, vt, vd, p.T, p.D) if bulk else _flat_index((vg, vt, vd), (p.G, p.T, p.D))
  load = UOp(Ops.LOAD, dtypes.f32, (UOp(Ops.PARAM, dtypes.f32, (), (acc.id, acc.size)), at))
  val = _subst(dq_val, {p.acc: load})
  idx = _subst(dq_idx, {p.vg: vg, p.vt: vt, p.vd: vd})
  params = [acc] + [a for a in k.params if a.id == dq_alloc.id]
  store = _map(Kernel(f"{k.name}_dq", params, []), _Nest((vg, vt, vd), dq_alloc, simplify(idx), val)).launches
  return GpuProgram(zero + [main] + store, [acc], "attention dqkv")


# ---------------------------------------------------------------------------
# Choosing
# ---------------------------------------------------------------------------
def optimize_kernel_gpu(k: Kernel, arch: int = 80, sms: int = 132) -> GpuProgram:
  """Pick a mapping.  UC_OPT=0: always `map`.  UC_OPT_FUZZ=seed: a random legal one."""
  if isinstance(k.plan, RowStatsPlan):
    if k.plan.gradient is not None:
      threads = int(os.getenv("UC_VOCAB_THREADS", "1024"))
      if threads not in (256, 512, 1024): raise ValueError("UC_VOCAB_THREADS must be 256, 512 or 1024")
      return GpuProgram([Launch(k, k.plan.R, threads)], [], "row_stats+grad")
    return GpuProgram([Launch(k, k.plan.R, ROW_STATS_BLOCK)], [], "row_stats")
  if isinstance(k.plan, AttentionPlan):
    p = k.plan
    if p.dq_out is not None:
      return _attention_dqkv(k, p, arch)
    rows = p.S if p.mode == "dkv" else p.T          # dkv: one block per 64 keys
    if (ws := attention_ws_plan(p, arch)) is not None:
      wp, maps = ws
      return GpuProgram([Launch(replace(k, plan=wp), min(p.G * (p.T // wp.TQ), sms), 128 * (1 + wp.TQ // 64),
                                attention_ws_smem(wp), maps)], [], f"attention {p.mode}")
    if (wp := attention_wgmma_plan(p, arch)) is not None:
      return GpuProgram([Launch(replace(k, plan=wp), p.G * (p.T // wp.TQ), 2 * wp.TQ, attention_wgmma_smem(wp))], [],
                        f"attention {p.mode}")
    if p.half == dtypes.f32:
      return GpuProgram([Launch(k, p.G * -(-rows // 64), ATTN_F32_BLOCK, attention_f32_smem(p))], [], f"attention {p.mode}")
    smem = 0 if p.direct is None else attention_bwd_smem(p) if p.mode in ("dq", "dkv") else attention_fwd_smem(p)
    return GpuProgram([Launch(k, p.G * -(-rows // p.TQ), p.TQ // (16 * p.R) * 32, smem)], [], f"attention {p.mode}")
  n = _nest(k)
  if n.scatter:
    return replace(_scatter(k, n), kind="scatter")
  accs = _nodes([n.val] + [v for _, _, v in n.more], Ops.ACC)
  if not accs or n.cond is not None or os.environ.get("UC_OPT") == "0":
    return replace(_map(k, n), kind="map" if not accs else "map+reduce")

  memo: dict = {}
  frees = {frozenset(r for r in free_ranges(a, memo) if r.arg[0] > 1) for a in accs}
  row = next(iter(frees)) if len(frees) == 1 and next(iter(frees)) <= set(n.outs) else None
  # a row host (uc.schedule._row_side_reduces; map groups have no reductions): the scheduler checked its reductions
  # share one row, and only `row` stores row values and several outputs beside them
  if k.row_side or n.more:
    assert row is not None and not n.side, k.name
    return replace(_row(k, n, row, accs), kind="row")
  outs, red = _bound(n.outs), max(_bound(a.src[1:]) for a in accs)
  nested = any(_nodes([a.src[0]], Ops.ACC) for a in accs)
  legal = {"map": lambda: _map(k, n)}
  if row is not None:
    legal["row"] = lambda: _row(k, n, row, accs)
    if outs == 1 and not nested:
      legal["two_stage"] = lambda: _two_stage(k, n, accs)
  # column sums: reductions that read along the fastest output axis, too few outputs to fill the GPU
  columns = (not nested and outs > 1 and red >= SPLIT_MIN_RED and outs < SPLIT_TARGET_BLOCKS * BLOCK
             and all(_mostly_contiguous(a.src[0], n.outs[-1]) for a in accs)
             # of the loads that vary with the column, more walk the columns than the rows: a layernorm-weight
             # gradient also reads per-row statistics (mean, rstd), contiguous along the rows but the same for every
             # column (a cached broadcast), so they do not count
             and all(_contiguous_loads(a.src[0], n.outs[-1], among=n.outs[-1])
                     > _contiguous_loads(a.src[0], a.src[-1], among=n.outs[-1]) for a in accs))
  if columns:
    legal["split"] = lambda: _split(k, n, accs)
  warp_row = (row is not None and _bound(row) == outs and not nested and outs % WARP_ROWS == 0
              and outs >= SPLIT_TARGET_BLOCKS * WARP_ROWS and red <= WARP_ROW_MAX_RED)
  if warp_row:
    legal["warp_row"] = lambda: _warp_row(k, n, row, accs)
  gemm = match_gemm(k, n, accs, arch, sms)
  if gemm is not None:
    legal["gemm"] = lambda: gemm
  if (seed := os.environ.get("UC_OPT_FUZZ")) is not None:
    choice = random.Random(int(seed)).choice(sorted(legal))
    if n.side and choice not in ("split", "map"):         # those two write side stores; the rest need a map for them
      rest = legal[choice]() if choice == "gemm" else optimize_kernel_gpu(replace(k, side=()), arch, sms)
      return replace(rest, launches=_side_map(k).launches + rest.launches, kind=choice)
    return replace(legal[choice](), kind=choice)

  if gemm is not None:
    g = gemm_plan(gemm)
    return replace(gemm, kind=f"gemm {'bf16x6' if g.f32_terms > 1 else g.half or 'f32'}")
  if columns and (row is None or _bound(row) == outs):
    return replace(_split(k, n, accs), kind="split+store" if n.side else "split")
  if n.side:                     # only `split` writes side stores: store them with their own map, then map the rest
    side_prog = _side_map(k)
    rest = optimize_kernel_gpu(replace(k, side=()), arch, sms)
    return replace(rest, launches=side_prog.launches + rest.launches)
  if row is None:
    return replace(_map(k, n), kind="map+reduce")
  if _bound(row) < outs:                                   # inner loops reuse the reductions: map would recompute them
    return replace(_row(k, n, row, accs), kind="row")
  if outs == 1:
    if red >= TWO_STAGE_MIN and not nested:
      return replace(_two_stage(k, n, accs), kind="two_stage")
    return replace(_row(k, n, row, accs), kind="row")
  last = [a.src[-1] for a in accs]
  along = red >= 64 and any(_reads_contiguously(a.src[0], r) for a, r in zip(accs, last))
  if along and warp_row:
    return replace(_warp_row(k, n, row, accs), kind="warp_row")
  if along or (outs < 2048 and red >= 64):
    return replace(_row(k, n, row, accs), kind="row")
  return replace(_map(k, n), kind="map+reduce")
