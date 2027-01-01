"""Weeks 4–5: Stage 1 tensor graph -> Stage 4 Kernels via rangeify, reductions & movement ops.

Materialization policy (<= 20 lines):
  * Every `Ops.TENSOR` literal becomes a host-resident `BufferAlloc` (0 kernel launches).
  * A node is materialized into its own `BufferAlloc` + `Kernel` iff:
      1. It is `Ops.CONTIGUOUS` (explicit kernel boundary), OR
      2. It is a non-empty `Ops.REDUCE` whose result is either used more than once, or feeds
         (directly or through pointwise elementwise ops) an `EXPAND`/`RESHAPE`/`PERMUTE`/`PAD`/
         `SHRINK`/`FLIP`/`INDEX`/another `REDUCE`. Single-use pointwise epilogues (`avgpool`,
         `logsumexp`, `matmul + bias + relu`) fuse cleanly into the reduction kernel!
  * All movement ops (`expand`, `reshape`, `permute`, `pad`, `shrink`, `flip`) and elementwise ops
    are completely free: lowered as affine index expressions and sound `WHERE` guards on `PAD`.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
import itertools
import math
import os
import sys
import numpy as np
from uc.dtype import dtypes
from uc.errors import AssertFailure, CompileError
from uc.ir import BufferAlloc, ExecScope, MemSpace
from uc.linearize import (
  AccumStmt, AssertCloseStmt, AssertStmt, ComputeStmt, IfStmt, Kernel,
  LoadStmt, LoopStmt, ReduceStmt, ScatterAddStmt, StoreStmt, ZeroStmt,
)
from uc.parse import Check, shape_of
from uc.symbolic import I32_MAX, I32_MIN, simplify
from uc.uop import ALU1_OPS, ALU2_OPS, Ops, UOp
from uc.verify import verify_kernel, verify_stage1

_RED_INIT = {
  ("add", dtypes.i32): 0,
  ("add", dtypes.i64): 0,
  ("add", dtypes.u32): 0,
  ("add", dtypes.u16): 0,
  ("add", dtypes.u8): 0,
  ("add", dtypes.i8): 0,
  ("add", dtypes.f16): 0.0,
  ("add", dtypes.f32): 0.0,
  ("mul", dtypes.i32): 1,
  ("mul", dtypes.i64): 1,
  ("mul", dtypes.u32): 1,
  ("mul", dtypes.u16): 1,
  ("mul", dtypes.u8): 1,
  ("mul", dtypes.i8): 1,
  ("mul", dtypes.f16): 1.0,
  ("mul", dtypes.f32): 1.0,
  ("max", dtypes.i32): I32_MIN,
  ("max", dtypes.i64): -(1 << 63),
  ("max", dtypes.i8): -128,
  ("max", dtypes.u8): 0,
  ("max", dtypes.u16): 0,
  ("max", dtypes.u32): 0,
  ("max", dtypes.f16): float("-inf"),
  ("max", dtypes.f32): float("-inf"),
  ("min", dtypes.i32): I32_MAX,
  ("min", dtypes.i64): (1 << 63) - 1,
  ("min", dtypes.i8): 127,
  ("min", dtypes.u8): 255,
  ("min", dtypes.u16): 65535,
  ("min", dtypes.u32): (1 << 32) - 1,
  ("min", dtypes.f16): float("inf"),
  ("min", dtypes.f32): float("inf"),
}


def zero_const(dt) -> UOp:
  if dt.is_float and dt != dtypes.bf16:
    return UOp.const(dt, 0.0)
  if dt == dtypes.bool:
    return UOp.const(dt, False)
  return UOp.const(dt, 0)


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
  if not shape:
    return ()
  out = [1] * len(shape)
  for i in range(len(shape) - 2, -1, -1):
    out[i] = out[i + 1] * shape[i + 1]
  return tuple(out)


def _c_i32(v: int) -> UOp:
  return UOp.const(dtypes.i32, v)


def _flat_index(idxs: tuple[UOp, ...], shape: tuple[int, ...]) -> UOp:
  if not shape:
    return _c_i32(0)
  st = _strides(shape)
  terms: list[UOp] = []
  for idx, s in zip(idxs, st):
    t = idx if s == 1 else UOp(Ops.MUL, dtypes.i32, (idx, _c_i32(s)))
    terms.append(t)
  acc = terms[0]
  for t in terms[1:]:
    acc = UOp(Ops.ADD, dtypes.i32, (acc, t))
  return simplify(acc)


def _unravel_index(flat: UOp, shape: tuple[int, ...]) -> tuple[UOp, ...]:
  if not shape:
    return ()
  st = _strides(shape)
  coords: list[UOp] = []
  for d, (dim, s) in enumerate(zip(shape, st)):
    if dim == 1:
      coords.append(_c_i32(0))
      continue
    q = flat if s == 1 else UOp(Ops.DIV, dtypes.i32, (flat, _c_i32(s)))
    c = q if d == 0 else UOp(Ops.MOD, dtypes.i32, (q, _c_i32(dim)))
    coords.append(simplify(c))
  return tuple(coords)


@dataclass
class _ReduceInfo:
  acc_uop: UOp
  rop: str
  init: UOp
  red_ranges: tuple[UOp, ...]
  val: UOp
  # side stores run inside the reduction's loop, once per element: (alloc, idx, val, cond or None).  A column sum
  # that also writes the value it sums (uc.schedule._fuse_column_sum_stores) computes that value once.
  side: tuple = ()


@dataclass
class _KernelCtx:
  buf_allocs: dict[UOp, BufferAlloc]
  param_uops: dict[int, UOp] = field(default_factory=dict)
  params: list[BufferAlloc] = field(default_factory=list)
  range_ctr: object = field(default_factory=itertools.count)
  acc_ctr: object = field(default_factory=itertools.count)
  memo: dict[tuple[UOp, tuple[UOp, ...]], UOp] = field(default_factory=dict)
  reduces: list[_ReduceInfo] = field(default_factory=list)

  def param_for(self, alloc: BufferAlloc) -> UOp:
    if alloc.id not in self.param_uops:
      self.params.append(alloc)
      self.param_uops[alloc.id] = UOp(Ops.PARAM, alloc.dtype, (), (alloc.id, alloc.size))
    return self.param_uops[alloc.id]

  def new_range(self, bound: int) -> UOp:
    rid = next(self.range_ctr)
    return UOp(Ops.RANGE, dtypes.i32, (), (bound, rid, ExecScope.SERIAL))


def _onehot_pick(u: UOp, inner: tuple, red_ranges: tuple, red_dims: list, axes: tuple, ctx, mat_set) -> UOp | None:
  """sum over r of where(r == e, x(r), 0), e not depending on r, is where(0 <= e < D, x(e), 0): one read instead of
  a pass over the axis (and sum of -where(..) its negation).  Cross-entropy's one-hot pick of the target logit (whose gradient stays elementwise, where a
  gather's would be a scatter)."""
  w = u.src[0]
  neg = w.op is Ops.NEG and w.src[0].op is Ops.WHERE      # sum of -where(..): log_softmax's backward, sum of the gradient
  if neg:
    w = w.src[0]
  if u.arg[0] != "add" or len(axes) != 1 or w.op is not Ops.WHERE:
    return None
  r, D = red_ranges[0], red_dims[0]
  zero = simplify(_lower_expr(w.src[2], inner, ctx, mat_set))
  cond = simplify(_lower_expr(w.src[0], inner, ctx, mat_set))
  if zero.op is not Ops.CONST or zero.arg != 0 or cond.op is not Ops.CMPEQ:
    return None
  a, b = cond.src
  e = b if a is r else a if b is r else None
  if e is None or r in free_ranges(e) or e.dtype != dtypes.i32:
    return None
  ec = simplify(UOp(Ops.MAX, dtypes.i32, (_c_i32(0), UOp(Ops.MIN, dtypes.i32, (e, _c_i32(D - 1))))))
  at = tuple(ec if x is r else x for x in inner)
  x = _lower_expr(w.src[1], at, ctx, mat_set)
  inside = UOp(Ops.AND, dtypes.bool, (UOp(Ops.CMPLT, dtypes.bool, (e, _c_i32(D))),
                                      UOp(Ops.NOT, dtypes.bool, (UOp(Ops.CMPLT, dtypes.bool, (e, _c_i32(0))),))))
  out = UOp(Ops.WHERE, u.dtype, (simplify(inside), x if x.dtype == u.dtype else UOp(Ops.CAST, u.dtype, (x,)), UOp.const(u.dtype, 0)))
  return UOp(Ops.NEG, u.dtype, (out,)) if neg else out


def _lower_expr(u: UOp, idxs: tuple[UOp, ...], ctx: _KernelCtx, mat_set: set[UOp]) -> UOp:
  key = (u, idxs)
  if key in ctx.memo:
    return ctx.memo[key]

  res: UOp
  if u in mat_set or u.op is Ops.TENSOR:
    alloc = ctx.buf_allocs[u]
    p = ctx.param_for(alloc)
    s = shape_of(u)
    flat = _flat_index(idxs, s)
    res = UOp(Ops.LOAD, u.dtype, (p, flat))
  elif u.op is Ops.CONST:
    res = u
  elif u.op is Ops.IOTA:
    res = idxs[u.arg[1]]
  elif u.op is Ops.CONTIGUOUS or u.op is Ops.DETACH:
    # Unmaterialized contiguous/detach: pass straight through
    res = _lower_expr(u.src[0], idxs, ctx, mat_set)
  elif u.op is Ops.GATHER:
    src, idx = u.src
    axis = int(u.arg)
    S = shape_of(src)
    idx_s = shape_of(idx)
    idx_r = len(idx_s)
    pre = idxs[:axis]
    mid = idxs[axis:axis + idx_r]
    post = idxs[axis + idx_r:]
    D = S[axis]
    k = _lower_expr(idx, mid, ctx, mat_set)
    k_i32 = k if k.dtype == dtypes.i32 else simplify(UOp(Ops.CAST, dtypes.i32, (k,)))
    k_norm = simplify(UOp(
      Ops.WHERE, dtypes.i32,
      (UOp(Ops.CMPLT, dtypes.bool, (k_i32, _c_i32(0))), UOp(Ops.ADD, dtypes.i32, (k_i32, _c_i32(D))), k_i32),
    ))
    k_clamped = simplify(UOp(
      Ops.MAX, dtypes.i32, (_c_i32(0), UOp(Ops.MIN, dtypes.i32, (k_norm, _c_i32(D - 1)))),
    ))
    res = _lower_expr(src, (*pre, k_clamped, *post), ctx, mat_set)
  elif u.op is Ops.INDEX:
    static_idxs = tuple(_c_i32(i) for i in u.arg)
    res = _lower_expr(u.src[0], static_idxs, ctx, mat_set)
  elif u.op is Ops.EXPAND:
    xs = shape_of(u.src[0])
    if xs == ():
      res = _lower_expr(u.src[0], (), ctx, mat_set)
    else:
      inner_idxs = tuple(_c_i32(0) if xs[d] == 1 else idxs[d] for d in range(len(xs)))
      res = _lower_expr(u.src[0], inner_idxs, ctx, mat_set)
  elif u.op is Ops.RESHAPE:
    out_s = shape_of(u)
    in_s = shape_of(u.src[0])
    flat = _flat_index(idxs, out_s)
    inner_idxs = _unravel_index(flat, in_s)
    res = _lower_expr(u.src[0], inner_idxs, ctx, mat_set)
  elif u.op is Ops.PERMUTE:
    perm = u.arg
    inner_idxs = [None] * len(perm)
    for d, p in enumerate(perm):
      inner_idxs[p] = idxs[d]
    res = _lower_expr(u.src[0], tuple(inner_idxs), ctx, mat_set)
  elif u.op is Ops.SHRINK:
    inner_idxs = tuple(simplify(UOp(Ops.ADD, dtypes.i32, (idxs[d], _c_i32(s)))) for d, (s, _) in enumerate(u.arg))
    res = _lower_expr(u.src[0], inner_idxs, ctx, mat_set)
  elif u.op is Ops.FLIP:
    s = shape_of(u)
    aset = set(u.arg)
    inner_idxs = tuple(
      simplify(UOp(Ops.SUB, dtypes.i32, (_c_i32(s[d] - 1), idxs[d]))) if d in aset else idxs[d]
      for d in range(len(s))
    )
    res = _lower_expr(u.src[0], inner_idxs, ctx, mat_set)
  elif u.op is Ops.PAD:
    # Sound PAD lowering: wrap the pad node itself in WHERE(valid, inner, 0) with clamped inner indices.
    xs = shape_of(u.src[0])
    zero = zero_const(u.dtype)
    if any(d == 0 for d in xs):
      res = zero
    else:
      valid = UOp.const(dtypes.bool, True)
      inner_idxs = []
      for d, ((b, e), dim) in enumerate(zip(u.arg, xs)):
        if b == 0 and e == 0:
          inner_idxs.append(idxs[d])
        else:
          c_lo = simplify(UOp(Ops.NOT, dtypes.bool, (UOp(Ops.CMPLT, dtypes.bool, (idxs[d], _c_i32(b))),)))
          c_hi = simplify(UOp(Ops.CMPLT, dtypes.bool, (idxs[d], _c_i32(b + dim))))
          valid = simplify(UOp(Ops.AND, dtypes.bool, (valid, simplify(UOp(Ops.AND, dtypes.bool, (c_lo, c_hi))))))
          shifted = simplify(UOp(Ops.SUB, dtypes.i32, (idxs[d], _c_i32(b))))
          clamped = simplify(UOp(Ops.MAX, dtypes.i32, (_c_i32(0), UOp(Ops.MIN, dtypes.i32, (shifted, _c_i32(dim - 1))))))
          inner_idxs.append(clamped)
      if valid.op is Ops.CONST and valid.arg is False:
        res = zero
      else:
        inner = _lower_expr(u.src[0], tuple(inner_idxs), ctx, mat_set)
        if valid.op is Ops.CONST and valid.arg is True:
          res = inner
        else:
          res = simplify(UOp(Ops.WHERE, u.dtype, (valid, inner, zero)))
  elif u.op is Ops.REDUCE:
    rop, axes = u.arg
    if not axes:
      res = _lower_expr(u.src[0], idxs, ctx, mat_set)
    else:
      xs = shape_of(u.src[0])
      red_dims = [xs[a] for a in axes]
      init_val = _RED_INIT[(rop, u.dtype)]
      if any(d == 0 for d in red_dims):
        res = UOp.const(u.dtype, init_val)
      else:
        red_ranges = tuple(ctx.new_range(d) for d in red_dims)
        axes_set = set(axes)
        inner_list = []
        oi = ri = 0
        for d in range(len(xs)):
          if d in axes_set:
            inner_list.append(red_ranges[ri])
            ri += 1
          else:
            inner_list.append(idxs[oi])
            oi += 1
        pick = _onehot_pick(u, tuple(inner_list), red_ranges, red_dims, axes, ctx, mat_set)
        if pick is not None:
          ctx.memo[key] = pick
          return pick
        val = simplify(_lower_expr(u.src[0], tuple(inner_list), ctx, mat_set))
        init_c = UOp.const(u.dtype, init_val)
        aid = next(ctx.acc_ctr)
        acc_uop = UOp(Ops.ACC, u.dtype, (val, *red_ranges), (rop, aid))
        ctx.reduces.append(_ReduceInfo(acc_uop, rop, init_c, red_ranges, val))
        res = acc_uop
  elif u.op in ALU1_OPS or u.op in ALU2_OPS or u.op in (Ops.CAST, Ops.WHERE):
    lsrc = tuple(_lower_expr(s, idxs, ctx, mat_set) for s in u.src)
    node = UOp(u.op, u.dtype, lsrc, u.arg)
    if all(s.op is Ops.CONST for s in lsrc) or u.dtype == dtypes.i32 or u.dtype == dtypes.bool:
      res = simplify(node)
    else:
      res = node
  else:
    raise CompileError(f"rangeify: unsupported Stage 1 op {u.op.name}")

  ctx.memo[key] = res
  return res


def free_ranges(root: UOp, memo: dict[UOp, frozenset[UOp]] | None = None) -> frozenset[UOp]:
  """RANGEs `root` varies with.  An ACC closes over its own reduction ranges."""
  memo = {} if memo is None else memo
  stack: list[tuple[UOp, bool]] = [(root, False)]
  while stack:
    n, expanded = stack.pop()
    if n in memo:
      continue
    if n.op is Ops.RANGE:
      memo[n] = frozenset((n,))
    elif not expanded:
      stack.append((n, True))
      stack.extend((s, False) for s in n.src if s not in memo)
    elif n.op is Ops.ACC:
      memo[n] = memo[n.src[0]] - frozenset(n.src[1:])
    else:
      memo[n] = frozenset().union(*(memo[s] for s in n.src))
  return memo[root]


def _invariant_accs(acc: UOp) -> list[UOp]:
  """Reductions read by `acc`'s body that don't vary with `acc`'s own loops."""
  own, memo = set(acc.src[1:]), {}
  out, seen, stack = [], set(), [acc.src[0]]
  while stack:
    n = stack.pop()
    if n in seen:
      continue
    seen.add(n)
    if n.op is Ops.ACC and not (free_ranges(n, memo) & own):
      out.append(n)
      continue
    stack.extend(n.src)
  return sorted(out, key=lambda u: u._id)


def _build_kernel(name: str, out_ranges: tuple[UOp, ...], roots: list[UOp],
                  ctx: _KernelCtx, emit_tail, extra_params: list[BufferAlloc] = (), level_tails: dict | None = None) -> Kernel:
  """Build a structured LoopStmt kernel with LICM and register-space ReduceStmts.  level_tails: {depth: () -> stmts}
  placed after the loops nested inside out_ranges[depth] (once per iteration of that range, not of the inner ones)."""
  for p in extra_params:
    ctx.param_for(p)
  alloc_by_param = {ctx.param_for(a): a for a in ctx.params}
  red_by_acc: dict[UOp, _ReduceInfo] = {ri.acc_uop: ri for ri in ctx.reduces}

  def build_nested_block(expr_roots: list[UOp], scope_ranges: tuple[UOp, ...],
                         outer_emitted: set[UOp], tail_fn) -> list:
    """Emit all nodes needed by `expr_roots` across `scope_ranges`, hoisting invariants by depth."""
    needed: set[UOp] = set()
    stack: list[UOp] = list(expr_roots)
    while stack:
      x = stack.pop()
      if x in needed or x in outer_emitted or x.op in (Ops.CONST, Ops.RANGE, Ops.PARAM):
        continue
      needed.add(x)
      if x.op is Ops.ACC:
        # Don't descend into the reduction's own body here: it emits as its own ReduceStmt.  But a reduction it
        # reads that doesn't vary with its loops is invariant: compute it first, once, in this block.
        stack.extend(_invariant_accs(x))
        continue
      if x.op is Ops.LOAD:
        stack.append(x.src[1])
      else:
        stack.extend(x.src)

    depth_of = {r: i for i, r in enumerate(scope_ranges)}
    req_depth: dict[UOp, int] = {}

    def node_depth(u: UOp) -> int:
      if u in req_depth:
        return req_depth[u]
      if u in outer_emitted or u.op in (Ops.CONST, Ops.PARAM):
        return -1
      if u.op is Ops.RANGE:
        return depth_of.get(u, -1)
      if u.op is Ops.ACC:
        ri = red_by_acc[u]
        red_set = set(ri.red_ranges)
        # Depth is max depth of any free non-reduction range inside the reduction's value.
        seen: set[UOp] = set()
        stk = [ri.val]
        d = -1
        while stk:
          n = stk.pop()
          if n in seen or n in outer_emitted or n in red_set:
            continue
          seen.add(n)
          if n.op is Ops.RANGE:
            d = max(d, depth_of.get(n, -1))
          elif n.op is Ops.ACC:
            ri2 = red_by_acc[n]
            stk.append(ri2.val)
          elif n.op is Ops.LOAD:
            stk.append(n.src[1])
          elif n.op not in (Ops.CONST, Ops.PARAM):
            stk.extend(n.src)
        req_depth[u] = d
        return d
      srcs = (u.src[1],) if u.op is Ops.LOAD else u.src
      d = max((node_depth(s) for s in srcs), default=-1)
      req_depth[u] = d
      return d

    for x in needed:
      node_depth(x)

    by_d: dict[int, list[UOp]] = {d: [] for d in range(-1, len(scope_ranges))}
    for x in needed:
      by_d[req_depth[x]].append(x)

    def emit_items(items: list[UOp], out_list: list, env_em: set[UOp]):
      iset = set(items)
      indeg = {x: 0 for x in items}
      users: dict[UOp, list[UOp]] = {x: [] for x in items}
      for x in items:
        if x.op is Ops.ACC:
          srcs = _invariant_accs(x)
        else:
          srcs = (x.src[1],) if x.op is Ops.LOAD else x.src
        for s in srcs:
          if s in iset:
            users[s].append(x)
            indeg[x] += 1
      q = deque(sorted((x for x, k in indeg.items() if k == 0), key=lambda u: u._id))
      while q:
        nd = q.popleft()
        if nd not in env_em:
          if nd.op is Ops.LOAD:
            out_list.append(LoadStmt(nd, alloc_by_param[nd.src[0]], nd.src[1]))
          elif nd.op is Ops.ACC:
            ri = red_by_acc[nd]
            side_roots = [x for (_, i, v, c) in ri.side for x in (i, v) + ((c,) if c is not None else ())]
            def tail(ri=ri):
              out = [AccumStmt(ri.acc_uop, ri.rop, ri.val)]
              for alloc, i, v, c in ri.side:
                st = StoreStmt(alloc, i, v)
                out.append(st if c is None else IfStmt(c, [st]))
              return out
            rbody = build_nested_block([ri.val] + side_roots, ri.red_ranges, set(env_em), tail)
            out_list.append(ReduceStmt(ri.acc_uop, ri.init, rbody))
          else:
            out_list.append(ComputeStmt(nd))
          env_em.add(nd)
        for v in sorted(users[nd], key=lambda u: u._id):
          indeg[v] -= 1
          if indeg[v] == 0:
            q.append(v)

    top_stmts: list = []
    cur_em = set(outer_emitted)
    emit_items(by_d[-1], top_stmts, cur_em)

    def build_level(d: int, env_em: set[UOp]) -> list:
      r = scope_ranges[d]
      inner_em = set(env_em)
      stmts: list = []
      emit_items(by_d[d], stmts, inner_em)
      if d + 1 < len(scope_ranges):
        stmts.extend(build_level(d + 1, inner_em))
      else:
        stmts.extend(tail_fn())
      if level_tails and tail_fn is emit_tail and d in level_tails:
        stmts.extend(level_tails[d]())
      return [LoopStmt(r, r.arg[0], r.arg[2], stmts)]

    if scope_ranges:
      top_stmts.extend(build_level(0, cur_em))
    else:
      top_stmts.extend(tail_fn())
    return top_stmts

  body = build_nested_block(roots, out_ranges, set(), emit_tail)
  k = Kernel(name=name, params=list(ctx.params), body=body)
  verify_kernel(k)
  if int(os.environ.get("DEBUG", "0")) >= 1:
    print(f"=== DEBUG=1 {k.name} ===", file=sys.stderr)
    print(k.render(), file=sys.stderr)
  return k


def build_scatter_add_kernel(name: str, node: UOp, out_alloc: BufferAlloc,
                             buf_allocs: dict[UOp, BufferAlloc], mat_nodes: set[UOp]) -> Kernel:
  """Build a kernel that zeros out_alloc and scatters val into out_alloc along axis."""
  idx_u, val_u = node.src
  src_shape, axis = node.arg
  axis = int(axis)
  val_shape = shape_of(val_u)
  idx_shape = shape_of(idx_u)
  idx_r = len(idx_shape)
  D = src_shape[axis]
  ctx = _KernelCtx(buf_allocs=buf_allocs)
  out_ranges = tuple(ctx.new_range(d) for d in val_shape)
  pre = out_ranges[:axis]
  mid = out_ranges[axis:axis + idx_r]
  post = out_ranges[axis + idx_r:]
  k = _lower_expr(idx_u, mid, ctx, mat_nodes)
  k_i32 = k if k.dtype == dtypes.i32 else simplify(UOp(Ops.CAST, dtypes.i32, (k,)))
  k_norm = simplify(UOp(
    Ops.WHERE, dtypes.i32,
    (UOp(Ops.CMPLT, dtypes.bool, (k_i32, _c_i32(0))), UOp(Ops.ADD, dtypes.i32, (k_i32, _c_i32(D))), k_i32),
  ))
  k_clamped = simplify(UOp(
    Ops.MAX, dtypes.i32, (_c_i32(0), UOp(Ops.MIN, dtypes.i32, (k_norm, _c_i32(D - 1)))),
  ))
  flat_dst = _flat_index((*pre, k_clamped, *post), src_shape)
  val = simplify(_lower_expr(val_u, out_ranges, ctx, mat_nodes))
  k_inner = _build_kernel(
    name, out_ranges, [val, flat_dst], ctx,
    lambda: [ScatterAddStmt(out_alloc, flat_dst, val)],
    extra_params=[out_alloc],
  )
  # Prepend ZeroStmt so output buffer starts at zero
  k_full = Kernel(name=name, params=k_inner.params, body=[ZeroStmt(out_alloc), *k_inner.body])
  verify_kernel(k_full)
  return k_full


def _tensor_consumers(checks: list[Check]) -> tuple[set[UOp], dict[UOp, int]]:
  """Return (all_reachable_nodes, non_check_tensor_consumer_counts)."""
  roots = [a for c in checks for a in c.args]
  seen: set[UOp] = set()
  stack = list(roots)
  counts: dict[UOp, int] = {}
  while stack:
    n = stack.pop()
    if n in seen:
      continue
    seen.add(n)
    for s in n.src:
      counts[s] = counts.get(s, 0) + 1
      stack.append(s)
  return seen, counts


def _launch_kernel(k: Kernel, bufs: dict[int, np.ndarray], backend: str) -> None:
  if backend == "interp":
    from uc.interp import run_kernel_interp
    run_kernel_interp(k, bufs)
  elif backend == "cuda":
    from uc.runtime import cuda
    ck = cuda.compile_kernel(k, "CUDA")
    arrays = {p.id: cuda.upload(bufs[p.id], "CUDA") for p in k.params}
    cuda.exec_kernel(ck, arrays)
    for i, a in arrays.items():
      bufs[i] = cuda.download(a)
  else:
    from uc.runtime.cpu import run_kernel_c
    run_kernel_c(k, bufs)


def _verdict(chk: Check, args: tuple[UOp, ...]) -> UOp:
  """The check as a bool expression, for kernels that can't stop the program (same rules as uc_isclose in C)."""
  op = lambda o, *src: UOp(o, dtypes.bool if o in (Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE, Ops.AND, Ops.OR) else dtypes.f32, src)
  if len(args) == 1:
    return args[0]
  a, b = args
  same = op(Ops.CMPEQ, a, b)
  if a.dtype == dtypes.f32:
    same = op(Ops.OR, same, op(Ops.AND, op(Ops.CMPNE, a, a), op(Ops.CMPNE, b, b)))
  if chk.op == "assert":
    return same
  f32 = lambda v: UOp.const(dtypes.f32, v)
  mag = lambda x: op(Ops.MAX, x, op(Ops.NEG, x))
  diff, tol = mag(op(Ops.SUB, a, b)), op(Ops.ADD, f32(chk.kw.get("atol", 1e-5)), op(Ops.MUL, f32(chk.kw.get("rtol", 1e-5)), mag(b)))
  close = op(Ops.OR, op(Ops.CMPLT, diff, tol), op(Ops.CMPEQ, diff, tol))
  both_inf = op(Ops.AND, op(Ops.CMPEQ, mag(a), f32(math.inf)), op(Ops.CMPEQ, mag(b), f32(math.inf)))
  return op(Ops.OR, same, op(Ops.AND, close, op(Ops.CMPEQ, both_inf, UOp.const(dtypes.bool, False))))


def _check_host_arrays(chk: Check, vals: list[np.ndarray]) -> None:
  if chk.op == "assert":
    if len(vals) == 1:
      if not bool(np.all(vals[0])):
        raise AssertFailure(f"line {chk.line}: assert failed")
    else:
      ok = np.array_equal(vals[0], vals[1], equal_nan=(chk.args[0].dtype == dtypes.f32))
      if not ok:
        raise AssertFailure(f"line {chk.line}: assert failed")
  else:
    atol = chk.kw.get("atol", 1e-5)
    rtol = chk.kw.get("rtol", 1e-5)
    with np.errstate(all="ignore"):
      ok = bool(np.all(np.abs(vals[0] - vals[1]) <= atol + rtol * np.abs(vals[1]))) or bool(
        np.allclose(vals[0], vals[1], rtol=rtol, atol=atol, equal_nan=True)
      )
    if not ok:
      raise AssertFailure(f"line {chk.line}: assertclose failed (atol={atol}, rtol={rtol})")


def _can_eval_host_scalar(u: UOp, mat_nodes: set[UOp]) -> bool:
  """True iff u is a scalar expression over only CONST, TENSOR, or already-materialized buffers."""
  if shape_of(u) != ():
    return False
  seen: set[UOp] = set()
  stack = [u]
  while stack:
    n = stack.pop()
    if n in seen:
      continue
    seen.add(n)
    if n.op in (Ops.CONST, Ops.TENSOR) or n in mat_nodes:
      continue
    if n.op in ALU1_OPS or n.op in ALU2_OPS or n.op in (Ops.CAST, Ops.WHERE):
      if any(shape_of(s) != () for s in n.src):
        return False
      stack.extend(n.src)
      continue
    return False
  return True


def _eval_host_scalar(u: UOp, buf_allocs: dict[UOp, BufferAlloc], bufs: dict[int, np.ndarray],
                      mat_nodes: set[UOp]) -> np.ndarray:
  from uc.symbolic import exec_alu, exec_cast
  memo: dict[UOp, object] = {}
  stack: list[tuple[UOp, bool]] = [(u, False)]
  while stack:
    n, exp = stack.pop()
    if n in memo:
      continue
    if n.op is Ops.CONST:
      memo[n] = n.arg
      continue
    if n.op is Ops.TENSOR or n in mat_nodes:
      raw = bufs[buf_allocs[n].id][0]
      memo[n] = raw.item() if hasattr(raw, "item") else raw
      continue
    if exp:
      if n.op is Ops.CAST:
        memo[n] = exec_cast(n.src[0].dtype, n.dtype, memo[n.src[0]])
      elif n.op is Ops.WHERE:
        memo[n] = memo[n.src[1]] if memo[n.src[0]] else memo[n.src[2]]
      else:
        memo[n] = exec_alu(n.op, n.src[0].dtype, tuple(memo[s] for s in n.src))
      continue
    stack.append((n, True))
    for s in reversed(n.src):
      if s not in memo:
        stack.append((s, False))
  return np.array(memo[u], dtype=u.dtype.np)


def run_tensor_program(checks: list[Check], backend: str) -> int:
  """Compile and run a Stage 1 tensor program (Weeks 4–5). Returns number of kernels launched."""
  verify_stage1([a for c in checks for a in c.args])
  nodes, consumer_counts = _tensor_consumers(checks)

  # Apply materialization policy (with single-use pointwise epilogue fusion)
  users_of: dict[UOp, list[UOp]] = {}
  for n in nodes:
    for s in n.src:
      users_of.setdefault(s, []).append(n)
  check_roots = {a for c in checks for a in c.args}

  def _needs_mat_reduce(r: UOp) -> bool:
    """True if reduce `r` cannot be safely epilogue-fused into a single output kernel."""
    seen_fw: set[UOp] = set()
    stk = list(users_of.get(r, ()))
    if r in check_roots and stk:
      return True
    hit_checks: set[UOp] = set()
    while stk:
      u = stk.pop()
      if u in seen_fw:
        continue
      seen_fw.add(u)
      if u.op not in ALU1_OPS and u.op not in ALU2_OPS and u.op not in (Ops.CAST, Ops.WHERE, Ops.RESHAPE, Ops.PERMUTE, Ops.FLIP, Ops.SHRINK):
        return True
      if u in check_roots:
        hit_checks.add(u)
        if len(hit_checks) > 1 or users_of.get(u):
          return True
      stk.extend(users_of.get(u, ()))
    return False

  mat_nodes: set[UOp] = set()
  for n in nodes:
    if n.op is Ops.CONTIGUOUS:
      mat_nodes.add(n)
    elif n.op is Ops.REDUCE and len(n.arg[1]) > 0 and _needs_mat_reduce(n):
      mat_nodes.add(n)

  # Allocate host buffers for TENSOR literals and materialized nodes
  alloc_ctr = itertools.count()
  buf_allocs: dict[UOp, BufferAlloc] = {}
  bufs: dict[int, np.ndarray] = {}

  for n in sorted(nodes, key=lambda u: u._id):
    if n.op is Ops.TENSOR:
      shape, flat = n.arg
      size = max(1, math.prod(shape))
      a = BufferAlloc(next(alloc_ctr), size, n.dtype, device="CPU:0", space=MemSpace.GLOBAL)
      buf_allocs[n] = a
      bufs[a.id] = np.array(flat, dtype=n.dtype.np)
    elif n in mat_nodes:
      shape = shape_of(n)
      size = math.prod(shape)
      a = BufferAlloc(next(alloc_ctr), max(1, size), n.dtype, device="CPU:0", space=MemSpace.GLOBAL)
      buf_allocs[n] = a
      bufs[a.id] = np.zeros(max(1, size), dtype=n.dtype.np)

  # Topologically order materialized nodes by data dependencies (O(V+E))
  mat_list = sorted(mat_nodes, key=lambda u: u._id)
  mat_order: list[UOp] = []
  seen_m: set[UOp] = set()
  for m in mat_list:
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
      for s in reversed(nd.src):
        if s not in seen_m:
          stk.append((s, False))

  kernels_launched = 0

  # Execute materialized kernels
  for m in mat_order:
    shape = shape_of(m)
    if math.prod(shape) == 0:
      continue
    out_alloc = buf_allocs[m]
    ctx = _KernelCtx(buf_allocs=buf_allocs)
    out_ranges = tuple(ctx.new_range(d) for d in shape)
    # Exclude `m` itself when lowering its own body so we compute it instead of reading its empty output buffer!
    other_mats = mat_nodes - {m}
    src_to_lower = m.src[0] if m.op is Ops.CONTIGUOUS else m
    val = simplify(_lower_expr(src_to_lower, out_ranges, ctx, other_mats))
    out_p = ctx.param_for(out_alloc)
    flat_out = _flat_index(out_ranges, shape)
    k = _build_kernel(
      f"k_{kernels_launched}",
      out_ranges,
      [val, flat_out],
      ctx,
      lambda oa=out_alloc, fo=flat_out, v=val: [StoreStmt(oa, fo, v)],
      extra_params=[out_alloc],
    )
    _launch_kernel(k, bufs, backend)
    kernels_launched += 1

  # Execute checks (host-side when already materialized/literal, else fused kernel)
  for chk in checks:
    shape = shape_of(chk.args[0])
    if math.prod(shape) == 0:
      continue
    if all(_can_eval_host_scalar(a, mat_nodes) for a in chk.args):
      vals = [_eval_host_scalar(a, buf_allocs, bufs, mat_nodes) for a in chk.args]
      _check_host_arrays(chk, vals)
      continue
    if all(a.op in (Ops.CONST, Ops.TENSOR) or a in mat_nodes for a in chk.args):
      vals = []
      for a in chk.args:
        if a.op is Ops.CONST:
          vals.append(np.array(a.arg, dtype=a.dtype.np))
        else:
          vals.append(bufs[buf_allocs[a].id].reshape(shape))
      _check_host_arrays(chk, vals)
      continue

    ctx = _KernelCtx(buf_allocs=buf_allocs)
    out_ranges = tuple(ctx.new_range(d) for d in shape)
    largs = tuple(simplify(_lower_expr(a, out_ranges, ctx, mat_nodes)) for a in chk.args)

    def make_tail(c=chk, la=largs):
      if c.op == "assert":
        return [AssertStmt(la, c.line)]
      return [AssertCloseStmt(la[0], la[1], c.kw.get("atol", 1e-5), c.kw.get("rtol", 1e-5), c.line)]

    if backend == "cuda":       # a GPU kernel can't raise: it stores a verdict per element, and the host reads them
      ok = BufferAlloc(next(alloc_ctr), math.prod(shape), dtypes.bool)
      bufs[ok.id] = np.zeros(ok.size, dtype=np.bool_)
      store = StoreStmt(ok, _flat_index(out_ranges, shape), simplify(_verdict(chk, largs)))
      k = _build_kernel(f"k_assert_{kernels_launched}", out_ranges, [store.val, store.idx], ctx, lambda s=store: [s], extra_params=[ok])
    else:
      k = _build_kernel(f"k_assert_{kernels_launched}", out_ranges, list(largs), ctx, make_tail)
    _launch_kernel(k, bufs, backend)
    kernels_launched += 1
    if backend == "cuda" and not bufs[ok.id].all():
      raise AssertFailure(f"line {chk.line}: {chk.op} failed")

  return kernels_launched
