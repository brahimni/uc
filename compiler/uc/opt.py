"""Week 7: Stage 3 kernel optimizations as legality-checked rewrites on `Kernel`.

Actions: `split`, `reorder`, `unroll`, `upcast`, `parallel`, `parallel_reduce`, `reg_tile`.
Honours: `UC_OPT` (`0` disables all opts), `UC_OPT_FUZZ` (random legal sequence per seed), `UC_THREADS`.
"""
from __future__ import annotations
from dataclasses import replace
import itertools
import math
import os
import random
from uc.dtype import dtypes
from uc.ir import ExecScope
from uc.linearize import (
  AccumStmt, AssertCloseStmt, AssertStmt, ComputeStmt, IfStmt, Kernel,
  LoadStmt, LoopStmt, ParReducePlan, ReduceStmt, RegTilePlan, ScatterAddStmt,
  StoreStmt,
)
from uc.runtime.cpu import get_num_threads
from uc.symbolic import simplify
from uc.uop import Ops, UOp
from uc.verify import verify_kernel


class OptError(Exception):
  """Raised when a requested optimization rewrite is illegal on the given kernel."""


_opt_range_ctr = itertools.count(100000)


def _new_range(bound: int, scope: ExecScope = ExecScope.SERIAL) -> UOp:
  return UOp(Ops.RANGE, dtypes.i32, (), (bound, next(_opt_range_ctr), scope))


def _has_op(stmts: list, cls) -> bool:
  for st in stmts:
    if isinstance(st, cls):
      return True
    if isinstance(st, (LoopStmt, ReduceStmt, IfStmt)) and _has_op(st.body, cls):
      return True
  return False


def _outer_loop_chain(kernel: Kernel) -> tuple[list, list[LoopStmt], list]:
  """Extract (prefix_stmts, contiguous_outer_LoopStmt_chain, innermost_body).
  Allows pure LICM-hoisted ComputeStmt/LoadStmt between loop levels (placed into inner_prefix)."""
  prefix: list = []
  cur = kernel.body
  while cur and not isinstance(cur[0], LoopStmt):
    if isinstance(cur[0], (ComputeStmt, LoadStmt)):
      prefix.append(cur[0])
      cur = cur[1:]
    else:
      return prefix, [], list(cur)
  if len(cur) != 1 or not isinstance(cur[0], LoopStmt):
    return prefix, [], list(cur)

  loops: list[LoopStmt] = []
  hoisted: list = []
  body = cur
  while True:
    # Skip any LICM-hoisted scalar/load statements preceding a single nested LoopStmt
    pre: list = []
    rem = body
    while rem and not isinstance(rem[0], LoopStmt):
      if isinstance(rem[0], (ComputeStmt, LoadStmt)):
        pre.append(rem[0])
        rem = rem[1:]
      else:
        break
    if len(rem) == 1 and isinstance(rem[0], LoopStmt):
      if loops:
        hoisted.extend(pre)
      else:
        prefix.extend(pre)
      lp = rem[0]
      loops.append(lp)
      body = lp.body
    else:
      break
  return prefix, loops, hoisted + list(body)


def _outer_loop_chain_strict(kernel: Kernel) -> tuple[list, list[LoopStmt], list]:
  """Strict loop chain for reorder/split/unroll/upcast where inner body has no hoisted cross-level loads."""
  prefix: list = []
  cur = kernel.body
  while cur and not isinstance(cur[0], LoopStmt):
    if isinstance(cur[0], (ComputeStmt, LoadStmt)):
      prefix.append(cur[0])
      cur = cur[1:]
    else:
      return prefix, [], list(cur)
  if len(cur) != 1 or not isinstance(cur[0], LoopStmt):
    return prefix, [], list(cur)

  loops: list[LoopStmt] = []
  body = cur
  while len(body) == 1 and isinstance(body[0], LoopStmt):
    lp = body[0]
    loops.append(lp)
    body = lp.body
  return prefix, loops, list(body)


def _rebuild_chain(prefix: list, loops: list[LoopStmt], inner: list) -> list:
  cur = inner
  for lp in reversed(loops):
    cur = [LoopStmt(lp.range_uop, lp.bound, lp.scope, cur)]
  return prefix + cur


def _subst_uop(u: UOp, old: UOp, new: UOp, clamp_hi: int | None = None) -> UOp:
  if u is old:
    return new
  cache: dict[UOp, UOp] = {old: new}
  stack: list[tuple[UOp, bool]] = [(u, False)]
  while stack:
    node, exp = stack.pop()
    if node in cache:
      continue
    if exp:
      ns = tuple(cache[s] for s in node.src)
      rebuilt = node if all(a is b for a, b in zip(ns, node.src)) else UOp(node.op, node.dtype, ns, node.arg)
      cache[node] = simplify(rebuilt) if rebuilt.dtype == dtypes.i32 and rebuilt.op not in (Ops.RANGE, Ops.PARAM, Ops.LOAD, Ops.ACC) else rebuilt
      continue
    stack.append((node, True))
    if node.op is Ops.PARAM:
      cache[node] = node
      continue
    for s in reversed(node.src):
      if s not in cache:
        stack.append((s, False))
  res = cache[u]
  if clamp_hi is not None and res.dtype == dtypes.i32:
    res = simplify(UOp(Ops.MIN, dtypes.i32, (res, UOp.const(dtypes.i32, clamp_hi))))
  return res


def _subst_stmts(stmts: list, old: UOp, new: UOp, clamp_bound: int | None = None,
                 pre_emitted: set[UOp] | None = None) -> list:
  """Substitute `old -> new` inside statements, emitting any newly created intermediate ComputeStmts."""
  eff = new
  if clamp_bound is not None:
    eff = simplify(UOp(Ops.MIN, dtypes.i32, (new, UOp.const(dtypes.i32, clamp_bound - 1))))

  new_map: dict[UOp, UOp] = {old: eff}
  emitted: set[UOp] = set(pre_emitted) if pre_emitted else set()

  def ensure_def(u: UOp, out_list: list) -> None:
    if u in emitted or u.op in (Ops.CONST, Ops.RANGE, Ops.PARAM, Ops.LOAD, Ops.ACC):
      return
    for s in u.src:
      ensure_def(s, out_list)
    out_list.append(ComputeStmt(u))
    emitted.add(u)

  def rw(u: UOp) -> UOp:
    if u in new_map:
      return new_map[u]
    if u.op in (Ops.CONST, Ops.RANGE, Ops.PARAM, Ops.ACC):
      return u
    ns = tuple(rw(s) for s in u.src)
    if all(a is b for a, b in zip(ns, u.src)):
      return u
    r = UOp(u.op, u.dtype, ns, u.arg)
    if r.dtype == dtypes.i32 and r.op not in (Ops.LOAD, Ops.ACC):
      r = simplify(r)
    new_map[u] = r
    return r

  def walk(sl: list, scope_em: set[UOp]) -> list:
    out = []
    def edef(u: UOp):
      if u in scope_em or u.op in (Ops.CONST, Ops.RANGE, Ops.PARAM, Ops.LOAD, Ops.ACC):
        return
      for s in u.src:
        edef(s)
      out.append(ComputeStmt(u))
      scope_em.add(u)

    for st in sl:
      if isinstance(st, ComputeStmt):
        nu = rw(st.out)
        if nu.op is not Ops.CONST:
          edef(nu)
      elif isinstance(st, LoadStmt):
        nidx = rw(st.idx)
        edef(nidx)
        nout = UOp(Ops.LOAD, st.out.dtype, (st.out.src[0], nidx))
        new_map[st.out] = nout
        scope_em.add(nout)
        out.append(LoadStmt(nout, st.alloc, nidx))
      elif isinstance(st, StoreStmt):
        nidx = rw(st.idx)
        nval = rw(st.val)
        edef(nidx)
        edef(nval)
        out.append(StoreStmt(st.alloc, nidx, nval))
      elif isinstance(st, AccumStmt):
        nval = rw(st.val)
        edef(nval)
        # Never rename the accumulator identity `st.acc`
        out.append(AccumStmt(st.acc, st.rop, nval))
      elif isinstance(st, ReduceStmt):
        new_map[st.out] = st.out
        scope_em.add(st.out)
        # ReduceStmt does not open a C block, so share scope_em
        nbody = walk(st.body, scope_em)
        out.append(ReduceStmt(st.out, st.init, nbody))
      elif isinstance(st, LoopStmt):
        out.append(LoopStmt(st.range_uop, st.bound, st.scope, walk(st.body, set(scope_em))))
      elif isinstance(st, IfStmt):
        nc = rw(st.cond)
        edef(nc)
        out.append(IfStmt(nc, walk(st.body, set(scope_em))))
      elif isinstance(st, AssertStmt):
        na = tuple(rw(a) for a in st.args)
        for a in na:
          edef(a)
        out.append(AssertStmt(na, st.line))
      elif isinstance(st, AssertCloseStmt):
        na, nb = rw(st.a), rw(st.b)
        edef(na)
        edef(nb)
        out.append(AssertCloseStmt(na, nb, st.atol, st.rtol, st.line))
      else:
        out.append(st)
    return out

  return walk(stmts, set(emitted))


# ---------------------------------------------------------------------------
# Explicit, legality-checked optimization actions
# ---------------------------------------------------------------------------
def split(kernel: Kernel, loop_idx: int, factor: int) -> Kernel:
  """Split outer loop `loop_idx` by `factor` (tail-guarded if bound % factor != 0)."""
  if factor <= 1:
    raise OptError(f"split factor must be > 1, got {factor}")
  prefix, loops, inner = _outer_loop_chain_strict(kernel)
  if not (0 <= loop_idx < len(loops)):
    raise OptError(f"split loop_idx={loop_idx} out of range for {len(loops)} outer loops")
  lp = loops[loop_idx]
  if lp.scope is ExecScope.PARALLEL:
    raise OptError("cannot split an already-PARALLEL loop")
  if factor >= lp.bound:
    raise OptError(f"split factor {factor} must be < loop bound {lp.bound}")

  n_outer = (lp.bound + factor - 1) // factor
  r_o = _new_range(n_outer)
  r_i = _new_range(factor)
  expr = simplify(UOp(Ops.ADD, dtypes.i32, (UOp(Ops.MUL, dtypes.i32, (r_o, UOp.const(dtypes.i32, factor))), r_i)))
  has_tail = (lp.bound % factor) != 0

  # Rebuild inner body beneath lp
  mul_term = expr.src[0]
  sub_body = _rebuild_chain([], loops[loop_idx + 1:], inner)
  new_sub = _subst_stmts(sub_body, lp.range_uop, expr, clamp_bound=lp.bound if has_tail else None,
                         pre_emitted={mul_term, expr})
  pre = [ComputeStmt(mul_term), ComputeStmt(expr)]
  if has_tail:
    cond = UOp(Ops.CMPLT, dtypes.bool, (expr, UOp.const(dtypes.i32, lp.bound)))
    pre.append(ComputeStmt(cond))
    new_sub = pre + [IfStmt(cond, new_sub)]
  else:
    new_sub = pre + new_sub

  split_loops = [LoopStmt(r_o, n_outer, ExecScope.SERIAL, [LoopStmt(r_i, factor, ExecScope.SERIAL, new_sub)])]
  new_body = _rebuild_chain(prefix, loops[:loop_idx], split_loops)
  k2 = Kernel(kernel.name, kernel.params, new_body)
  verify_kernel(k2)
  return k2


def reorder(kernel: Kernel, order: tuple[int, ...]) -> Kernel:
  """Reorder contiguous outer output loops according to permutation `order`."""
  if _has_op(kernel.body, ScatterAddStmt):
    raise OptError("cannot reorder kernel with ScatterAddStmt")
  prefix, loops, inner = _outer_loop_chain_strict(kernel)
  if len(order) != len(loops) or sorted(order) != list(range(len(loops))):
    raise OptError(f"invalid reorder permutation {order} for {len(loops)} loops")
  if any(loops[p].scope is ExecScope.PARALLEL for i, p in enumerate(order) if i > 0):
    raise OptError("cannot move a PARALLEL loop inward")
  new_loops = [loops[p] for p in order]
  k2 = Kernel(kernel.name, kernel.params, _rebuild_chain(prefix, new_loops, inner))
  verify_kernel(k2)
  return k2


def unroll(kernel: Kernel, loop_idx: int, factor: int | None = None) -> Kernel:
  """Mark loop `loop_idx` (or split inner chunk) with ExecScope.UNROLL."""
  if factor is not None and factor <= 1:
    raise OptError(f"unroll factor must be > 1, got {factor}")
  prefix, loops, inner = _outer_loop_chain_strict(kernel)
  if not (0 <= loop_idx < len(loops)):
    raise OptError(f"unroll loop_idx={loop_idx} out of range for {len(loops)} outer loops")
  lp = loops[loop_idx]
  if lp.scope is ExecScope.PARALLEL:
    raise OptError("cannot unroll a PARALLEL loop")
  if factor is not None and factor < lp.bound:
    k_s = split(kernel, loop_idx, factor)
    return unroll(k_s, loop_idx + 1, factor=None)
  if lp.bound > 64:
    raise OptError(f"unroll bound {lp.bound} > 64 without split factor")
  new_loops = list(loops)
  new_loops[loop_idx] = LoopStmt(lp.range_uop, lp.bound, ExecScope.UNROLL, lp.body)
  k2 = Kernel(kernel.name, kernel.params, _rebuild_chain(prefix, new_loops, inner))
  verify_kernel(k2)
  return k2


def upcast(kernel: Kernel, loop_idx: int, width: int = 4) -> Kernel:
  """Mark contiguous output loop `loop_idx` with ExecScope.SIMD."""
  if width not in (2, 4, 8):
    raise OptError(f"upcast width must be 2, 4, or 8, got {width}")
  if _has_op(kernel.body, ScatterAddStmt):
    raise OptError("cannot upcast kernel with ScatterAddStmt")
  prefix, loops, inner = _outer_loop_chain_strict(kernel)
  if not (0 <= loop_idx < len(loops)):
    raise OptError(f"upcast loop_idx={loop_idx} out of range for {len(loops)} outer loops")
  lp = loops[loop_idx]
  if lp.scope is ExecScope.PARALLEL:
    raise OptError("cannot upcast a PARALLEL loop")
  if lp.bound % width != 0:
    raise OptError(f"upcast width {width} does not divide loop bound {lp.bound}")
  new_loops = list(loops)
  new_loops[loop_idx] = LoopStmt(lp.range_uop, lp.bound, ExecScope.SIMD, lp.body)
  k2 = Kernel(kernel.name, kernel.params, _rebuild_chain(prefix, new_loops, inner))
  verify_kernel(k2)
  return k2


def parallel(kernel: Kernel, loop_idx: int = 0) -> Kernel:
  """Mark outermost output loop (`loop_idx == 0`) with ExecScope.PARALLEL."""
  if loop_idx != 0:
    raise OptError(f"only outermost loop (loop_idx=0) can be parallelized, got {loop_idx}")
  if _has_op(kernel.body, ScatterAddStmt):
    raise OptError("cannot parallelize kernel with ScatterAddStmt")
  if kernel.has_parallel_loop():
    raise OptError("kernel already has a parallel loop")
  # Preserve exact inner structure (including LICM-hoisted loads/computes between outer & inner loops)
  prefix: list = []
  cur = kernel.body
  while cur and isinstance(cur[0], (ComputeStmt, LoadStmt)):
    prefix.append(cur[0])
    cur = cur[1:]
  if len(cur) != 1 or not isinstance(cur[0], LoopStmt):
    raise OptError("kernel has no outer output loops to parallelize")
  lp = cur[0]
  new_lp = LoopStmt(lp.range_uop, lp.bound, ExecScope.PARALLEL, lp.body)
  k2 = replace(kernel, body=prefix + [new_lp])
  verify_kernel(k2)
  return k2


def parallel_reduce(kernel: Kernel) -> Kernel:
  """Rewrite a single-reduction scalar/tiny-output kernel into a two-stage parallel reduction."""
  if _has_op(kernel.body, ScatterAddStmt):
    raise OptError("cannot parallel-reduce kernel with ScatterAddStmt")
  if _has_op(kernel.body, AssertStmt) or _has_op(kernel.body, AssertCloseStmt):
    raise OptError("cannot parallel-reduce assertion kernel")
  # Match top-level [ReduceStmt(acc, init, [LoopStmt(r, bound, _, rbody)]), ...epilogue]
  red_idx = None
  for i, st in enumerate(kernel.body):
    if isinstance(st, ReduceStmt):
      if red_idx is not None:
        raise OptError("parallel_reduce requires a single ReduceStmt")
      red_idx = i
  if red_idx is None:
    raise OptError("kernel has no top-level ReduceStmt for parallel_reduce")
  red = kernel.body[red_idx]
  if len(red.body) != 1 or not isinstance(red.body[0], LoopStmt):
    raise OptError("parallel_reduce requires a single reduction LoopStmt")
  rl = red.body[0]
  if rl.bound < 2:
    raise OptError(f"parallel_reduce bound {rl.bound} < 2")
  # Find AccumStmt to get rop
  acc_stmt = None
  for st in rl.body:
    if isinstance(st, AccumStmt) and st.acc is red.out:
      acc_stmt = st
      break
  if acc_stmt is None:
    raise OptError("parallel_reduce could not find matching AccumStmt")
  epi = list(kernel.body[red_idx + 1:])
  # Verify epilogue writes to a single scalar buffer
  stores = [st for st in epi if isinstance(st, StoreStmt)]
  if len(stores) != 1:
    raise OptError("parallel_reduce expects a single scalar StoreStmt epilogue")
  pr = ParReducePlan(
    out_alloc=stores[0].alloc,
    out_size=1,
    red_loop=rl,
    red_acc=red.out,
    rop=acc_stmt.rop,
    init=red.init,
    epilogue=epi,
  )
  return replace(kernel, par_reduce=pr)


def _match_affine(idx_u: UOp, r1: UOp, r2: UOp) -> tuple[int, int] | None:
  """Match idx_u == c1 * r1 + c2 * r2 (mod exact linear form, constant offset 0)."""
  s = simplify(idx_u)
  c1 = c2 = 0
  # Flatten ADD
  stack = [s]
  while stack:
    n = stack.pop()
    if n.op is Ops.ADD:
      stack.append(n.src[0])
      stack.append(n.src[1])
    elif n is r1:
      c1 += 1
    elif n is r2:
      c2 += 1
    elif n.op is Ops.MUL and n.src[1].op is Ops.CONST:
      if n.src[0] is r1:
        c1 += int(n.src[1].arg)
      elif n.src[0] is r2:
        c2 += int(n.src[1].arg)
      else:
        return None
    else:
      return None
  return (c1, c2)


def _match_single_var(idx_u: UOp, var: UOp) -> int | None:
  s = simplify(idx_u)
  if s is var:
    return 1
  if s.op is Ops.MUL and s.src[0] is var and s.src[1].op is Ops.CONST:
    return int(s.src[1].arg)
  return None


def _match_reg_tile_chain(kernel: Kernel) -> tuple[list[LoopStmt], list] | None:
  """Match 2D outer loop chain allowing LICM-hoisted ComputeStmt between loop 0 and loop 1."""
  cur = kernel.body
  if len(cur) != 1 or not isinstance(cur[0], LoopStmt):
    return None
  lm = cur[0]
  rem = lm.body
  hoisted = []
  while rem and isinstance(rem[0], ComputeStmt):
    hoisted.append(rem[0])
    rem = rem[1:]
  if len(rem) != 1 or not isinstance(rem[0], LoopStmt):
    return None
  ln = rem[0]
  return [lm, ln], hoisted + list(ln.body)


def reg_tile(kernel: Kernel, mr: int = 4, nr: int = 8, bk: int = 64, bm: int = 64, bn: int = 64) -> Kernel:
  """Detect and attach a cache-blocked 4x8 register-tiled SGEMM plan (with optional ReLU epilogue)."""
  if _has_op(kernel.body, ScatterAddStmt):
    raise OptError("cannot reg_tile kernel with ScatterAddStmt")
  matched = _match_reg_tile_chain(kernel)
  if matched is None:
    raise OptError("reg_tile requires exactly 2 outer output loops (M, N)")
  loops, inner = matched
  lm, ln = loops[0], loops[1]
  rm, rn = lm.range_uop, ln.range_uop

  # Must have exactly one ReduceStmt at top of inner body (ignoring pure index ComputeStmts)
  reds = [st for st in inner if isinstance(st, ReduceStmt)]
  if len(reds) != 1:
    raise OptError("reg_tile requires exactly 1 ReduceStmt")
  red = reds[0]
  if red.out.dtype != dtypes.f32:
    raise OptError("reg_tile supports f32 only")
  if len(red.body) != 1 or not isinstance(red.body[0], LoopStmt):
    raise OptError("reg_tile requires a single reduction LoopStmt (K)")
  lk = red.body[0]
  rk = lk.range_uop

  # Inside K loop: two loads + one MUL + one ADD AccumStmt
  loads = [st for st in lk.body if isinstance(st, LoadStmt)]
  accums = [st for st in lk.body if isinstance(st, AccumStmt)]
  comps = [st for st in lk.body if isinstance(st, ComputeStmt)]
  if len(loads) != 2 or len(accums) != 1 or accums[0].rop != "add":
    raise OptError("reg_tile requires dot-product body (2 loads + add accum)")
  mul_val = accums[0].val
  if mul_val.op is not Ops.MUL:
    raise OptError("reg_tile requires MUL product")
  la, lb = loads[0], loads[1]
  if set(mul_val.src) != {la.out, lb.out}:
    raise OptError("reg_tile MUL must multiply the two loads")

  # Match load A against (m, k) and load B against (k, n)
  pa = _match_affine(la.idx, rm, rk)
  pb = _match_affine(lb.idx, rk, rn)
  if pa is None or pb is None:
    # Try swapped order
    pa = _match_affine(lb.idx, rm, rk)
    pb = _match_affine(la.idx, rk, rn)
    la, lb = lb, la
  if pa is None or pb is None:
    raise OptError("reg_tile load indices must be affine in (m,k) and (k,n)")

  # Verify epilogue: either direct StoreStmt(acc) or relu(acc) = WHERE(CMPLT(0, acc), acc, 0)
  stores = [st for st in inner if isinstance(st, StoreStmt)]
  if len(stores) != 1:
    raise OptError("reg_tile requires exactly 1 StoreStmt")
  st_c = stores[0]
  pc = _match_affine(st_c.idx, rm, rn)
  if pc is None:
    raise OptError("reg_tile store index must be affine in (m,n)")

  has_relu = False
  if st_c.val is red.out:
    has_relu = False
  elif (
    st_c.val.op is Ops.WHERE
    and st_c.val.src[1] is red.out
    and st_c.val.src[2].op is Ops.CONST and st_c.val.src[2].arg == 0.0
    and st_c.val.src[0].op is Ops.CMPLT
    and st_c.val.src[0].src[0].op is Ops.CONST and st_c.val.src[0].src[0].arg == 0.0
    and st_c.val.src[0].src[1] is red.out
  ):
    has_relu = True
  else:
    raise OptError("reg_tile unsupported epilogue")

  rt = RegTilePlan(
    mr=mr, nr=nr, bk=bk, bm=bm, bn=bn,
    M=lm.bound, N=ln.bound, K=lk.bound,
    a_alloc=la.alloc, b_alloc=lb.alloc, c_alloc=st_c.alloc,
    a_sm=pa[0], a_sk=pa[1], b_sk=pb[0], b_sn=pb[1], c_sm=pc[0], c_sn=pc[1],
    acc_uop=red.out, has_relu=has_relu,
  )
  return replace(kernel, reg_tile=rt)


# ---------------------------------------------------------------------------
# Heuristic driver & fuzzing
# ---------------------------------------------------------------------------
def _apply_fuzz(kernel: Kernel, seed: int) -> Kernel:
  rng = random.Random(seed)
  cur = kernel
  actions = ["split", "reorder", "unroll", "upcast", "parallel", "parallel_reduce", "reg_tile"]
  for _ in range(rng.randint(1, 3)):
    act = rng.choice(actions)
    try:
      if act == "split":
        _, loops, _ = _outer_loop_chain(cur)
        if not loops: continue
        idx = rng.randrange(len(loops))
        f = rng.choice([2, 3, 4, 5, 8])
        cur = split(cur, idx, f)
      elif act == "reorder":
        _, loops, _ = _outer_loop_chain(cur)
        if len(loops) < 2: continue
        perm = list(range(len(loops)))
        rng.shuffle(perm)
        cur = reorder(cur, tuple(perm))
      elif act == "unroll":
        _, loops, _ = _outer_loop_chain(cur)
        if not loops: continue
        idx = rng.randrange(len(loops))
        f = rng.choice([None, 2, 4])
        cur = unroll(cur, idx, f)
      elif act == "upcast":
        _, loops, _ = _outer_loop_chain(cur)
        if not loops: continue
        idx = len(loops) - 1
        w = rng.choice([2, 4, 8])
        cur = upcast(cur, idx, w)
      elif act == "parallel":
        cur = parallel(cur, 0)
      elif act == "parallel_reduce":
        cur = parallel_reduce(cur)
      elif act == "reg_tile":
        cur = reg_tile(cur)
    except OptError:
      continue
  return cur


def optimize_kernel(kernel: Kernel) -> Kernel:
  """Select and apply legal CPU optimizations based on UC_OPT / UC_OPT_FUZZ / UC_THREADS."""
  if os.environ.get("UC_OPT") == "0":
    return kernel
  fuzz_seed = os.environ.get("UC_OPT_FUZZ")
  if fuzz_seed is not None:
    return _apply_fuzz(kernel, int(fuzz_seed))

  if _has_op(kernel.body, ScatterAddStmt) or _has_op(kernel.body, AssertStmt) or _has_op(kernel.body, AssertCloseStmt):
    return kernel

  nthreads = get_num_threads()
  prefix, loops, inner = _outer_loop_chain(kernel)
  out_numel = math.prod(lp.bound for lp in loops) if loops else 1

  # Case 1: SGEMM / matmul (2D output + dot-product f32 reduce)
  if len(loops) == 2 and (loops[0].bound * loops[1].bound) >= 16:
    try:
      return reg_tile(kernel, mr=4, nr=8, bk=64, bm=64, bn=64)
    except OptError:
      pass

  # Case 2: Large scalar/tiny-output reduction -> two-stage parallel reduction
  if nthreads > 1 and out_numel == 1:
    try:
      red = next((st for st in kernel.body if isinstance(st, ReduceStmt)), None)
      if red is not None and len(red.body) == 1 and isinstance(red.body[0], LoopStmt) and red.body[0].bound >= 4096:
        return parallel_reduce(kernel)
    except OptError:
      pass

  # Case 3: General multi-loop or large 1D kernel -> parallelize outer + SIMD inner
  cur = kernel
  if nthreads > 1 and loops and out_numel >= 4096 and loops[0].bound >= nthreads:
    try:
      cur = parallel(cur, 0)
    except OptError:
      pass

  # Also mark nested LoopStmt inner levels with ExecScope.SIMD inside parallelized rows (softmax, etc.)
  def _mark_inner_simd(sl: list) -> tuple[list, bool]:
    out = []
    chg = False
    for st in sl:
      if isinstance(st, LoopStmt):
        if st.scope is ExecScope.SERIAL and st.bound >= 16 and st.bound % 4 == 0:
          out.append(LoopStmt(st.range_uop, st.bound, ExecScope.SIMD, st.body))
          chg = True
        else:
          nb, c2 = _mark_inner_simd(st.body)
          out.append(LoopStmt(st.range_uop, st.bound, st.scope, nb))
          chg = chg or c2
      elif isinstance(st, ReduceStmt):
        rb, c2 = _mark_inner_simd(st.body)
        out.append(ReduceStmt(st.out, st.init, rb))
        chg = chg or c2
      else:
        out.append(st)
    return out, chg

  _, loops2, _ = _outer_loop_chain_strict(cur)
  if loops2 and loops2[-1].scope is ExecScope.SERIAL and loops2[-1].bound >= 16 and loops2[-1].bound % 4 == 0:
    try:
      cur = upcast(cur, len(loops2) - 1, width=4)
    except OptError:
      pass
  elif cur.has_parallel_loop():
    nb, changed = _mark_inner_simd(cur.body)
    if changed:
      cur = replace(cur, body=nb)

  return cur
