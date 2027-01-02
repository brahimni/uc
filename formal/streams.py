"""Finite address-stream certificates for large, single-output CPU kernels.

A symbolic load is (buffer, vector of indices). Compare ordered expression trees
with all addresses enumerated in destination order. Never sample input values.
Only pure maps and single-axis folds over disjoint buffers are admitted.
"""
import math
import numpy as np
from uc.ir import ExecScope
from uc.linearize import (AccumStmt, ComputeStmt, IfStmt, LoadStmt, LoopStmt, ReduceStmt, StoreStmt)
from uc.uop import Ops
from uc.dtype import dtypes


class OutsideModel(Exception):
  pass


def require(ok, why):
  if not ok:
    raise OutsideModel(why)


def trace(kernel):
  require(kernel.plan is None and not kernel.side and not kernel.row_side, "unmodeled backend plan")
  loops, guards, loads, stores, folds = [], [], {}, [], {}
  def visit(body, red=None):
    for s in body:
      if isinstance(s, LoopStmt):
        if red is not None:
          require(s is red.body[-1], "nested reduction loop")
        if red is None:
          loops.append(s)
        else:
          require(s.scope == ExecScope.SERIAL, "parallel inner fold")
        visit(s.body, red)
      elif isinstance(s, IfStmt) and red is None:
        guards.append(s.cond)
        visit(s.body)
      elif isinstance(s, ReduceStmt) and red is None:
        require(s.body and isinstance(s.body[-1], LoopStmt) and
                all(isinstance(x, (ComputeStmt, LoadStmt)) for x in s.body[:-1]) and
                sum(isinstance(x, AccumStmt) for x in s.body[-1].body) == 1, "nested fold")
        visit(s.body, s)
      elif isinstance(s, AccumStmt) and red is not None:
        require(s.acc is red.out and s.acc not in folds, "multiple accumulations")
        folds[s.acc] = (red, s)
      elif isinstance(s, StoreStmt) and red is None:
        stores.append(s)
      elif isinstance(s, LoadStmt):
        require(s.out not in loads or loads[s.out] == s, "conflicting load definitions")
        loads[s.out] = s
      elif not isinstance(s, ComputeStmt):
        raise OutsideModel(type(s).__name__)
  visit(kernel.body)
  require(len(stores) == 1 and len(folds) <= 1, "multiple outputs or folds")
  dst = stores[0]
  require(all(l.out.dtype == l.alloc.dtype for l in loads.values()), "load type")
  used = set()
  require(all(l.alloc.id != dst.alloc.id for l in loads.values()), "in-place access")
  # All output loops and guards must enclose the unique store. No siblings
  # with independent iteration domains or conditionally defined values.
  def chain(body):
    for s in body:
      if isinstance(s, (LoopStmt, IfStmt)):
        require(s is body[-1], "non-nested output domain")
        chain(s.body)
  chain(kernel.body)
  shape = tuple(l.bound for l in loops)
  require(0 < math.prod(shape) <= 4000000, "domain size")
  env = {l.range_uop: v for l, v in zip(loops, np.indices(shape, dtype=np.int32, sparse=True))}
  def index(u):
    if u in env: return env[u]
    if u.op == Ops.CONST:
      return np.bool_(u.arg) if u.dtype == dtypes.bool else np.int32(u.arg)
    if u.op in (Ops.DIV, Ops.MOD):
      a, b = (index(x) for x in u.src)
      require(np.all(a >= 0) and np.all(b > 0), "signed division")
      return a // b if u.op == Ops.DIV else a % b
    op = {Ops.NOT: np.logical_not, Ops.AND: np.bitwise_and, Ops.ADD: np.add, Ops.MUL: np.multiply, Ops.SUB: np.subtract,
          Ops.MIN: np.minimum, Ops.MAX: np.maximum, Ops.CMPLT: np.less}.get(u.op)
    require(op is not None and u.dtype in (dtypes.i32, dtypes.bool), f"index {u.op}")
    return op(*(index(v) for v in u.src))
  active = np.ones(shape, dtype=bool)
  for g in guards: active &= index(g)
  addr = np.broadcast_to(index(dst.idx), shape)[active]
  order = np.argsort(addr)
  require(np.array_equal(addr[order], np.arange(dst.alloc.size)), "non-bijective stores")
  env = {r: np.broadcast_to(v, shape)[active][order, None] for r, v in env.items()}
  def expr(u, count=1):
    if u in folds:
      red, acc = folds[u]
      lp = red.body[-1]
      require(lp.bound * len(addr) <= 4000000 and lp.range_uop not in env, "recursive or large fold")
      env[lp.range_uop] = np.arange(lp.bound, dtype=np.int32)[None, :]
      result = ("fold", acc.rop, expr(red.init), lp.bound, expr(acc.val, lp.bound))
      del env[lp.range_uop]
      return result
    if u.dtype == dtypes.bool and all(v.op not in (Ops.LOAD, Ops.ACC) for v in u.toposort()):
      mask = np.broadcast_to(index(u), (len(addr), count))
      return ("mask", mask.tobytes())
    if u in loads:
      used.add(u)
      l = loads[u]
      a = np.broadcast_to(index(l.idx), (len(addr), count))
      require(np.all((a >= 0) & (a < l.alloc.size)), "out-of-bounds load")
      return ("load", l.alloc.id, l.alloc.dtype, a.tobytes())
    require(u.op not in (Ops.RANGE, Ops.ACC, Ops.LOAD, Ops.PARAM), "unbound value")
    return (u.op, u.dtype, repr(u.arg), tuple(expr(v, count) for v in u.src))
  result = (dst.alloc.id, dst.alloc.dtype, expr(dst.val))
  require(used == set(loads), "unmodeled reads")
  rt, pr = kernel.reg_tile, kernel.par_reduce
  require(not (rt and pr), "conflicting plans")
  if rt:
    require(len(loops) == 2 and rt.acc_uop in folds and not guards, "tile shape")
    red, acc = folds[rt.acc_uop]
    require((rt.M, rt.N, rt.K) == (*shape, red.body[-1].bound) and min(rt.mr,rt.nr,rt.bm,rt.bn,rt.bk)>0,
            "tile extents")
    require(red.init.op == Ops.CONST and red.init.arg == 0 and acc.rop == "add" and acc.val.op == Ops.MUL
            and red.out.dtype == dtypes.f32 and rt.c_alloc == dst.alloc, "tile arithmetic")
    y = dst.val
    if rt.has_relu:
      require(y.op == Ops.WHERE and y.src[0].op == Ops.CMPLT and y.src[0].src[1] is red.out
              and all(z.op == Ops.CONST and z.arg == 0 for z in (y.src[0].src[0], y.src[2])), "ReLU")
      y = y.src[1]
    require(y is red.out, "tile epilogue")
    m, n = (l.range_uop for l in loops)
    k = red.body[-1].range_uop
    env[k] = np.arange(rt.K, dtype=np.int32)[None,:]
    require(np.array_equal(env[m]*rt.c_sm + env[n]*rt.c_sn, np.arange(len(addr))[:,None]), "tile destination")
    require(all(v in loads for v in acc.val.src), "tile load")
    actual = [loads[v] for v in acc.val.src]
    for buf, expected in [(rt.a_alloc, env[m]*rt.a_sm + env[k]*rt.a_sk),
                          (rt.b_alloc, env[k]*rt.b_sk + env[n]*rt.b_sn)]:
      match = next((l for l in actual if l.alloc == buf and np.all(index(l.idx) == expected)), None)
      require(match is not None, "tile operand stride")
      actual.remove(match)
  if pr:
    require(not loops and pr.red_acc in folds and len(kernel.body) >= 2, "partial reduction shape")
    red, acc = folds[pr.red_acc]
    identities = {"add": 0, "mul": 1, "max": -2**31, "min": 2**31-1} if red.out.dtype == dtypes.i32 else {
      "add": 0., "mul": 1., "max": -np.inf, "min": np.inf}
    require(len(red.body) == 1 and kernel.body[0] is red and pr.red_loop is red.body[-1] and pr.epilogue == kernel.body[1:]
            and pr.out_alloc == dst.alloc and pr.out_size == dst.alloc.size == 1
            and pr.init is red.init and pr.init.op == Ops.CONST and pr.rop == acc.rop
            and red.out.dtype in (dtypes.i32, dtypes.f32) and pr.init.arg == identities.get(pr.rop), "partial reduction plan")
    # Floor cuts telescope from 0 to bound. Addition in Z/(2^32) is
    # associative with identity 0. Signed min/max use their opposite extrema. Check the configured worker count too.
    from uc.opt import get_num_threads
    t = get_num_threads()
    cuts = [i * pr.red_loop.bound // t for i in range(t + 1)]
    require(cuts[0] == 0 and cuts[-1] == pr.red_loop.bound and cuts == sorted(cuts), "partition")
  return result


def certify(before, after):
  try:
    if [(a.id, a.size, a.dtype) for a in before.params] != [(a.id, a.size, a.dtype) for a in after.params]:
      return "unknown", "buffer signature changed"
    if trace(before) != trace(after):
      return "unknown", "different symbolic streams"
    if any(k.par_reduce and k.par_reduce.red_acc.dtype == dtypes.f32 for k in (before, after)):
      return "real", "finite real reduction reassociation"
    return "exact", "address streams"
  except OutsideModel as e:
    return "skip", str(e)
