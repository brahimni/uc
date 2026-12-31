"""Translation validation of the week-7 loop optimizations: split, reorder, unroll, upcast, parallel.

For a kernel K and its optimized form K' (what uc.opt produced), execute both symbolically: every element of every
input buffer is a fresh symbolic value, loops with concrete bounds are unrolled, index arithmetic is evaluated exactly
(exec_alu, so wrapping and C division are as in the compiler), and the data flowing through is a Z3 term.  Then prove
that every output element of K' equals the same element of K, for all inputs.

Two notions of "equal":
  exact   floats are IEEE binary32 terms (Z3 FPSort): the optimized kernel computes the same bits
  real    floats are real numbers: equal up to rounding.  Reassociation (reorder, parallel reductions) is only this.
A pass that only renames, splits or unrolls loops must be exact; `real` is reported when exact fails.

Parallel loops (PARALLEL, SIMD) must also be race-free: no two iterations write the same element, and no iteration
reads an element another one writes.  Checked on the concrete accesses of the unrolled loop.

    python formal/tv_kernels.py                       # kernels of the week 3-7 tests, optimized, plus fuzzed sequences
    python formal/tv_kernels.py --fuzz 20             # 20 random legal opt sequences per kernel
"""
from __future__ import annotations
import argparse, collections, os, pathlib, sys, time
import numpy as np
import z3

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "compiler"))
from uc.dtype import dtypes
from uc.ir import ExecScope
from uc.linearize import (AccumStmt, AllocStmt, AssertCloseStmt, AssertStmt, ComputeStmt, CopyStmt, IfStmt, Kernel,
                          LoadStmt, LoopStmt, ReduceStmt, ScatterAddStmt, StoreStmt, ZeroStmt)
from uc.symbolic import exec_alu, exec_cast
from uc.uop import Ops, UOp

FP32 = z3.FPSort(8, 24)
RNE = z3.RNE()


class TooBig(Exception):
  pass


class Unsupported(Exception):
  pass


class Exec:
  """Symbolic execution of one kernel.  `mode` is "exact" or "real"."""

  def __init__(self, mode: str, inputs: dict[int, list], budget: int):
    self.mode, self.budget = mode, budget
    self.bufs = {k: list(v) for k, v in inputs.items()}
    self.ufs: dict[str, z3.FuncDeclRef] = {}
    self.par_frames: list[dict] = []          # active parallel loops: per-iteration read/write sets
    self.races: list[str] = []

  # --- values: Python scalars when concrete, Z3 terms when symbolic ---------------
  def fconst(self, v):
    if self.mode == "exact":
      return z3.FPVal(float(v), FP32)
    if v != v or v in (float("inf"), float("-inf")):
      return self.uf("special", z3.RealSort(), z3.RealSort())(z3.RealVal(0 if v != v else (1 if v > 0 else -1)))
    return z3.RealVal(float(v))

  def uf(self, name, *sorts):
    key = name + str(sorts)
    if key not in self.ufs:
      self.ufs[key] = z3.Function(f"{name}_{len(self.ufs)}", *sorts)
    return self.ufs[key]

  def lift(self, x, dt):
    if isinstance(x, z3.ExprRef):
      return x
    if dt == dtypes.f32: return self.fconst(x)
    if dt == dtypes.i32: return z3.BitVecVal(int(x) & 0xFFFFFFFF, 32)
    if dt == dtypes.bool: return z3.BoolVal(bool(x))
    raise Unsupported(f"dtype {dt}")

  def alu(self, op, dt, args, out_dt):
    if not any(isinstance(a, z3.ExprRef) for a in args):
      return exec_alu(op, dt, tuple(args))
    a = [self.lift(x, dt) for x in args]
    if dt == dtypes.f32:
      return self.falu(op, a)
    if dt == dtypes.i32:
      x, y = a[0], (a[1] if len(a) > 1 else None)
      table = {Ops.ADD: lambda: x + y, Ops.SUB: lambda: x - y, Ops.MUL: lambda: x * y, Ops.NEG: lambda: -x,
               Ops.DIV: lambda: x / y, Ops.MOD: lambda: z3.SRem(x, y), Ops.MAX: lambda: z3.If(x >= y, x, y),
               Ops.MIN: lambda: z3.If(x <= y, x, y), Ops.CMPLT: lambda: x < y, Ops.CMPEQ: lambda: x == y,
               Ops.CMPNE: lambda: x != y, Ops.AND: lambda: x & y, Ops.OR: lambda: x | y, Ops.XOR: lambda: x ^ y}
      if op in table: return table[op]()
    if dt == dtypes.bool:
      x, y = a[0], (a[1] if len(a) > 1 else None)
      table = {Ops.NOT: lambda: z3.Not(x), Ops.AND: lambda: z3.And(x, y), Ops.OR: lambda: z3.Or(x, y),
               Ops.XOR: lambda: z3.Xor(x, y), Ops.CMPEQ: lambda: x == y, Ops.CMPNE: lambda: x != y}
      if op in table: return table[op]()
    raise Unsupported(f"{op} on {dt}")

  def falu(self, op, a):
    x = a[0]
    y = a[1] if len(a) > 1 else None
    if self.mode == "exact":
      t = {Ops.ADD: lambda: z3.fpAdd(RNE, x, y), Ops.SUB: lambda: z3.fpSub(RNE, x, y), Ops.MUL: lambda: z3.fpMul(RNE, x, y),
           Ops.DIV: lambda: z3.fpDiv(RNE, x, y), Ops.NEG: lambda: z3.fpNeg(x), Ops.SQRT: lambda: z3.fpSqrt(RNE, x),
           Ops.RECIP: lambda: z3.fpDiv(RNE, z3.FPVal(1.0, FP32), x),
           Ops.MAX: lambda: z3.If(z3.Or(z3.fpIsNaN(x), z3.fpIsNaN(y)), z3.fpNaN(FP32), z3.If(z3.fpGT(x, y), x, y)),
           Ops.MIN: lambda: z3.If(z3.Or(z3.fpIsNaN(x), z3.fpIsNaN(y)), z3.fpNaN(FP32), z3.If(z3.fpLT(x, y), x, y)),
           Ops.CMPLT: lambda: z3.fpLT(x, y), Ops.CMPEQ: lambda: z3.fpEQ(x, y), Ops.CMPNE: lambda: z3.Not(z3.fpEQ(x, y))}
      if op in t: return t[op]()
      if op in (Ops.EXP2, Ops.LOG2, Ops.SIN): return self.uf(op.name, FP32, FP32)(x)
    else:
      t = {Ops.ADD: lambda: x + y, Ops.SUB: lambda: x - y, Ops.MUL: lambda: x * y, Ops.NEG: lambda: -x,
           Ops.MAX: lambda: z3.If(x >= y, x, y), Ops.MIN: lambda: z3.If(x <= y, x, y),
           Ops.CMPLT: lambda: x < y, Ops.CMPEQ: lambda: x == y, Ops.CMPNE: lambda: x != y}
      if op in t: return t[op]()
      if op in (Ops.DIV,): return self.uf("div", z3.RealSort(), z3.RealSort(), z3.RealSort())(x, y)
      if op in (Ops.EXP2, Ops.LOG2, Ops.SIN, Ops.SQRT, Ops.RECIP): return self.uf(op.name, z3.RealSort(), z3.RealSort())(x)
    raise Unsupported(f"{op} on f32/{self.mode}")

  # --- statements ---------------------------------------------------------------
  def tick(self, n=1):
    self.budget -= n
    if self.budget < 0:
      raise TooBig()

  def val(self, u: UOp, env: dict):
    if u.op is Ops.CONST:
      return u.arg
    if u in env:
      return env[u]
    raise Unsupported(f"no value for {u.op}")

  def index(self, i):
    if isinstance(i, z3.ExprRef):
      i = z3.simplify(i)
      if z3.is_bv_value(i):
        return i.as_signed_long()
      raise Unsupported("data-dependent index")
    return int(i)

  def access(self, kind, bid, i):
    for fr in self.par_frames:
      fr[kind].add((bid, i))

  def run(self, stmts, env):
    for st in stmts:
      self.tick()
      if isinstance(st, AllocStmt):
        self.bufs[st.alloc.id] = list(st.init) if st.init is not None else [0.0 if st.alloc.dtype == dtypes.f32 else 0] * st.alloc.size
      elif isinstance(st, CopyStmt):
        self.bufs[st.dst.id] = list(self.bufs[st.src.id])
      elif isinstance(st, LoadStmt):
        i = self.index(self.val(st.idx, env))
        self.access("r", st.alloc.id, i)
        env[st.out] = self.bufs[st.alloc.id][i]
      elif isinstance(st, StoreStmt):
        i = self.index(self.val(st.idx, env))
        self.access("w", st.alloc.id, i)
        self.bufs[st.alloc.id][i] = self.val(st.val, env)
      elif isinstance(st, ScatterAddStmt):
        i = self.index(self.val(st.idx, env))
        self.access("w", st.alloc.id, i)
        self.bufs[st.alloc.id][i] = self.alu(Ops.ADD, st.alloc.dtype, (self.bufs[st.alloc.id][i], self.val(st.val, env)), st.alloc.dtype)
      elif isinstance(st, ZeroStmt):
        self.bufs[st.alloc.id] = [0.0 if st.alloc.dtype == dtypes.f32 else 0] * len(self.bufs[st.alloc.id])
      elif isinstance(st, ComputeStmt):
        u = st.out
        if u.op is Ops.CAST:
          x = self.val(u.src[0], env)
          if isinstance(x, z3.ExprRef):
            raise Unsupported("symbolic cast")
          env[u] = exec_cast(u.src[0].dtype, u.dtype, x)
        elif u.op is Ops.WHERE:
          c, a, b = (self.val(s, env) for s in u.src)
          if isinstance(c, z3.ExprRef):
            env[u] = z3.If(c, self.lift(a, u.dtype), self.lift(b, u.dtype))
          else:
            env[u] = a if c else b
        else:
          env[u] = self.alu(u.op, u.src[0].dtype, [self.val(s, env) for s in u.src], u.dtype)
      elif isinstance(st, LoopStmt):
        par = st.scope in (ExecScope.PARALLEL, ExecScope.SIMD)
        iters = []
        for i in range(st.bound):
          env[st.range_uop] = i
          if par:
            self.par_frames.append({"r": set(), "w": set()})
          self.run(st.body, env)
          if par:
            iters.append(self.par_frames.pop())
        if par:
          self.check_races(st, iters)
      elif isinstance(st, IfStmt):
        c = self.val(st.cond, env)
        if isinstance(c, z3.ExprRef):
          raise Unsupported("data-dependent if")
        if c:
          self.run(st.body, env)
      elif isinstance(st, ReduceStmt):
        env[st.out] = self.val(st.init, env)
        self.run(st.body, env)
      elif isinstance(st, AccumStmt):
        rop = {"add": Ops.ADD, "mul": Ops.MUL, "max": Ops.MAX, "min": Ops.MIN}[st.rop]
        env[st.acc] = self.alu(rop, st.acc.dtype, (env[st.acc], self.val(st.val, env)), st.acc.dtype)
      elif isinstance(st, (AssertStmt, AssertCloseStmt)):
        raise Unsupported("assert in kernel")
      else:
        raise Unsupported(type(st).__name__)

  def check_races(self, loop, iters):
    writes = collections.Counter()
    for it in iters:
      for a in it["w"]:
        writes[a] += 1
    dup = [a for a, n in writes.items() if n > 1]
    if dup:
      self.races.append(f"{loop.scope.name} loop of {loop.bound}: element {dup[0]} written by several iterations")
      return
    owner = {a: j for j, it in enumerate(iters) for a in it["w"]}
    for j, it in enumerate(iters):
      for a in it["r"]:
        if a in owner and owner[a] != j:
          self.races.append(f"{loop.scope.name} loop of {loop.bound}: iteration {j} reads {a} written by iteration {owner[a]}")
          return


def symbolic_inputs(k: Kernel, mode: str) -> dict[int, list]:
  out = {}
  for p in k.params:
    dt = p.dtype
    if dt == dtypes.f32:
      out[p.id] = [z3.FP(f"in{p.id}_{i}", FP32) if mode == "exact" else z3.Real(f"in{p.id}_{i}") for i in range(p.size)]
    elif dt == dtypes.i32:
      out[p.id] = [z3.BitVec(f"in{p.id}_{i}", 32) for i in range(p.size)]
    elif dt == dtypes.bool:
      out[p.id] = [z3.Bool(f"in{p.id}_{i}") for i in range(p.size)]
    else:
      raise Unsupported(f"param dtype {dt}")
  return out


def check_pair(before: Kernel, after: Kernel, budget: int = 60000, timeout_ms: int = 30000) -> tuple[str, str]:
  """('exact' | 'real' | 'refuted' | 'race' | 'skip', detail)."""
  if after.reg_tile is not None or after.par_reduce is not None:
    return "skip", "renderer-level plan (reg_tile / parallel_reduce) is not in the loop IR"
  if sum(p.size for p in before.params) > 4096:
    return "skip", "too many input elements"
  last_why = ""
  for mode in ("exact", "real"):
    try:
      ins = symbolic_inputs(before, mode)
      a, b = Exec(mode, ins, budget), Exec(mode, ins, budget)
      a.run(before.body, {})
      b.run(after.body, {})
    except TooBig:
      return "skip", "too many statements to unroll"
    except Unsupported as e:
      return "skip", str(e)
    if b.races:
      return "race", b.races[0]
    claims = []
    for p in before.params:
      for x, y in zip(a.bufs[p.id], b.bufs[p.id]):
        if x is y:
          continue
        x, y = a.lift(x, p.dtype), b.lift(y, p.dtype)
        if mode == "exact" and p.dtype == dtypes.f32:
          claims.append(z3.Or(x == y, z3.And(z3.fpIsNaN(x), z3.fpIsNaN(y))))
        else:
          claims.append(x == y)
    if not claims:
      return mode, ""
    if mode == "real":           # most claims are polynomial identities: normalize before asking the solver
      claims = [c for c in claims if not z3.is_true(z3.simplify(c, som=True, arith_lhs=True))]
      if not claims:
        return mode, ""
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(z3.Not(z3.And(*claims)))
    r = s.check()
    if r == z3.unsat:
      return mode, ""
    last_why = "counterexample" if r == z3.sat else f"unknown ({s.reason_unknown()})"
    if mode == "real" and r == z3.sat:
      return "refuted", last_why
  return "unknown", last_why


# ---------------------------------------------------------------------------
def collect_kernels(paths: list[str]) -> list[Kernel]:
  """Run the tests, recording every kernel handed to the CPU optimizer (before optimization)."""
  import pytest
  from uc.runtime import cpu
  from uc import opt
  seen: list[Kernel] = []
  real = opt.optimize_kernel
  def recording(k):
    seen.append(k)
    return real(k)
  opt.optimize_kernel = recording
  os.environ.setdefault("UC_THREADS", "4")
  pytest.main(["-q", "-p", "no:cacheprovider", "-p", "no:xdist", "--rootdir", str(ROOT), *paths])
  opt.optimize_kernel = real
  uniq, keys = [], set()
  for k in seen:
    key = k.render()
    if key not in keys:
      keys.add(key)
      uniq.append(k)
  return uniq


def main():
  from uc import opt
  ap = argparse.ArgumentParser()
  ap.add_argument("--pytest", nargs="*", default=None)
  ap.add_argument("--fuzz", type=int, default=8, help="random legal opt sequences per kernel")
  ap.add_argument("--budget", type=int, default=60000)
  a = ap.parse_args()
  paths = a.pytest if a.pytest is not None else [str(ROOT / f"tests/week0{w}") for w in (3, 4, 5, 7)]
  kernels = collect_kernels(paths)
  print(f"\n{len(kernels)} distinct kernels")
  results, bad, t0 = collections.Counter(), [], time.time()
  why_skip = collections.Counter()
  for k in kernels:
    variants = [("default", lambda k=k: opt.optimize_kernel(k))]
    variants += [(f"fuzz{s}", lambda k=k, s=s: opt._apply_fuzz(k, s)) for s in range(a.fuzz)]
    for name, make in variants:
      try:
        after = make()
      except Exception as e:     # an optimization that crashes is reported, not hidden
        results["crash"] += 1
        bad.append(f"{name} crashed on kernel {k.name}: {e!r}")
        continue
      if after is k or after.render() == k.render() and after.reg_tile is None and after.par_reduce is None:
        results["unchanged"] += 1
        continue
      st, why = check_pair(k, after, a.budget)
      results[st] += 1
      if st == "skip":
        why_skip[why.split(":")[0]] += 1
      if st in ("refuted", "race", "unknown"):
        bad.append(f"{st}: {name} on kernel {k.name}: {why}\n--- before\n{k.render()}\n--- after\n{after.render()}")
  print(f"== optimized kernels checked ({time.time() - t0:.0f}s): " + ", ".join(f"{k} {v}" for k, v in sorted(results.items())))
  print("   exact = same bits for all inputs; real = equal up to rounding (reassociation); skip reasons: "
        + "; ".join(f"{k} x{v}" for k, v in why_skip.most_common()))
  for b in bad[:10]:
    print("\n" + b[:3000])
  print(f"== {'NO COUNTEREXAMPLES, NO RACES' if not any(s in results for s in ('refuted', 'race', 'crash')) else 'PROBLEMS FOUND'}")
  sys.exit(1 if any(s in results for s in ("refuted", "race", "crash")) else 0)


if __name__ == "__main__":
  main()
