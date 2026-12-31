"""The meaning of a UOp scalar graph as a Z3 term: the formal semantics every proof in formal/ is stated against.

    i32   32-bit bit-vector, wrapping (two's complement); DIV/MOD truncate toward zero like C (Z3's bvsdiv/bvsrem)
    bool  Z3 Bool
    f32   IEEE binary32 (Z3 FPSort(8, 24), round-to-nearest-even) for + - * / sqrt neg min max and comparisons;
          the transcendentals (exp2, log2, sin) and the f16/bf16 types are uninterpreted functions: a proof
          that holds for them holds for every implementation of them

Leaves: VAR (lo, hi, name) is a fresh i32 constrained to [lo, hi]; RANGE n is a fresh i32 in [0, n); any other node
(LOAD, PARAM, ACC, ...) is an opaque fresh constant of its dtype, the same constant every time it appears.

`Sem.term(u)` returns (value, defined).  `defined` is a Bool: false exactly where exec_alu raises (division or modulo by
zero, a shift amount outside [0, 31]).  A rewrite u -> v is *sound* when, for every value of the leaves that satisfies
their constraints, `defined(u)` implies `defined(v)` and `value(u) == value(v)`: the output may be more defined than
the input (x*0 -> 0 drops a division by zero), never less.
"""
from __future__ import annotations
import itertools
import z3
from uc.dtype import dtypes
from uc.uop import Ops, UOp

FP32 = z3.FPSort(8, 24)
RNE = z3.RNE()
_fresh = itertools.count()


def bv(v: int) -> z3.BitVecRef:
  return z3.BitVecVal(v & 0xFFFFFFFF, 32)


def to_signed(v: int) -> int:
  return v - (1 << 32) if v & 0x80000000 else v


class Unsupported(Exception):
  """The graph uses something this semantics does not model; the caller counts it as unchecked."""


class Sem:
  def __init__(self, ctx: z3.Context | None = None):
    self.leaves: dict[UOp, z3.ExprRef] = {}
    self.assumptions: list[z3.BoolRef] = []        # leaf constraints (VAR and RANGE bounds)
    self.cache: dict[UOp, tuple[z3.ExprRef, z3.BoolRef]] = {}
    self.ufs: dict[str, z3.FuncDeclRef] = {}
    self.used_uf = False        # an uninterpreted function was applied: a counterexample may only say "libm could differ"

  # ---------------------------------------------------------------------------
  def sort(self, dt):
    if dt == dtypes.i32: return z3.BitVecSort(32)
    if dt == dtypes.bool: return z3.BoolSort()
    if dt == dtypes.f32: return FP32
    if dt is not None and dt.is_int: return z3.BitVecSort(dt.itemsize * 8)
    if dt is not None and dt.is_float: return z3.DeclareSort(f"opaque_{dt}")
    raise Unsupported(f"dtype {dt}")

  def leaf(self, u: UOp) -> z3.ExprRef:
    if u not in self.leaves:
      name = f"{u.op.name.lower()}{next(_fresh)}"
      x = z3.Const(name, self.sort(u.dtype))
      if u.op is Ops.VAR and u.dtype == dtypes.i32:
        lo, hi = u.arg[0], u.arg[1]
        self.assumptions.append(z3.And(x >= bv(lo), x <= bv(hi)))
      elif u.op is Ops.RANGE:
        n = u.arg[0] if isinstance(u.arg, tuple) else u.arg
        self.assumptions.append(z3.And(x >= bv(0), x < bv(n)) if n > 0 else z3.BoolVal(False))
      self.leaves[u] = x
    return self.leaves[u]

  def uf(self, name: str, *sorts) -> z3.FuncDeclRef:
    self.used_uf = True
    key = name + "|" + "|".join(str(s) for s in sorts)
    if key not in self.ufs:
      self.ufs[key] = z3.Function(f"{name}{len(self.ufs)}", *sorts)
    return self.ufs[key]

  def const(self, u: UOp) -> z3.ExprRef:
    dt, v = u.dtype, u.arg
    if dt == dtypes.i32: return bv(int(v))
    if dt == dtypes.bool: return z3.BoolVal(bool(v))
    if dt == dtypes.f32: return z3.FPVal(float(v), FP32)
    if dt.is_int: return z3.BitVecVal(int(v) & ((1 << dt.itemsize * 8) - 1), dt.itemsize * 8)
    # f16/bf16 constants: an uninterpreted function of the exact value keeps equal constants equal
    return self.uf(f"c_{dt}", z3.RealSort(), self.sort(dt))(z3.RealVal(repr(float(v))) if v == v else z3.RealVal(-12345))

  # ---------------------------------------------------------------------------
  def term(self, root: UOp) -> tuple[z3.ExprRef, z3.BoolRef]:
    for u in root.toposort():
      if u not in self.cache:
        self.cache[u] = self._node(u)
    return self.cache[root]

  def _node(self, u: UOp):
    op, dt = u.op, u.dtype
    if op is Ops.CONST:
      return self.const(u), z3.BoolVal(True)
    if op is Ops.WHERE:
      (c, dc), (a, da), (b, db) = (self.cache[s] for s in u.src)
      return z3.If(c, a, b), z3.And(dc, z3.If(c, da, db))
    if op is Ops.CAST:
      return self._cast(u)
    mem = self._memory(u)
    if mem is not None:
      return mem
    if op in (Ops.VAR, Ops.RANGE) or not _is_alu(op):
      return self.leaf(u), z3.BoolVal(True)
    vals = [self.cache[s][0] for s in u.src]
    defined = z3.And(*[self.cache[s][1] for s in u.src]) if u.src else z3.BoolVal(True)
    sdt = u.src[0].dtype
    if sdt == dtypes.i32 or (sdt is not None and sdt.is_int):
      v, extra = self._int(op, vals, sdt)
    elif sdt == dtypes.bool:
      v, extra = self._bool(op, vals), None
    elif sdt == dtypes.f32:
      v, extra = self._f32(op, vals, u), None
    else:
      v, extra = self.uf(f"{op.name}_{sdt}", *[self.sort(s.dtype) for s in u.src], self.sort(dt))(*vals), None
    return v, defined if extra is None else z3.And(defined, extra)

  def _memory(self, u: UOp):
    """BUFFER (id, size, init) is an array (its init values, or unknown); STORE is an array update, LOAD a read.
    An index outside [0, size) is undefined.  A buffer's size comes from the BUFFER at the root of its STORE chain."""
    op = u.op
    if op is Ops.BUFFER and isinstance(u.arg, tuple) and len(u.arg) == 3:
      arr = z3.Const(f"buf{u.arg[0]}_{next(_fresh)}", z3.ArraySort(z3.BitVecSort(32), self.sort(u.dtype)))
      if u.arg[2] is not None:
        for i, x in enumerate(u.arg[2]):
          arr = z3.Store(arr, bv(i), self.const(UOp.const(u.dtype, x)))
      return arr, z3.BoolVal(True)
    if op in (Ops.STORE, Ops.LOAD) and self._size(u.src[0]) is not None:
      size = self._size(u.src[0])
      (m, dm), (i, di) = self.cache[u.src[0]], self.cache[u.src[1]]
      inb = z3.And(i >= 0, i < bv(size))
      if op is Ops.LOAD:
        return z3.Select(m, i), z3.And(dm, di, inb)
      val, dv = self.cache[u.src[2]]
      return z3.Store(m, i, val), z3.And(dm, di, dv, inb)
    return None

  def _size(self, m: UOp):
    while m.op is Ops.STORE:
      m = m.src[0]
    if m.op is Ops.BUFFER and isinstance(m.arg, tuple) and len(m.arg) == 3 and m.dtype in (dtypes.i32, dtypes.f32, dtypes.bool):
      return m.arg[1]
    return None

  def _int(self, op, x, dt):
    a = x[0]
    if op is Ops.NEG: return -a, None
    b = x[1]
    w = a.size()
    if op is Ops.ADD: return a + b, None
    if op is Ops.SUB: return a - b, None
    if op is Ops.MUL: return a * b, None
    if op is Ops.DIV: return a / b, b != 0              # z3 `/` on bit-vectors is bvsdiv: truncates toward zero
    if op is Ops.MOD: return z3.SRem(a, b), b != 0       # remainder takes the dividend's sign, like C
    if op is Ops.MAX: return z3.If(a >= b, a, b), None
    if op is Ops.MIN: return z3.If(a <= b, a, b), None
    if op is Ops.CMPLT: return a < b, None
    if op is Ops.CMPEQ: return a == b, None
    if op is Ops.CMPNE: return a != b, None
    if op is Ops.AND: return a & b, None
    if op is Ops.OR: return a | b, None
    if op is Ops.XOR: return a ^ b, None
    if op is Ops.SHL: return a << b, z3.And(b >= 0, b <= w - 1)
    if op is Ops.SHR: return a >> b, z3.And(b >= 0, b <= w - 1)   # >> is arithmetic in z3, like Python on i32
    raise Unsupported(f"{op} on {dt}")

  def _bool(self, op, x):
    a = x[0]
    if op is Ops.NOT: return z3.Not(a)
    b = x[1]
    if op is Ops.AND: return z3.And(a, b)
    if op is Ops.OR: return z3.Or(a, b)
    if op is Ops.XOR: return z3.Xor(a, b)
    if op is Ops.CMPLT: return z3.And(z3.Not(a), b)
    if op is Ops.CMPEQ: return a == b
    if op is Ops.CMPNE: return a != b
    raise Unsupported(f"{op} on bool")

  def _f32(self, op, x, u):
    a = x[0]
    if op is Ops.NEG: return z3.fpNeg(a)
    if op is Ops.SQRT: return z3.fpSqrt(RNE, a)
    if op is Ops.RECIP: return z3.fpDiv(RNE, z3.FPVal(1.0, FP32), a)
    if op in (Ops.EXP2, Ops.LOG2, Ops.SIN): return self.uf(op.name, FP32, FP32)(a)
    b = x[1]
    if op is Ops.ADD: return z3.fpAdd(RNE, a, b)
    if op is Ops.SUB: return z3.fpSub(RNE, a, b)
    if op is Ops.MUL: return z3.fpMul(RNE, a, b)
    if op is Ops.DIV: return z3.fpDiv(RNE, a, b)
    nan = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
    # exec_alu (numpy maximum/minimum): NaN if either is NaN; when a == b (+0 vs -0) it returns b.  Note: the generated
    # C/CUDA uses fmaxf/fminf, which may return either zero: folding and runtime can disagree on the sign of a zero.
    if op is Ops.MAX: return z3.If(nan, z3.fpNaN(FP32), z3.If(z3.fpGT(a, b), a, b))
    if op is Ops.MIN: return z3.If(nan, z3.fpNaN(FP32), z3.If(z3.fpLT(a, b), a, b))
    if op is Ops.CMPLT: return z3.fpLT(a, b)
    if op is Ops.CMPEQ: return z3.fpEQ(a, b)
    if op is Ops.CMPNE: return z3.Not(z3.fpEQ(a, b))
    raise Unsupported(f"{op} on f32")

  def _cast(self, u):
    (a, da), s, d = self.cache[u.src[0]], u.src[0].dtype, u.dtype
    if s == d: return a, da
    if s == dtypes.bool and d == dtypes.i32: return z3.If(a, bv(1), bv(0)), da
    if s == dtypes.i32 and d == dtypes.bool: return a != 0, da
    if s == dtypes.bool and d == dtypes.f32: return z3.If(a, z3.FPVal(1.0, FP32), z3.FPVal(0.0, FP32)), da
    if s == dtypes.i32 and d == dtypes.f32: return z3.fpSignedToFP(RNE, a, FP32), da
    if s == dtypes.f32 and d == dtypes.bool: return z3.Not(z3.fpIsZero(a)), da
    if s == dtypes.f32 and d == dtypes.i32:     # C: truncate toward zero; NaN and out-of-range are undefined
      ok = z3.And(z3.Not(z3.fpIsNaN(a)), z3.fpGT(a, z3.FPVal(-2147483904.0, FP32)), z3.fpLT(a, z3.FPVal(2147483648.0, FP32)))
      return z3.fpToSBV(z3.RTZ(), a, z3.BitVecSort(32)), z3.And(da, ok)
    return self.uf(f"cast_{s}_{d}", self.sort(s), self.sort(d))(a), da


def _is_alu(op: Ops) -> bool:
  from uc.uop import ALU1_OPS, ALU2_OPS
  return op in ALU1_OPS or op in ALU2_OPS


# ---------------------------------------------------------------------------
def equivalent(before: UOp, after: UOp, timeout_ms: int = 20000) -> tuple[str, str]:
  """Is the rewrite before -> after sound?  ('proved', ''), ('refuted', counterexample), ('unknown', reason), or
  ('trusted', why): differs only if exp2/log2/sin (or an f16/bf16 op) differ from exec_alu, i.e. it trusts libm."""
  if before.dtype != after.dtype:
    return "refuted", f"dtype changed {before.dtype} -> {after.dtype}"
  try:
    sem = Sem()
    vb, db = sem.term(before)
    va, da = sem.term(after)
  except Unsupported as e:
    return "unknown", str(e)
  if before.dtype == dtypes.f32:
    same = z3.Or(va == vb, z3.And(z3.fpIsNaN(va), z3.fpIsNaN(vb)))   # NaN payloads are not observable
  else:
    same = va == vb
  s = z3.Solver()
  s.set("timeout", timeout_ms)
  s.add(*sem.assumptions, db, z3.Not(z3.And(da, same)))
  r = s.check()
  if r == z3.unsat:
    return "proved", ""
  if r == z3.sat and sem.used_uf:
    return "trusted", "holds if the uninterpreted ops (exp2/log2/sin, f16/bf16) agree with exec_alu"
  if r == z3.sat:
    m = s.model()
    leaves = ", ".join(f"{u.op.name.lower()}{'' if u.op is not Ops.VAR else '(' + str(u.arg[2]) + ')'}="
                       f"{_show(m.eval(x, model_completion=True))}" for u, x in sem.leaves.items())
    return "refuted", f"{leaves}: before={_show(m.eval(vb, model_completion=True))} " \
                      f"after={_show(m.eval(va, model_completion=True))} defined_after={m.eval(da, model_completion=True)}"
  return "unknown", s.reason_unknown()


def _show(v) -> str:
  if z3.is_bv_value(v): return str(to_signed(v.as_long()))
  return str(v)
