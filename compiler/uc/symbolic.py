"""Week 1: exact scalar ALU semantics, interval bounds, and sound symbolic simplifier.

Every rewrite rule in `symbolic_pm` has a one-line comment explaining why it is sound.
`exec_alu` and `exec_cast` are the single source of truth shared by constant folding,
the reference interpreter (Week 2), and fuzz tests.
"""
from __future__ import annotations
import math
import weakref
import numpy as np
from uc.dtype import DType, dtypes
from uc.errors import CompileError
from uc.uop import Ops, ALU1_OPS, ALU2_OPS, UOp, UPat, PatternMatcher, graph_rewrite

I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1
FULL_I32 = (I32_MIN, I32_MAX)


def wrap_i32(x: int) -> int:
  return ((int(x) + 0x80000000) & 0xFFFFFFFF) - 0x80000000


def c_div_i32(a: int, b: int) -> int:
  """C-style signed 32-bit division truncating toward zero."""
  if b == 0:
    raise CompileError("integer division by zero")
  q = abs(a) // abs(b)
  if (a < 0) ^ (b < 0):
    q = -q
  return wrap_i32(q)


def c_mod_i32(a: int, b: int) -> int:
  """C-style signed 32-bit remainder: sign follows dividend."""
  if b == 0:
    raise CompileError("integer modulo by zero")
  q = abs(a) // abs(b)
  if (a < 0) ^ (b < 0):
    q = -q
  return wrap_i32(a - q * b)


def exec_alu(op: Ops, dtype: DType, args: tuple):
  """Single source of truth for scalar ALU semantics (constant folding & interpreter)."""
  if op is Ops.WHERE:
    return args[1] if args[0] else args[2]

  if dtype == dtypes.i32:
    a = int(args[0])
    if op is Ops.NEG:
      return wrap_i32(-a)
    b = int(args[1])
    if op is Ops.ADD: return wrap_i32(a + b)
    if op is Ops.SUB: return wrap_i32(a - b)
    if op is Ops.MUL: return wrap_i32(a * b)
    if op is Ops.DIV: return c_div_i32(a, b)
    if op is Ops.MOD: return c_mod_i32(a, b)
    if op is Ops.MAX: return a if a >= b else b
    if op is Ops.MIN: return a if a <= b else b
    if op is Ops.CMPLT: return a < b
    if op is Ops.CMPEQ: return a == b
    if op is Ops.CMPNE: return a != b
    if op is Ops.AND: return wrap_i32(a & b)
    if op is Ops.OR: return wrap_i32(a | b)
    if op is Ops.XOR: return wrap_i32(a ^ b)
    if op is Ops.SHL:
      if not 0 <= b <= 31:
        raise CompileError(f"shift amount {b} out of range [0, 31]")
      return wrap_i32(a << b)
    if op is Ops.SHR:
      if not 0 <= b <= 31:
        raise CompileError(f"shift amount {b} out of range [0, 31]")
      return wrap_i32(a >> b)

  if dtype == dtypes.bool:
    a = bool(args[0])
    if op is Ops.NOT:
      return not a
    b = bool(args[1])
    if op is Ops.AND: return a and b
    if op is Ops.OR: return a or b
    if op is Ops.XOR: return a ^ b
    if op is Ops.CMPLT: return a < b
    if op is Ops.CMPEQ: return a == b
    if op is Ops.CMPNE: return a != b

  if dtype == dtypes.f32:
    with np.errstate(all="ignore"):
      a = np.float32(args[0])
      if op is Ops.NEG: return float(np.float32(-a))
      if op is Ops.SQRT: return float(np.float32(np.sqrt(a)))
      if op is Ops.EXP2: return float(np.float32(np.exp2(a)))
      if op is Ops.LOG2: return float(np.float32(np.log2(a)))
      if op is Ops.SIN: return float(np.float32(np.sin(a)))
      if op is Ops.RECIP: return float(np.float32(np.reciprocal(a)))
      b = np.float32(args[1])
      if op is Ops.ADD: return float(np.float32(a + b))
      if op is Ops.SUB: return float(np.float32(a - b))
      if op is Ops.MUL: return float(np.float32(a * b))
      if op is Ops.DIV: return float(np.float32(a / b))
      if op is Ops.MAX: return float(np.float32(np.maximum(a, b)))  # propagates NaN
      if op is Ops.MIN: return float(np.float32(np.minimum(a, b)))  # propagates NaN
      if op is Ops.CMPLT: return bool(a < b)
      if op is Ops.CMPEQ: return bool(a == b)
      if op is Ops.CMPNE: return bool(a != b)

  if dtype == dtypes.f16:
    with np.errstate(all="ignore"):
      a = np.float16(args[0])
      if op is Ops.NEG: return float(np.float16(-a))
      if op is Ops.SQRT: return float(np.float16(np.sqrt(a)))
      if op is Ops.EXP2: return float(np.float16(np.exp2(a)))
      if op is Ops.LOG2: return float(np.float16(np.log2(a)))
      if op is Ops.SIN: return float(np.float16(np.sin(a)))
      if op is Ops.RECIP: return float(np.float16(np.reciprocal(a)))
      b = np.float16(args[1])
      if op is Ops.ADD: return float(np.float16(a + b))
      if op is Ops.SUB: return float(np.float16(a - b))
      if op is Ops.MUL: return float(np.float16(a * b))
      if op is Ops.DIV: return float(np.float16(a / b))
      if op is Ops.MAX: return float(np.float16(np.maximum(a, b)))
      if op is Ops.MIN: return float(np.float16(np.minimum(a, b)))
      if op is Ops.CMPLT: return bool(a < b)
      if op is Ops.CMPEQ: return bool(a == b)
      if op is Ops.CMPNE: return bool(a != b)

  if dtype.is_int and dtype.np is not None:
    nt = dtype.np
    with np.errstate(all="ignore"):
      a = nt(args[0])
      if op is Ops.NEG: return (-a).item()
      b = nt(args[1])
      if op is Ops.ADD: return (a + b).item()
      if op is Ops.SUB: return (a - b).item()
      if op is Ops.MUL: return (a * b).item()
      if op is Ops.DIV:
        if int(b) == 0: raise CompileError("integer division by zero")
        return nt(int(abs(int(a)) // abs(int(b))) * (-1 if (int(a) < 0) ^ (int(b) < 0) else 1)).item()
      if op is Ops.MOD:
        if int(b) == 0: raise CompileError("integer modulo by zero")
        q = (abs(int(a)) // abs(int(b))) * (-1 if (int(a) < 0) ^ (int(b) < 0) else 1)
        return nt(int(a) - q * int(b)).item()
      if op is Ops.MAX: return (a if a >= b else b).item()
      if op is Ops.MIN: return (a if a <= b else b).item()
      if op is Ops.CMPLT: return bool(a < b)
      if op is Ops.CMPEQ: return bool(a == b)
      if op is Ops.CMPNE: return bool(a != b)
      if op is Ops.AND: return (a & b).item()
      if op is Ops.OR: return (a | b).item()
      if op is Ops.XOR: return (a ^ b).item()
      if op is Ops.SHL: return (a << b).item()
      if op is Ops.SHR: return (a >> b).item()

  raise CompileError(f"unsupported ALU op {op.name} on {dtype}")


def bf16_to_f32(v: int) -> float:
  return float(np.uint32(int(v) << 16).view(np.float32))


def f32_to_bf16(v: float) -> int:
  bits = int(np.float32(v).view(np.uint32))
  if v != v:
    return 0x7FC0
  # Round to nearest even
  rb = bits + 0x7FFF + ((bits >> 16) & 1)
  return (rb >> 16) & 0xFFFF


def exec_cast(src_dtype: DType, dst_dtype: DType, val):
  """Single source of truth for scalar cast semantics."""
  if dst_dtype == src_dtype:
    return val
  if src_dtype == dtypes.bf16:
    f = bf16_to_f32(val)
    return exec_cast(dtypes.f32, dst_dtype, f)
  if dst_dtype == dtypes.bf16:
    f = exec_cast(src_dtype, dtypes.f32, val)
    return f32_to_bf16(f)
  if dst_dtype == dtypes.bool:
    return bool(val != 0)
  if src_dtype == dtypes.bool:
    if dst_dtype == dtypes.i32: return 1 if val else 0
    if dst_dtype == dtypes.f32: return 1.0 if val else 0.0
    if dst_dtype == dtypes.f16: return float(np.float16(1.0 if val else 0.0))
    return dst_dtype.np(1 if val else 0).item()
  if src_dtype.is_float and dst_dtype.is_int:
    with np.errstate(all="ignore"):
      return dst_dtype.np(np.trunc(src_dtype.np(val))).item()
  if dst_dtype == dtypes.f32:
    return float(np.float32(val))
  if dst_dtype == dtypes.f16:
    return float(np.float16(val))
  if dst_dtype == dtypes.i32:
    return wrap_i32(int(val))
  return dst_dtype.np(val).item()


# ---------------------------------------------------------------------------
# Interval bounds analysis (i32 only), iterative & weakly memoized
# ---------------------------------------------------------------------------
_bounds_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _in_i32(lo: int, hi: int) -> tuple[int, int]:
  if lo < I32_MIN or hi > I32_MAX:
    return FULL_I32
  return (lo, hi)


def _compute_node_bounds(u: UOp) -> tuple[int, int]:
  if u.dtype != dtypes.i32:
    return FULL_I32
  op = u.op
  if op is Ops.CONST:
    return (u.arg, u.arg)
  if op is Ops.VAR:
    return (u.arg[0], u.arg[1])
  if op is Ops.RANGE:
    n = u.arg[0] if isinstance(u.arg, tuple) else u.arg
    return (0, n - 1)
  if op is Ops.CAST:
    if u.src[0].dtype == dtypes.bool:
      return (0, 1)
    return FULL_I32
  if op is Ops.NEG:
    alo, ahi = _bounds_cache[u.src[0]]
    return _in_i32(-ahi, -alo)
  if op is Ops.ADD:
    alo, ahi = _bounds_cache[u.src[0]]
    blo, bhi = _bounds_cache[u.src[1]]
    return _in_i32(alo + blo, ahi + bhi)
  if op is Ops.SUB:
    alo, ahi = _bounds_cache[u.src[0]]
    blo, bhi = _bounds_cache[u.src[1]]
    return _in_i32(alo - bhi, ahi - blo)
  if op is Ops.MUL:
    alo, ahi = _bounds_cache[u.src[0]]
    blo, bhi = _bounds_cache[u.src[1]]
    p = (alo * blo, alo * bhi, ahi * blo, ahi * bhi)
    return _in_i32(min(p), max(p))
  if op is Ops.MAX:
    alo, ahi = _bounds_cache[u.src[0]]
    blo, bhi = _bounds_cache[u.src[1]]
    return (max(alo, blo), max(ahi, bhi))
  if op is Ops.MIN:
    alo, ahi = _bounds_cache[u.src[0]]
    blo, bhi = _bounds_cache[u.src[1]]
    return (min(alo, blo), min(ahi, bhi))
  if op is Ops.WHERE:
    c, a, b = u.src
    if c.op is Ops.CONST:
      return _bounds_cache[a] if c.arg else _bounds_cache[b]
    alo, ahi = _bounds_cache[a]
    blo, bhi = _bounds_cache[b]
    return (min(alo, blo), max(ahi, bhi))
  if op is Ops.DIV and u.src[1].op is Ops.CONST:
    c = u.src[1].arg
    if c > 0:
      alo, ahi = _bounds_cache[u.src[0]]
      return (c_div_i32(alo, c), c_div_i32(ahi, c))
    return FULL_I32
  if op is Ops.MOD and u.src[1].op is Ops.CONST:
    c = u.src[1].arg
    if c > 0:
      alo, ahi = _bounds_cache[u.src[0]]
      if alo >= 0:
        return (0, min(ahi, c - 1))
      if ahi <= 0:
        return (max(alo, -(c - 1)), 0)
      return (max(alo, -(c - 1)), min(ahi, c - 1))
    return FULL_I32
  return FULL_I32


def bounds(u: UOp) -> tuple[int, int]:
  """Exact i32 interval [vmin, vmax], widened to FULL_I32 on possible overflow."""
  if u.dtype != dtypes.i32:
    return FULL_I32
  cached = _bounds_cache.get(u)
  if cached is not None:
    return cached
  stack: list[tuple[UOp, bool]] = [(u, False)]
  while stack:
    node, expanded = stack.pop()
    if node in _bounds_cache:
      continue
    if expanded:
      _bounds_cache[node] = _compute_node_bounds(node)
      continue
    stack.append((node, True))
    if node.op in (Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.MAX, Ops.MIN, Ops.WHERE, Ops.DIV, Ops.MOD, Ops.CAST):
      for s in reversed(node.src):
        if s.dtype == dtypes.i32 and s not in _bounds_cache:
          stack.append((s, False))
  return _bounds_cache[u]


def vmin(u: UOp) -> int:
  return bounds(u)[0]


def vmax(u: UOp) -> int:
  return bounds(u)[1]


# ---------------------------------------------------------------------------
# Helpers for canonicalization & linear-sum div/mod
# ---------------------------------------------------------------------------
def _const_i32(v: int) -> UOp:
  return UOp.const(dtypes.i32, v)


def _const_bool(v: bool) -> UOp:
  return UOp.const(dtypes.bool, v)


def _flatten_add(u: UOp) -> list[UOp]:
  """Iteratively flatten nested i32 ADD nodes into their summands."""
  out: list[UOp] = []
  stack: list[UOp] = [u]
  while stack:
    n = stack.pop()
    if n.op is Ops.ADD and n.dtype == dtypes.i32:
      stack.append(n.src[1])
      stack.append(n.src[0])
    else:
      out.append(n)
  return out


def _build_sum(nodes: list[UOp]) -> UOp:
  if not nodes:
    return _const_i32(0)
  acc = nodes[0]
  for n in nodes[1:]:
    acc = UOp(Ops.ADD, dtypes.i32, (acc, n))
  return acc


def _recombine_divmod(terms: dict[UOp, int]) -> None:
  """In place, for x and c > 0 (exact for negative x too, because C division truncates):
    (x/c)*(c*k) + (x%c)*k       ->  x*k
    ((x/c)%d)*(c*k) + (x%c)*k   ->  (x%(c*d))*k
  This is what collapses a flattened-then-unravelled index (weeks 4-9) back to the flat one."""
  changed = True
  while changed:
    changed = False
    for m, k in list(terms.items()):
      if k == 0 or m.op is not Ops.MOD or m.src[1].op is not Ops.CONST or m.src[1].arg <= 0:
        continue
      x, c = m.src[0], m.src[1].arg
      for hi in list(terms):
        if terms[hi] != wrap_i32(k * c) or terms[hi] == 0:
          continue
        if hi.op is Ops.DIV and hi.src[0] is x and hi.src[1].op is Ops.CONST and hi.src[1].arg == c:
          new = x
        elif (hi.op is Ops.MOD and hi.src[1].op is Ops.CONST and hi.src[1].arg > 0 and hi.src[1].arg * c <= I32_MAX
              and hi.src[0].op is Ops.DIV and hi.src[0].src[0] is x
              and hi.src[0].src[1].op is Ops.CONST and hi.src[0].src[1].arg == c):
          new = UOp(Ops.MOD, dtypes.i32, (x, _const_i32(c * hi.src[1].arg)))
        else:
          continue
        del terms[m], terms[hi]
        # `x` may itself be a sum: fold its summands in so like terms keep combining
        for s in _flatten_add(new):
          base, coeff = (s.src[0], s.src[1].arg) if s.op is Ops.MUL and s.src[1].op is Ops.CONST else (s, 1)
          if base.op is Ops.CONST:
            base, coeff = _const_i32(1), base.arg
          terms[base] = wrap_i32(terms.get(base, 0) + coeff * k)
        changed = True
        break
      if changed:
        break


def _canon_add(x: UOp) -> UOp | None:
  # Mod 2^32 addition is associative, commutative, and distributes over constant mul.
  if x.dtype != dtypes.i32:
    return None
  summands = _flatten_add(x)
  terms: dict[UOp, int] = {}
  const_sum = 0
  for s in summands:
    if s.op is Ops.CONST:
      const_sum = wrap_i32(const_sum + s.arg)
    elif s.op is Ops.MUL and s.src[1].op is Ops.CONST:
      base, coeff = s.src[0], s.src[1].arg
      terms[base] = wrap_i32(terms.get(base, 0) + coeff)
    else:
      terms[s] = wrap_i32(terms.get(s, 0) + 1)

  _recombine_divmod(terms)
  ordered = sorted(((b, c) for b, c in terms.items() if c != 0), key=lambda bc: bc[0]._id)
  parts: list[UOp] = [
    b if c == 1 else UOp(Ops.MUL, dtypes.i32, (b, _const_i32(c)))
    for b, c in ordered
  ]
  if const_sum != 0 or not parts:
    parts.append(_const_i32(const_sum))
  res = _build_sum(parts)
  return None if res is x else res


def _reduce_coeffs_mod(e: UOp, c: int) -> UOp | None:
  """e % c == e' % c, where every coefficient m >= c of a non-negative term becomes m % c.
  Sound when e is a non-overflowing sum of non-negative terms: then e' <= e and e - e' is a multiple of c."""
  parts, total, changed = [], 0, False
  for s in _flatten_add(e):
    lo, hi = bounds(s)
    if lo < 0:
      return None
    total += hi
    if s.op is Ops.CONST and s.arg >= c:
      s, changed = _const_i32(s.arg % c), True
    elif s.op is Ops.MUL and s.src[1].op is Ops.CONST and s.src[1].arg >= c:
      base, m = s.src[0], s.src[1].arg
      blo, bhi = bounds(base)
      if blo < 0 or bhi * m > I32_MAX:
        return None
      s, changed = UOp(Ops.MUL, dtypes.i32, (base, _const_i32(m % c))), True
    parts.append(s)
  return _build_sum(parts) if changed and total <= I32_MAX else None


def _split_linear_divmod(e: UOp, c: int) -> tuple[UOp, list[UOp]] | None:
  """Split non-overflowing non-negative linear sum e into (q, b_terms) where e = q*c + sum(b_terms)."""
  if c <= 0:
    return None
  summands = _flatten_add(e)
  q_nodes: list[UOp] = []
  b_nodes: list[UOp] = []
  all_lo = all_hi = 0
  b_lo = b_hi = 0
  q_lo = q_hi = 0

  for s in summands:
    slo, shi = bounds(s)
    if s.op is Ops.CONST and s.arg % c == 0:
      qv = s.arg // c
      q_nodes.append(_const_i32(qv))
      q_lo += qv
      q_hi += qv
      all_lo += s.arg
      all_hi += s.arg
      continue
    if s.op is Ops.MUL and s.src[1].op is Ops.CONST and s.src[1].arg % c == 0:
      base, m = s.src[0], s.src[1].arg
      xlo, xhi = bounds(base)
      p1, p2 = xlo * m, xhi * m
      mlo, mhi = (p1, p2) if p1 <= p2 else (p2, p1)
      # Only extract q-term when the product x*m provably fits in i32 (no wraparound mod 2^32).
      if I32_MIN <= mlo and mhi <= I32_MAX:
        k = m // c
        q_nodes.append(base if k == 1 else UOp(Ops.MUL, dtypes.i32, (base, _const_i32(k))))
        kp1, kp2 = xlo * k, xhi * k
        q_lo += min(kp1, kp2)
        q_hi += max(kp1, kp2)
        all_lo += mlo
        all_hi += mhi
        continue
    b_nodes.append(s)
    b_lo += slo
    b_hi += shi
    all_lo += slo
    all_hi += shi

  if not q_nodes:
    return None
  # Require e >= 0 with no overflow, b >= 0 with no overflow, and q fitting in i32.
  if all_lo < 0 or all_hi > I32_MAX:
    return None
  if b_lo < 0 or b_hi > I32_MAX:
    return None
  if q_lo < I32_MIN or q_hi > I32_MAX:
    return None
  return _build_sum(q_nodes), b_nodes


def _fold_alu1(x: UOp) -> UOp | None:
  # Constant folding uses exec_alu, the single source of truth for ALU semantics.
  return UOp.const(x.dtype, exec_alu(x.op, x.src[0].dtype, (x.src[0].arg,)))


def _fold_alu2(x: UOp) -> UOp | None:
  # Constant folding uses exec_alu, the single source of truth for ALU semantics.
  return UOp.const(x.dtype, exec_alu(x.op, x.src[0].dtype, (x.src[0].arg, x.src[1].arg)))


def _fold_where(x: UOp) -> UOp | None:
  # Constant condition selects the exact matching branch value.
  return x.src[1] if x.src[0].arg else x.src[2]


def _fold_cast(x: UOp) -> UOp | None:
  # Constant folding uses exec_cast, matching target truncation/rounding semantics.
  return UOp.const(x.dtype, exec_cast(x.src[0].dtype, x.dtype, x.src[0].arg))


def _single_point_const(x: UOp) -> UOp | None:
  # An i32 scalar value whose exact interval is [c, c] can only ever evaluate to c.
  # Never collapse structural nodes (RANGE, BUFFER, STORE, LOAD, END, COPY, etc.).
  if x.op in (
    Ops.CONST, Ops.RANGE, Ops.BUFFER, Ops.STORE, Ops.LOAD, Ops.END,
    Ops.COPY, Ops.PARAM, Ops.LOCAL_ALLOC, Ops.ACC, Ops.BARRIER, Ops.TENSOR,
  ) or x.dtype != dtypes.i32:
    return None
  lo, hi = bounds(x)
  if lo == hi:
    return _const_i32(lo)
  return None


def _bounds_cmplt(a: UOp, b: UOp) -> UOp | None:
  # Exact non-overlapping i32 intervals determine strict inequality unconditionally.
  alo, ahi = bounds(a)
  blo, bhi = bounds(b)
  if ahi < blo:
    return _const_bool(True)
  if alo >= bhi:
    return _const_bool(False)
  return None


def _bounds_cmpeq(a: UOp, b: UOp) -> UOp | None:
  # Disjoint i32 intervals can never hold equal values.
  alo, ahi = bounds(a)
  blo, bhi = bounds(b)
  if ahi < blo or bhi < alo:
    return _const_bool(False)
  return None


def _bounds_cmpne(a: UOp, b: UOp) -> UOp | None:
  # Disjoint i32 intervals always hold unequal values.
  alo, ahi = bounds(a)
  blo, bhi = bounds(b)
  if ahi < blo or bhi < alo:
    return _const_bool(True)
  return None


def _bounds_max(a: UOp, b: UOp) -> UOp | None:
  # When one i32 interval lies entirely >= the other, max always picks it.
  alo, ahi = bounds(a)
  blo, bhi = bounds(b)
  if alo >= bhi:
    return a
  if blo >= ahi:
    return b
  return None


def _bounds_min(a: UOp, b: UOp) -> UOp | None:
  # When one i32 interval lies entirely <= the other, min always picks it.
  alo, ahi = bounds(a)
  blo, bhi = bounds(b)
  if ahi <= blo:
    return a
  if bhi <= alo:
    return b
  return None


def _div_common_factor(a: UOp, cv: int) -> UOp | None:
  """(x*g + r) / (g*m) == x / m when 0 <= r < g and x*g >= 0 (so C's truncation is floor).  With x = q*m + s,
  0 <= s < m: x*g + r = q*g*m + (s*g + r) and 0 <= s*g + r <= (m-1)*g + g-1 < g*m.  This folds the row index of a
  flattened view back out: (row*50304 + k) / (1024*50304) == row / 1024 for 0 <= k < 50304."""
  terms = _flatten_add(a)
  coef = lambda t: t.src[1].arg if t.op is Ops.MUL and t.src[1].op is Ops.CONST else t.arg if t.op is Ops.CONST else None
  for g in sorted({math.gcd(cv, m) for t in terms if (m := coef(t)) is not None and m > 0}, reverse=True):
    if g <= 1:
      break
    big, small = [], []
    for t in terms:
      m = coef(t)
      if m is not None and m % g == 0 and (t.op is Ops.CONST or m > 0):
        big.append(_const_i32(m // g) if t.op is Ops.CONST else t.src[0] if m == g else UOp(Ops.MUL, dtypes.i32, (t.src[0], _const_i32(m // g))))
      else:
        small.append(t)
    if not big or not small:
      continue                                      # nothing to drop, or nothing to keep: the other rules handle it
    rlo, rhi = bounds(_build_sum(small))
    x = _build_sum(big)
    xlo, _ = bounds(x)
    if 0 <= rlo and rhi < g and xlo >= 0:
      return x if cv == g else UOp(Ops.DIV, dtypes.i32, (x, _const_i32(cv // g)))
  return None


def _div_const(a: UOp, c: UOp) -> UOp | None:
  # (q*c + b) / c == q + b/c when e >= 0, b >= 0, c > 0, and none overflow i32.
  cv = c.arg
  if cv == 1:
    return a  # x / 1 == x for all i32.
  if cv <= 0:
    return None
  if (folded := _div_common_factor(a, cv)) is not None:
    return folded
  split = _split_linear_divmod(a, cv)
  if split is None:
    return None
  q, b_nodes = split
  if not b_nodes:
    return q
  b = _build_sum(b_nodes)
  return UOp(Ops.ADD, dtypes.i32, (q, UOp(Ops.DIV, dtypes.i32, (b, c))))


def _mod_const(a: UOp, c: UOp) -> UOp | None:
  # b % c == b when 0 <= b < c; (q*c + b) % c == b % c when e >= 0, b >= 0, no overflow.
  cv = c.arg
  if cv == 1:
    return _const_i32(0)  # x % 1 == 0 for all i32.
  if cv <= 0:
    return None
  alo, ahi = bounds(a)
  if 0 <= alo and ahi < cv:
    return a
  split = _split_linear_divmod(a, cv)
  if split is None:
    # Only when it removes the mod entirely: a half-reduced mod would hide x from _recombine_divmod.
    red = _reduce_coeffs_mod(a, cv)
    return red if red is not None and bounds(red)[1] < cv else None
  _, b_nodes = split
  if not b_nodes:
    return _const_i32(0)
  return UOp(Ops.MOD, dtypes.i32, (_build_sum(b_nodes), c))


# ---------------------------------------------------------------------------
# The required simplification rule set (every rule has a soundness comment)
# ---------------------------------------------------------------------------
symbolic_pm = PatternMatcher([
  # 1. Constant folding (exact target semantics via exec_alu / exec_cast)
  (UPat(op=ALU1_OPS, src=(UPat.const(),), name="x"), _fold_alu1),  # folds unary op on constant via exec_alu
  (UPat(op=ALU2_OPS, src=(UPat.const(), UPat.const()), name="x"), _fold_alu2),  # folds binary op on constants via exec_alu
  (UPat(Ops.WHERE, src=(UPat.const(dtype=dtypes.bool), UPat.var(), UPat.var()), name="x"), _fold_where),  # constant bool selects branch
  (UPat(Ops.CAST, src=(UPat.const(),), name="x"), _fold_cast),  # folds cast on constant via exec_cast
  (UPat(Ops.CAST, src=(UPat.var("a"),), name="x"), lambda x, a: a if x.dtype == a.dtype else None),  # identity cast is a no-op

  # 2. Sound algebraic & boolean identities (never apply cmpeq/sub/mul-0 to f32 because of NaN/-0.0)
  (UPat(Ops.WHERE, src=(UPat.var(), UPat.var("a"), UPat.var("a"))), lambda a: a),  # both branches identical UOp
  (UPat(Ops.ADD, dtype=dtypes.i32, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, arg=0))), lambda a: a),  # 0 is additive identity mod 2^32
  (UPat(Ops.ADD, dtype=dtypes.i32, src=(UPat.const(dtype=dtypes.i32, arg=0), UPat.var("a"))), lambda a: a),  # 0 is additive identity mod 2^32
  (UPat(Ops.SUB, dtype=dtypes.i32, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, arg=0))), lambda a: a),  # x - 0 == x mod 2^32
  (UPat(Ops.SUB, dtype=dtypes.i32, src=(UPat.var("a"), UPat.var("a"))), lambda a: _const_i32(0)),  # x - x == 0 mod 2^32
  (UPat(Ops.SUB, dtype=dtypes.i32, src=(UPat.var("a"), UPat.var("b"))),
    lambda a, b: UOp(Ops.ADD, dtypes.i32, (a, UOp(Ops.MUL, dtypes.i32, (b, _const_i32(-1))))) if vmin(b) > I32_MIN else None),  # a - b == a + b*(-1) when -b cannot overflow i32
  (UPat(Ops.NEG, dtype=dtypes.i32, src=(UPat.var("a"),)),
    lambda a: UOp(Ops.MUL, dtypes.i32, (a, _const_i32(-1)))),  # -a == a*(-1) mod 2^32
  (UPat(Ops.MUL, dtype=dtypes.i32, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, arg=1))), lambda a: a),  # 1 is multiplicative identity mod 2^32
  (UPat(Ops.MUL, dtype=dtypes.i32, src=(UPat.const(dtype=dtypes.i32, arg=1), UPat.var("a"))), lambda a: a),  # 1 is multiplicative identity mod 2^32
  (UPat(Ops.MUL, dtype=dtypes.i32, src=(UPat.var(), UPat.const(dtype=dtypes.i32, arg=0))), lambda: _const_i32(0)),  # x * 0 == 0 for all i32
  (UPat(Ops.MUL, dtype=dtypes.i32, src=(UPat.const(dtype=dtypes.i32, arg=0), UPat.var())), lambda: _const_i32(0)),  # 0 * x == 0 for all i32
  (UPat(Ops.MAX, dtype=dtypes.i32, src=(UPat.var("a"), UPat.var("a"))), lambda a: a),  # i32 max is idempotent (no NaN)
  (UPat(Ops.MIN, dtype=dtypes.i32, src=(UPat.var("a"), UPat.var("a"))), lambda a: a),  # i32 min is idempotent (no NaN)
  (UPat(Ops.CMPEQ, src=(UPat.var("a", dtype=(dtypes.i32, dtypes.bool)), UPat.var("a"))), lambda a: _const_bool(True)),  # reflexive for i32/bool (not f32)
  (UPat(Ops.CMPNE, src=(UPat.var("a", dtype=(dtypes.i32, dtypes.bool)), UPat.var("a"))), lambda a: _const_bool(False)),  # irreflexive for i32/bool (not f32)
  (UPat(Ops.CMPLT, src=(UPat.var("a", dtype=(dtypes.i32, dtypes.bool)), UPat.var("a"))), lambda a: _const_bool(False)),  # irreflexive for i32/bool (not f32)

  # Bitwise & shift identities (i32)
  (UPat(Ops.AND, dtype=dtypes.i32, src=(UPat.var(), UPat.const(dtype=dtypes.i32, arg=0))), lambda: _const_i32(0)),  # x & 0 == 0
  (UPat(Ops.AND, dtype=dtypes.i32, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, arg=-1))), lambda a: a),  # x & -1 == x (all bits set)
  (UPat(Ops.AND, dtype=dtypes.i32, src=(UPat.var("a"), UPat.var("a"))), lambda a: a),  # x & x == x
  (UPat(Ops.OR, dtype=dtypes.i32, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, arg=0))), lambda a: a),  # x | 0 == x
  (UPat(Ops.OR, dtype=dtypes.i32, src=(UPat.var("a"), UPat.var("a"))), lambda a: a),  # x | x == x
  (UPat(Ops.XOR, dtype=dtypes.i32, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, arg=0))), lambda a: a),  # x ^ 0 == x
  (UPat(Ops.XOR, dtype=dtypes.i32, src=(UPat.var("a"), UPat.var("a"))), lambda a: _const_i32(0)),  # x ^ x == 0
  (UPat(Ops.SHL, dtype=dtypes.i32, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, arg=0))), lambda a: a),  # x << 0 == x
  (UPat(Ops.SHR, dtype=dtypes.i32, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, arg=0))), lambda a: a),  # x >> 0 == x

  # Bool identities
  (UPat(Ops.AND, dtype=dtypes.bool, src=(UPat.var("a"), UPat.const(dtype=dtypes.bool, arg=True))), lambda a: a),  # a and true == a
  (UPat(Ops.AND, dtype=dtypes.bool, src=(UPat.const(dtype=dtypes.bool, arg=True), UPat.var("a"))), lambda a: a),  # true and a == a
  (UPat(Ops.AND, dtype=dtypes.bool, src=(UPat.var(), UPat.const(dtype=dtypes.bool, arg=False))), lambda: _const_bool(False)),  # a and false == false
  (UPat(Ops.AND, dtype=dtypes.bool, src=(UPat.const(dtype=dtypes.bool, arg=False), UPat.var())), lambda: _const_bool(False)),  # false and a == false
  (UPat(Ops.AND, dtype=dtypes.bool, src=(UPat.var("a"), UPat.var("a"))), lambda a: a),  # a and a == a
  (UPat(Ops.OR, dtype=dtypes.bool, src=(UPat.var("a"), UPat.const(dtype=dtypes.bool, arg=False))), lambda a: a),  # a or false == a
  (UPat(Ops.OR, dtype=dtypes.bool, src=(UPat.const(dtype=dtypes.bool, arg=False), UPat.var("a"))), lambda a: a),  # false or a == a
  (UPat(Ops.OR, dtype=dtypes.bool, src=(UPat.var(), UPat.const(dtype=dtypes.bool, arg=True))), lambda: _const_bool(True)),  # a or true == true
  (UPat(Ops.OR, dtype=dtypes.bool, src=(UPat.const(dtype=dtypes.bool, arg=True), UPat.var())), lambda: _const_bool(True)),  # true or a == true
  (UPat(Ops.OR, dtype=dtypes.bool, src=(UPat.var("a"), UPat.var("a"))), lambda a: a),  # a or a == a
  (UPat(Ops.XOR, dtype=dtypes.bool, src=(UPat.var("a"), UPat.const(dtype=dtypes.bool, arg=False))), lambda a: a),  # a xor false == a
  (UPat(Ops.XOR, dtype=dtypes.bool, src=(UPat.var("a"), UPat.const(dtype=dtypes.bool, arg=True))), lambda a: UOp(Ops.NOT, dtypes.bool, (a,))),  # a xor true == not a
  (UPat(Ops.XOR, dtype=dtypes.bool, src=(UPat.var("a"), UPat.var("a"))), lambda a: _const_bool(False)),  # a xor a == false
  (UPat(Ops.NOT, dtype=dtypes.bool, src=(UPat(Ops.NOT, src=(UPat.var("a"),)),)), lambda a: a),  # double negation on bool
  (UPat(Ops.CMPEQ, src=(UPat.var("a", dtype=dtypes.bool), UPat.const(dtype=dtypes.bool, arg=True))), lambda a: a),  # (a == true) == a
  (UPat(Ops.CMPEQ, src=(UPat.const(dtype=dtypes.bool, arg=True), UPat.var("a", dtype=dtypes.bool))), lambda a: a),  # (true == a) == a
  (UPat(Ops.CMPEQ, src=(UPat.var("a", dtype=dtypes.bool), UPat.const(dtype=dtypes.bool, arg=False))), lambda a: UOp(Ops.NOT, dtypes.bool, (a,))),  # (a == false) == not a
  (UPat(Ops.CMPEQ, src=(UPat.const(dtype=dtypes.bool, arg=False), UPat.var("a", dtype=dtypes.bool))), lambda a: UOp(Ops.NOT, dtypes.bool, (a,))),  # (false == a) == not a

  # 3. Canonical form for i32 MUL and ADD (sound mod 2^32)
  (UPat(Ops.MUL, dtype=dtypes.i32, src=(UPat.const(dtype=dtypes.i32, name="c"), UPat.var("a"))),
    lambda c, a: UOp(Ops.MUL, dtypes.i32, (a, c)) if a.op is not Ops.CONST else None),  # commutativity mod 2^32 puts const right
  (UPat(Ops.MUL, dtype=dtypes.i32, src=(UPat(Ops.MUL, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, name="c1"))), UPat.const(dtype=dtypes.i32, name="c2"))),
    lambda a, c1, c2: UOp(Ops.MUL, dtypes.i32, (a, _const_i32(wrap_i32(c1.arg * c2.arg))))),  # associativity mod 2^32 combines const factors
  (UPat(Ops.MUL, dtype=dtypes.i32, src=(UPat(Ops.ADD, src=(UPat.var("a"), UPat.var("b"))), UPat.const(dtype=dtypes.i32, name="c"))),
    lambda a, b, c: UOp(Ops.ADD, dtypes.i32, (UOp(Ops.MUL, dtypes.i32, (a, c)), UOp(Ops.MUL, dtypes.i32, (b, c))))),  # distributivity mod 2^32
  (UPat(Ops.MUL, dtype=dtypes.i32, src=(UPat.var("a"), UPat.var("b"))),
    lambda a, b: UOp(Ops.MUL, dtypes.i32, (b, a)) if a.op is not Ops.CONST and b.op is not Ops.CONST and a._id > b._id else None),  # canonical operand order mod 2^32
  (UPat(Ops.ADD, dtype=dtypes.i32, name="x"), _canon_add),  # flattens sums, collects like terms, combines consts mod 2^32

  # 4. Interval bounds rules (i32)
  (UPat(Ops.CMPLT, src=(UPat.var("a", dtype=dtypes.i32), UPat.var("b", dtype=dtypes.i32))), _bounds_cmplt),  # interval separation proves <
  (UPat(Ops.CMPEQ, src=(UPat.var("a", dtype=dtypes.i32), UPat.var("b", dtype=dtypes.i32))), _bounds_cmpeq),  # disjoint intervals disprove ==
  (UPat(Ops.CMPNE, src=(UPat.var("a", dtype=dtypes.i32), UPat.var("b", dtype=dtypes.i32))), _bounds_cmpne),  # disjoint intervals prove !=
  (UPat(Ops.MAX, dtype=dtypes.i32, src=(UPat.var("a"), UPat.var("b"))), _bounds_max),  # non-overlapping interval picks max
  (UPat(Ops.MIN, dtype=dtypes.i32, src=(UPat.var("a"), UPat.var("b"))), _bounds_min),  # non-overlapping interval picks min
  (UPat(dtype=dtypes.i32, name="x"), _single_point_const),  # interval [c, c] implies constant c

  # 5. Division and modulo by positive constant (non-negative, non-overflowing linear sums)
  (UPat(Ops.DIV, dtype=dtypes.i32, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, name="c"))), _div_const),  # linear-sum division split
  (UPat(Ops.MOD, dtype=dtypes.i32, src=(UPat.var("a"), UPat.const(dtype=dtypes.i32, name="c"))), _mod_const),  # linear-sum & small modulo
])


def simplify(u: UOp) -> UOp:
  """Simplify a UOp graph using the sound symbolic rule set."""
  return graph_rewrite(u, symbolic_pm)
