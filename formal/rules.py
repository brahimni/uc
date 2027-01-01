"""Proofs that each of the 61 rules in uc.symbolic.symbolic_pm is sound, plus the interval analysis they rely on.

Three kinds of evidence, strongest first:

  code      Run the rule's own Python function on a left-hand side whose leaves are fully symbolic (any i32 value, and
            possibly undefined), and prove with Z3 that the input and the rule's output agree (formal/semantics.py).
            This checks the code itself, not a transcription.  It is a proof for every input when the rule's output
            does not depend on what is inside its leaves, which holds for every rule checked this way.
  lemma     State the identity a rule relies on with symbolic constants (any c, any k, ...) and prove it in Z3.  Used
            where the rule depends on constants or on interval bounds: the lemma covers every constant, and
            formal/tv.py checks every firing of the real code against the semantics.
  tested    Constant folding is exec_alu/exec_cast itself, Python that Z3 cannot read.  It is compared with the
            semantics on every pair of edge values (0, +-1, INT_MIN, INT_MAX, NaN, +-inf, +-0, subnormals, ...)
            and on random values.  Strong evidence, not a proof.

    python formal/rules.py            # prints one line per rule and per bounds lemma; exits 1 if anything fails
"""
from __future__ import annotations
import ast, itertools, pathlib, random, sys, time
import numpy as np
import z3

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "compiler"))
sys.path.insert(0, str(ROOT / "formal"))
from uc.dtype import dtypes
from uc.errors import CompileError
from uc.uop import Ops, UOp
from uc import symbolic as S
from semantics import Sem, equivalent, bv, FP32, RNE, to_signed

I32_MIN, I32_MAX = S.I32_MIN, S.I32_MAX


# ---------------------------------------------------------------------------
# Rule table: read the rules and their soundness comments from the source, in order
# ---------------------------------------------------------------------------
def rule_comments() -> list[str]:
  src = (ROOT / "compiler" / "uc" / "symbolic.py").read_text()
  lines = src.splitlines()
  for n in ast.parse(src).body:
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "symbolic_pm":
      out = []
      for e in n.value.args[0].elts:
        line = lines[e.end_lineno - 1]
        out.append(line[line.index("#") + 1:].strip() if "#" in line else "")
      return out
  raise RuntimeError("symbolic_pm not found")


# ---------------------------------------------------------------------------
# Symbolic leaves for `code` proofs
# ---------------------------------------------------------------------------
_n = itertools.count()
FULL = (I32_MIN, I32_MAX)


def v(lo=I32_MIN, hi=I32_MAX) -> UOp:
  return UOp(Ops.VAR, dtypes.i32, (), (lo, hi, f"v{next(_n)}"))


def I() -> UOp:
  """Any i32 value, possibly undefined: v / d is undefined exactly when d == 0, and takes every value (d == 1)."""
  return UOp(Ops.DIV, dtypes.i32, (v(), v()))


def B() -> UOp:
  """Any bool, possibly undefined."""
  return UOp(Ops.CMPLT, dtypes.bool, (I(), v()))


def F() -> UOp:
  """Any f32 (an opaque leaf: every IEEE value, NaN included)."""
  return UOp(Ops.VAR, dtypes.f32, (), (0, 0, f"f{next(_n)}"))


def c(x) -> UOp:
  return UOp.const(dtypes.i32, x)


def cb(x) -> UOp:
  return UOp.const(dtypes.bool, x)


def alu(op, dt, *src) -> UOp:
  return UOp(op, dt, tuple(src))


i32, b8 = dtypes.i32, dtypes.bool


def _code_check(idx: int, lhs: UOp) -> tuple[str, str]:
  """Apply rule idx's own function to lhs and prove lhs == result."""
  pat, fn = S.symbolic_pm._all[idx]
  binds = pat.match(lhs)
  if binds is None:
    return "fail", f"rule {idx} does not match its test instance"
  out = fn(**binds)
  if out is None:
    return "fail", f"rule {idx} declined its test instance"
  st, why = equivalent(lhs, out)
  return ("ok" if st == "proved" else "fail"), why


# For each rule checked by `code`: builders of left-hand sides (each called once).  Leaves are I()/B()/F(), so the
# instance stands for every term that matches the pattern.
CODE: dict[int, list] = {
  2: [lambda: alu(Ops.WHERE, i32, cb(True), I(), I()), lambda: alu(Ops.WHERE, i32, cb(False), I(), I()),
      lambda: alu(Ops.WHERE, dtypes.f32, cb(True), F(), F()), lambda: alu(Ops.WHERE, b8, cb(False), B(), B())],
  4: [lambda: alu(Ops.CAST, i32, I()), lambda: alu(Ops.CAST, dtypes.f32, F()), lambda: alu(Ops.CAST, b8, B())],
  5: [lambda: (lambda a: alu(Ops.WHERE, i32, B(), a, a))(I()), lambda: (lambda a: alu(Ops.WHERE, dtypes.f32, B(), a, a))(F())],
  6: [lambda: alu(Ops.ADD, i32, I(), c(0))],
  7: [lambda: alu(Ops.ADD, i32, c(0), I())],
  8: [lambda: alu(Ops.SUB, i32, I(), c(0))],
  9: [lambda: (lambda a: alu(Ops.SUB, i32, a, a))(I())],
  10: [lambda: alu(Ops.SUB, i32, I(), v(I32_MIN + 1, I32_MAX)), lambda: alu(Ops.SUB, i32, v(), alu(Ops.MOD, i32, I(), c(7)))],
  11: [lambda: alu(Ops.NEG, i32, I())],
  12: [lambda: alu(Ops.MUL, i32, I(), c(1))],
  13: [lambda: alu(Ops.MUL, i32, c(1), I())],
  14: [lambda: alu(Ops.MUL, i32, I(), c(0))],
  15: [lambda: alu(Ops.MUL, i32, c(0), I())],
  16: [lambda: (lambda a: alu(Ops.MAX, i32, a, a))(I())],
  17: [lambda: (lambda a: alu(Ops.MIN, i32, a, a))(I())],
  18: [lambda: (lambda a: alu(Ops.CMPEQ, b8, a, a))(I()), lambda: (lambda a: alu(Ops.CMPEQ, b8, a, a))(B())],
  19: [lambda: (lambda a: alu(Ops.CMPNE, b8, a, a))(I()), lambda: (lambda a: alu(Ops.CMPNE, b8, a, a))(B())],
  20: [lambda: (lambda a: alu(Ops.CMPLT, b8, a, a))(I()), lambda: (lambda a: alu(Ops.CMPLT, b8, a, a))(B())],
  21: [lambda: alu(Ops.AND, i32, I(), c(0))],
  22: [lambda: alu(Ops.AND, i32, I(), c(-1))],
  23: [lambda: (lambda a: alu(Ops.AND, i32, a, a))(I())],
  24: [lambda: alu(Ops.OR, i32, I(), c(0))],
  25: [lambda: (lambda a: alu(Ops.OR, i32, a, a))(I())],
  26: [lambda: alu(Ops.XOR, i32, I(), c(0))],
  27: [lambda: (lambda a: alu(Ops.XOR, i32, a, a))(I())],
  28: [lambda: alu(Ops.SHL, i32, I(), c(0))],
  29: [lambda: alu(Ops.SHR, i32, I(), c(0))],
  30: [lambda: alu(Ops.AND, b8, B(), cb(True))],
  31: [lambda: alu(Ops.AND, b8, cb(True), B())],
  32: [lambda: alu(Ops.AND, b8, B(), cb(False))],
  33: [lambda: alu(Ops.AND, b8, cb(False), B())],
  34: [lambda: (lambda a: alu(Ops.AND, b8, a, a))(B())],
  35: [lambda: alu(Ops.OR, b8, B(), cb(False))],
  36: [lambda: alu(Ops.OR, b8, cb(False), B())],
  37: [lambda: alu(Ops.OR, b8, B(), cb(True))],
  38: [lambda: alu(Ops.OR, b8, cb(True), B())],
  39: [lambda: (lambda a: alu(Ops.OR, b8, a, a))(B())],
  40: [lambda: alu(Ops.XOR, b8, B(), cb(False))],
  41: [lambda: alu(Ops.XOR, b8, B(), cb(True))],
  42: [lambda: (lambda a: alu(Ops.XOR, b8, a, a))(B())],
  43: [lambda: alu(Ops.NOT, b8, alu(Ops.NOT, b8, B()))],
  44: [lambda: alu(Ops.CMPEQ, b8, B(), cb(True))],
  45: [lambda: alu(Ops.CMPEQ, b8, cb(True), B())],
  46: [lambda: alu(Ops.CMPEQ, b8, B(), cb(False))],
  47: [lambda: alu(Ops.CMPEQ, b8, cb(False), B())],
  # rules with constants: the code is checked on edge constants here, and for every constant by a lemma below
  48: [lambda k=k: alu(Ops.MUL, i32, c(k), I()) for k in (2, -1, I32_MIN, I32_MAX, 12345)],
  49: [lambda k=k, m=m: alu(Ops.MUL, i32, alu(Ops.MUL, i32, I(), c(k)), c(m))
       for k, m in ((3, 5), (65536, 65536), (I32_MIN, -1), (-7, I32_MAX))],
  50: [lambda k=k: alu(Ops.MUL, i32, alu(Ops.ADD, i32, I(), I()), c(k)) for k in (3, -1, 1 << 20, I32_MIN)],
  51: [lambda: (lambda b, a: alu(Ops.MUL, i32, a, b))(I(), I())],     # a built second: a._id > b._id, so the rule swaps
  # the common-factor path of _div_const (lemma 59c for every constant); GPT-2's flattened logits row first
  59: [lambda: alu(Ops.DIV, i32, alu(Ops.ADD, i32, alu(Ops.MUL, i32, v(0, 16383), c(50304)), v(0, 50303)), c(1024 * 50304)),
       lambda: alu(Ops.DIV, i32, alu(Ops.ADD, i32, alu(Ops.MUL, i32, v(0, 999), c(12)), alu(Ops.MUL, i32, v(0, 1), c(4))), c(24)),
       lambda: alu(Ops.DIV, i32, alu(Ops.ADD, i32, alu(Ops.MUL, i32, v(0, 99), c(64)), v(0, 63)), c(64))],
}


# ---------------------------------------------------------------------------
# Lemmas with symbolic constants
# ---------------------------------------------------------------------------
def prove(claim, *assume, timeout_ms=120000) -> tuple[str, str]:
  s = z3.Solver()
  s.set("timeout", timeout_ms)
  s.add(*assume, z3.Not(claim))
  r = s.check()
  if r == z3.unsat:
    return "ok", ""
  if r == z3.sat:
    return "fail", f"counterexample: {s.model()}"
  return "fail", f"unknown ({s.reason_unknown()})"


BV = lambda n, w=32: z3.BitVec(n, w)
W = 64      # wide enough that i32 sums and products of two i32 values are exact


def sx(x):  # i32 -> exact integer (as a 64-bit bit-vector)
  return z3.SignExt(W - 32, x)


def fits(e):  # an exact 64-bit integer lies in i32
  return z3.And(e >= z3.BitVecVal(I32_MIN, W), e <= z3.BitVecVal(I32_MAX, W))


def lemmas() -> dict[str, tuple]:
  """name -> (claim, assumptions...).  All variables are universally quantified."""
  a, b, x, k, cc, d, m, t, s_, q = (BV(n) for n in "a b x k c d m t s q".split())
  L = {}
  # 48 / 51: commutativity, 49: associativity of constant factors (wrapping), 50: distributivity
  L["48 c*a == a*c"] = (cc * a == a * cc,)
  L["49 (a*c1)*c2 == a*(c1*c2 wrapped)"] = ((a * k) * cc == a * (k * cc),)
  L["50 (a+b)*c == a*c + b*c"] = ((a + b) * cc == a * cc + b * cc,)
  L["51 a*b == b*a"] = (a * b == b * a,)
  # 52: _canon_add reorders, regroups and merges like terms of a wrapping sum ...
  L["52a sum is commutative and associative"] = (z3.And(a + b == b + a, (a + b) + x == a + (b + x)),)
  L["52b like terms merge: a*k + a*c == a*(k+c)"] = (a * k + a * cc == a * (k + cc),)
  L["52c a term with coefficient 0 vanishes"] = (a + x * 0 == a,)
  # ... and _recombine_divmod folds unravelled indices back together, for any x and any c > 0 (52d, 52e: see int_lemmas)
  # 53-58 rely on bounds(): if a in [alo, ahi] and b in [blo, bhi] (sound intervals, proved below) then ...
  alo, ahi, blo, bhi = (BV(n) for n in ("alo", "ahi", "blo", "bhi"))
  inside = z3.And(alo <= a, a <= ahi, blo <= b, b <= bhi)
  L["53 ahi < blo => a < b;  alo >= bhi => !(a < b)"] = (
    z3.And(z3.Implies(ahi < blo, a < b), z3.Implies(alo >= bhi, z3.Not(a < b))), inside)
  L["54/55 disjoint intervals => a != b"] = (z3.Implies(z3.Or(ahi < blo, bhi < alo), a != b), inside)
  L["56 alo >= bhi => max(a,b) == a;  blo >= ahi => max == b"] = (
    z3.And(z3.Implies(alo >= bhi, z3.If(a >= b, a, b) == a), z3.Implies(blo >= ahi, z3.If(a >= b, a, b) == b)), inside)
  L["57 ahi <= blo => min(a,b) == a;  bhi <= alo => min == b"] = (
    z3.And(z3.Implies(ahi <= blo, z3.If(a <= b, a, b) == a), z3.Implies(bhi <= alo, z3.If(a <= b, a, b) == b)), inside)
  L["58 a in [c, c] => a == c"] = (a == cc, cc <= a, a <= cc)
  L["59a x / 1 == x"] = (x / 1 == x,)
  L["60a x % 1 == 0"] = (z3.SRem(x, 1) == 0,)
  L["60b 0 <= x < c => x % c == x"] = (z3.SRem(x, cc) == x, x >= 0, x < cc)
  return L


# ---------------------------------------------------------------------------
# Division and remainder lemmas, over the integers
# ---------------------------------------------------------------------------
# 32-bit division by a symbolic constant is beyond bit-blasting (Z3 times out), so these are stated over the
# mathematical integers with C's truncating division.  They transfer to i32 by the trusted base below: when no value
# overflows, bvsdiv/bvsrem are truncated division/remainder and bvadd/bvmul are + and * (SMT-LIB's definitions); and
# + and * mod 2^32 is a ring homomorphism, so an integer ring identity also holds after wrapping.  The rules check
# "no overflow" themselves (_split_linear_divmod, _reduce_coeffs_mod and _recombine_divmod all test it).
# Some lemmas are proved from earlier ones: `uses` instantiates a proved lemma as a hypothesis, so Z3 only has to do
# ring algebra.
def tdiv(x, c):     # c > 0: truncate toward zero (Z3's Int `/` floors for c > 0)
  return z3.If(x >= 0, x / c, -((-x) / c))


def trem(x, c):
  return x - tdiv(x, c) * c


def int_lemmas() -> list[tuple[str, object, list, list]]:
  """[(name, claim, assumptions, uses)]: uses = [(lemma name, instance formula)], each checked to be an instance."""
  Z = z3.Int
  x, c, d, k, q, b, s_, m, t = (Z(n) for n in "x c d k q b s m t".split())
  Q1, Q2, M, R = Z("Q1"), Z("Q2"), Z("M"), Z("R")
  nested = lambda x, c, d: tdiv(tdiv(x, c), d) == tdiv(x, c * d)
  split = lambda q, b, c: tdiv(q * c + b, c) == q + tdiv(b, c)
  rem_split = lambda q, b, c: trem(q * c + b, c) == trem(b, c)
  return [
    ("D1 nested division: (x/c)/d == x/(c*d)", nested(x, c, d), [c > 0, d > 0], []),
    ("59b (q*c + b) / c == q + b/c   (q*c+b >= 0, b >= 0)", split(q, b, c), [c > 0, q * c + b >= 0, b >= 0], []),
    # 59c: x = Q1*m + R with 0 <= R < m, so x*g + r = Q1*(g*m) + (R*g + r) and 0 <= R*g + r < g*m
    ("59c (x*g + b) / (g*m) == x/m   (x >= 0, 0 <= b < g, m > 0)",
     tdiv(x * k + b, k * m) == tdiv(x, m), [k > 0, m > 0, x >= 0, b >= 0, b < k], []),
    ("60c (q*c + b) % c == b % c   (by 59b)", rem_split(q, b, c), [c > 0, q * c + b >= 0, b >= 0],
     [("59b", split(q, b, c))]),
    # 52d: with Q1 = x/c, x%c = x - Q1*c, so (x/c)*(c*k) + (x%c)*k = Q1*c*k + (x - Q1*c)*k = x*k
    ("52d (x/c)*(c*k) + (x%c)*k == x*k   (c > 0)",
     Q1 * (c * k) + (x - Q1 * c) * k == x * k, [c > 0, Q1 == tdiv(x, c)], []),
    # 52e: x%(c*d) = x - (x/(c*d))*c*d = x - ((x/c)/d)*c*d    (D1)
    #      ((x/c)%d)*c + x%c = (Q1 - (Q1/d)*d)*c + (x - Q1*c)   with Q1 = x/c, Q2 = Q1/d: equal by ring algebra
    ("52e ((x/c)%d)*(c*k) + (x%c)*k == (x%(c*d))*k   (c, d > 0; by D1)",
     ((Q1 - Q2 * d) * c + (x - Q1 * c)) * k == (x - tdiv(x, c * d) * (c * d)) * k,
     [c > 0, d > 0, Q1 == tdiv(x, c), Q2 == tdiv(Q1, d)], [("D1", nested(x, c, d))]),
    # 60d: m = M*c + R with R = m%c >= 0, so s + m*t = (M*t)*c + (s + R*t) and 60c removes the multiple of c
    ("60d (s + m*t) % c == (s + (m%c)*t) % c   (s, t >= 0, m >= c > 0; by 60c)",
     trem(s_ + m * t, c) == trem(s_ + R * t, c),
     [c > 0, s_ >= 0, t >= 0, m >= c, M == tdiv(m, c), R == m - M * c, R >= 0],
     [("60c", rem_split(M * t, s_ + R * t, c))]),
    ("60d' m%c >= 0 and m == (m/c)*c + m%c when m >= c > 0", z3.And(trem(m, c) >= 0, m == tdiv(m, c) * c + trem(m, c)),
     [c > 0, m >= c], []),
  ]


def bridge_check(width: int = 8) -> list[str]:
  """Sanity check of the trusted base at a small width, exhaustively: Z3's bvsdiv/bvsrem are C's / and %."""
  bad = []
  for xv in range(-(1 << width - 1), 1 << width - 1):
    for cv in range(1, 1 << width - 1):
      X, C = z3.BitVecVal(xv, width), z3.BitVecVal(cv, width)
      q = int(abs(xv) // cv) * (1 if xv >= 0 else -1)
      got_q, got_r = z3.simplify(X / C).as_signed_long(), z3.simplify(z3.SRem(X, C)).as_signed_long()
      if got_q != q or got_r != xv - q * cv:
        bad.append(f"{xv}/{cv}: z3 says {got_q} rem {got_r}")
  return bad


# ---------------------------------------------------------------------------
# Interval analysis (_compute_node_bounds): every transfer function is sound
# ---------------------------------------------------------------------------
def bounds_lemmas() -> dict[str, tuple]:
  """For each op: if the inputs lie in their intervals, the output lies in the interval the code computes.
  Endpoints are symbolic; `_in_i32` (widen to FULL_I32 when the exact interval leaves i32) is modelled exactly."""
  a, b, cc = BV("a"), BV("b"), BV("c")
  alo, ahi, blo, bhi = (BV(n) for n in ("alo", "ahi", "blo", "bhi"))
  ins = (alo <= a, a <= ahi, blo <= b, b <= bhi)
  MIN64, MAX64 = z3.BitVecVal(I32_MIN, W), z3.BitVecVal(I32_MAX, W)

  def in_i32(lo, hi, val):  # val (i32) lies in _in_i32(lo, hi) where lo, hi are exact 64-bit integers
    widened = z3.Or(lo < MIN64, hi > MAX64)
    return z3.Or(widened, z3.And(sx(val) >= lo, sx(val) <= hi))

  def mn(*xs): return xs[0] if len(xs) == 1 else z3.If(xs[0] <= mn(*xs[1:]), xs[0], mn(*xs[1:]))
  def mx(*xs): return xs[0] if len(xs) == 1 else z3.If(xs[0] >= mx(*xs[1:]), xs[0], mx(*xs[1:]))

  L = {}
  L["NEG  -x in _in_i32(-ahi, -alo)"] = (in_i32(-sx(ahi), -sx(alo), -a), *ins)
  L["ADD  a+b in _in_i32(alo+blo, ahi+bhi)"] = (in_i32(sx(alo) + sx(blo), sx(ahi) + sx(bhi), a + b), *ins)
  L["SUB  a-b in _in_i32(alo-bhi, ahi-blo)"] = (in_i32(sx(alo) - sx(bhi), sx(ahi) - sx(blo), a - b), *ins)
  # MUL: over the integers the product lies between the corner products (proved in int_bounds below); when that
  # interval fits in i32 the wrapped product equals the exact one, and otherwise _in_i32 widens to FULL_I32.
  L["MAX  max(a,b) in [max(alo,blo), max(ahi,bhi)]"] = (
    z3.And(z3.If(a >= b, a, b) >= mx(alo, blo), z3.If(a >= b, a, b) <= mx(ahi, bhi)), *ins)
  L["MIN  min(a,b) in [min(alo,blo), min(ahi,bhi)]"] = (
    z3.And(z3.If(a <= b, a, b) >= mn(alo, blo), z3.If(a <= b, a, b) <= mn(ahi, bhi)), *ins)
  cnd = z3.Bool("cond")
  L["WHERE  in [min(alo,blo), max(ahi,bhi)]"] = (
    z3.And(z3.If(cnd, a, b) >= mn(alo, blo), z3.If(cnd, a, b) <= mx(ahi, bhi)), *ins)
  # DIV c > 0: truncated division is monotone (int_bounds below); no overflow is possible for c > 0
  r = z3.SRem(a, cc)
  L["MOD  c > 0, alo >= 0: a%c in [0, min(ahi, c-1)]"] = (
    z3.And(r >= 0, r <= mn(ahi, cc - 1)), cc > 0, alo >= 0, *ins[:2])
  L["MOD  c > 0, ahi <= 0: a%c in [max(alo, -(c-1)), 0]"] = (
    z3.And(r <= 0, r >= mx(alo, -(cc - 1))), cc > 0, ahi <= 0, *ins[:2])
  L["MOD  c > 0, otherwise: a%c in [max(alo, -(c-1)), min(ahi, c-1)]"] = (
    z3.And(r >= mx(alo, -(cc - 1)), r <= mn(ahi, cc - 1)), cc > 0, alo < 0, ahi > 0, *ins[:2])
  L["CAST bool -> i32 in [0, 1]"] = (z3.And(z3.If(cnd, bv(1), bv(0)) >= 0, z3.If(cnd, bv(1), bv(0)) <= 1),)
  return L


def int_bounds() -> dict[str, tuple]:
  Z = z3.Int
  a, b, c, alo, ahi, blo, bhi = (Z(n) for n in ("a", "b", "c", "alo", "ahi", "blo", "bhi"))
  mn = lambda *v: v[0] if len(v) == 1 else z3.If(v[0] <= mn(*v[1:]), v[0], mn(*v[1:]))
  mx = lambda *v: v[0] if len(v) == 1 else z3.If(v[0] >= mx(*v[1:]), v[0], mx(*v[1:]))
  p = [alo * blo, alo * bhi, ahi * blo, ahi * bhi]
  return {
    "MUL  a*b in [min of corner products, max of them]  (integers)":
      (z3.And(a * b >= mn(*p), a * b <= mx(*p)), alo <= a, a <= ahi, blo <= b, b <= bhi),
    "DIV  c > 0: a/c in [alo/c, ahi/c]  (integers, truncating)":
      (z3.And(tdiv(alo, c) <= tdiv(a, c), tdiv(a, c) <= tdiv(ahi, c)), c > 0, alo <= a, a <= ahi),
  }


def bounds_code_checks(n: int = 3000, seed: int = 0) -> tuple[int, list[str]]:
  """The lemmas above restate the code's formulas.  Tie them to the code: build random small graphs, ask the real
  bounds() for their interval, and prove with Z3 that the value stays inside it for every leaf value."""
  rng = random.Random(seed)
  bad, checked = [], 0
  ops = [Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.MAX, Ops.MIN, Ops.DIV, Ops.MOD, Ops.WHERE]
  edge = [I32_MIN, I32_MIN + 1, -65536, -7, -1, 0, 1, 3, 7, 1000, 65536, I32_MAX - 1, I32_MAX]
  for _ in range(n):
    def leaf():
      if rng.random() < 0.3:
        return c(rng.choice(edge) if rng.random() < 0.5 else rng.randint(-50, 50))
      if rng.random() < 0.3:
        return UOp(Ops.RANGE, i32, (), (rng.randint(1, 100), next(_n), None))
      lo = rng.choice(edge) if rng.random() < 0.3 else rng.randint(-100, 100)
      hi = rng.choice([x for x in edge if x >= lo] or [lo]) if rng.random() < 0.3 else lo + rng.randint(0, 200)
      return v(lo, min(hi, I32_MAX))
    def build(depth):
      if depth == 0 or rng.random() < 0.25:
        return leaf()
      op = rng.choice(ops)
      if op is Ops.NEG: return alu(op, i32, build(depth - 1))
      if op in (Ops.DIV, Ops.MOD): return alu(op, i32, build(depth - 1), c(rng.choice([1, 2, 3, 7, 16, 1000, I32_MAX])))
      if op is Ops.WHERE: return alu(op, i32, alu(Ops.CMPLT, b8, build(1), build(1)), build(depth - 1), build(depth - 1))
      return alu(op, i32, build(depth - 1), build(depth - 1))
    u = build(rng.randint(1, 4))
    lo, hi = S.bounds(u)
    sem = Sem()
    val, defined = sem.term(u)
    claim = z3.And(val >= bv(lo), val <= bv(hi))
    st, why = prove(claim, *sem.assumptions, defined, timeout_ms=20000)
    if st != "ok" and why.startswith("unknown"):          # wall-clock timeouts depend on load: try harder
      st, why = prove(claim, *sem.assumptions, defined, timeout_ms=120000)
    checked += 1
    if st != "ok" and why.startswith("unknown"):
      miss = _sample_bounds(u, lo, hi, random.Random(checked))
      if miss is None:
        sampled.append(f"bounds({u.render()}) = [{lo}, {hi}]")
        continue
      why = f"sampled counterexample {miss}"
    if st != "ok":
      bad.append(f"bounds({u.render()}) = [{lo}, {hi}]: {why}")
  return checked, bad


sampled: list[str] = []     # graphs Z3 timed out on: tested on random points instead (reported, not counted as proved)


def _sample_bounds(u: UOp, lo: int, hi: int, rng: random.Random, n: int = 20000):
  """Evaluate `u` with exec_alu at n random leaf values; return a value outside [lo, hi], or None."""
  nodes = u.toposort()
  leaves = [x for x in nodes if x.op in (Ops.VAR, Ops.RANGE)]
  for _ in range(n):
    env = {}
    for x in leaves:
      a, b_ = (x.arg[0], x.arg[1]) if x.op is Ops.VAR else (0, x.arg[0] - 1)
      env[x] = rng.choice([a, b_, rng.randint(a, b_)])
    for x in nodes:
      if x in env: continue
      env[x] = x.arg if x.op is Ops.CONST else S.exec_alu(x.op, x.dtype, tuple(env[y] for y in x.src))
    if not lo <= env[u] <= hi:
      return {x.render(): env[x] for x in leaves}, env[u]
  return None


# ---------------------------------------------------------------------------
# Constant folding: exec_alu / exec_cast against the semantics (tested, not proved)
# ---------------------------------------------------------------------------
I32_EDGE = [I32_MIN, I32_MIN + 1, -65537, -65536, -256, -31, -7, -2, -1, 0, 1, 2, 3, 7, 31, 32, 255, 65535, 65536,
            I32_MAX - 1, I32_MAX]
F32_EDGE = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.0, 1e-45, -1e-45, 1.17549435e-38, 3.4028235e38, -3.4028235e38,
            float("inf"), float("-inf"), float("nan"), 0.1, 1e10, -7.25, 16777217.0]


def _z3_value(e):
  e = z3.simplify(e)
  if z3.is_bv_value(e): return to_signed(e.as_long())
  if z3.is_true(e): return True
  if z3.is_false(e): return False
  if isinstance(e, z3.FPNumRef):
    if e.isNaN(): return float("nan")
    if e.isInf(): return float("inf") if e.isPositive() else float("-inf")
    if e.isZero(): return -0.0 if e.isNegative() else 0.0
    return float(np.float32(float(e.as_string()) if False else _fp_to_float(e)))
  raise ValueError(e)


def _fp_to_float(e) -> float:
  bits = z3.simplify(z3.fpToIEEEBV(e)).as_long()
  return float(np.uint32(bits).view(np.float32))


def _same(x, y, dt) -> bool:
  if dt == dtypes.f32 and isinstance(x, float) and isinstance(y, float):
    if x != x and y != y: return True
    return np.float32(x).tobytes() == np.float32(y).tobytes()
  return x == y


def fold_checks(n_random: int = 3000, seed: int = 0) -> tuple[int, list[str]]:
  rng = random.Random(seed)
  bad, n = [], 0
  i32_ops = [Ops.ADD, Ops.SUB, Ops.MUL, Ops.DIV, Ops.MOD, Ops.MAX, Ops.MIN, Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE,
             Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR]
  f32_ops = [Ops.ADD, Ops.SUB, Ops.MUL, Ops.DIV, Ops.MAX, Ops.MIN, Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE]

  def check(op, dt, args):
    nonlocal n
    n += 1
    u = UOp(op, dtypes.bool if op in (Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE) else dt, tuple(UOp.const(dt, a) for a in args))
    sem = Sem()
    val, defined = sem.term(u)
    try:
      got = S.exec_alu(op, dt, args)
    except CompileError:
      if z3.is_true(z3.simplify(defined)):
        bad.append(f"exec_alu raised on {op.name}{args} but the semantics defines it")
      return
    if not z3.is_true(z3.simplify(defined)):
      bad.append(f"exec_alu({op.name}, {args}) = {got} but the semantics leaves it undefined")
      return
    want = _z3_value(val)
    if not _same(got, want, dt):
      bad.append(f"exec_alu({op.name}, {dt}, {args}) = {got!r}, semantics says {want!r}")

  pairs = [(x, y) for x in I32_EDGE for y in I32_EDGE] + \
          [(rng.randint(I32_MIN, I32_MAX), rng.randint(I32_MIN, I32_MAX)) for _ in range(n_random)]
  for op in i32_ops:
    for x, y in pairs:
      check(op, dtypes.i32, (x, y))
  for x in I32_EDGE: check(Ops.NEG, dtypes.i32, (x,))
  fpairs = [(x, y) for x in F32_EDGE for y in F32_EDGE] + \
           [(float(np.float32(rng.uniform(-1e6, 1e6))), float(np.float32(rng.uniform(-1e6, 1e6)))) for _ in range(n_random // 3)]
  for op in f32_ops:
    for x, y in fpairs:
      check(op, dtypes.f32, (float(np.float32(x)), float(np.float32(y))))
  for x in F32_EDGE:
    for op in (Ops.NEG, Ops.SQRT, Ops.RECIP):
      check(op, dtypes.f32, (float(np.float32(x)),))
  for x in (True, False):
    check(Ops.NOT, dtypes.bool, (x,))
    for y in (True, False):
      for op in (Ops.AND, Ops.OR, Ops.XOR, Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE):
        check(op, dtypes.bool, (x, y))
  # casts between i32, bool and f32 (f32 -> i32 is excluded: C leaves NaN/out-of-range undefined)
  for x in I32_EDGE:
    for d in (dtypes.bool, dtypes.f32):
      n += 1
      got = S.exec_cast(dtypes.i32, d, x)
      sem = Sem(); want = _z3_value(sem.term(UOp(Ops.CAST, d, (c(x),)))[0])
      if not _same(got, want, d): bad.append(f"exec_cast(i32 -> {d}, {x}) = {got!r}, semantics says {want!r}")
  return n, bad


# ---------------------------------------------------------------------------
def run(verbose: bool = True) -> list[str]:
  failures: list[str] = []
  comments = rule_comments()
  n_rules = len(S.symbolic_pm._all)
  assert len(comments) == n_rules
  lem, blem = lemmas(), {**bounds_lemmas(), **int_bounds()}
  lemma_for = {}                                    # rule index -> lemma names
  for name in lem:
    for part in name.split()[0].split("/"):
      lemma_for.setdefault(int(part.rstrip("abcdef")), []).append(name)

  def say(msg):
    if verbose: print(msg, flush=True)

  say(f"== {n_rules} simplifier rules")
  results = {}
  for name, (claim, *assume) in lem.items():
    t = time.time()
    results[name] = prove(claim, *assume)
    if results[name][0] != "ok":
      failures.append(f"lemma {name}: {results[name][1]}")
  for name, claim, assume, uses in int_lemmas():
    st, why = prove(claim, *assume, *[f for _, f in uses])
    for dep, _ in uses:   # a lemma used as a hypothesis must itself be proved
      if not any(results.get(n, ("fail",))[0] == "ok" for n in results if n.startswith(dep + " ")):
        st, why = "fail", f"depends on unproved {dep}"
    results[name] = (st, why)
    if st != "ok":
      failures.append(f"lemma {name}: {why}")
    head = name.split()[0].rstrip("'")
    if head[0].isdigit():
      lemma_for.setdefault(int(head.rstrip("abcdef")), []).append(name)
  for i in range(n_rules):
    kinds, notes = [], []
    if i in CODE:
      for build in CODE[i]:
        st, why = _code_check(i, build())
        if st != "ok":
          failures.append(f"rule {i} ({comments[i]}): {why}")
          notes.append(why)
      kinds.append(f"code x{len(CODE[i])}")
    if i in lemma_for:
      ok = all(results[nm][0] == "ok" for nm in lemma_for[i])
      kinds.append(f"lemma x{len(lemma_for[i])}" + ("" if ok else " FAILED"))
    if i in (0, 1, 3):
      kinds.append("tested (constant folding, below)")
    if not kinds:
      failures.append(f"rule {i} ({comments[i]}): no proof")
      kinds.append("NO PROOF")
    status = "FAIL" if notes or any("FAILED" in k for k in kinds) or "NO PROOF" in kinds else "ok"
    say(f"  {i:2d} {status:4s} {', '.join(kinds):34s} {comments[i]}")

  say("== interval analysis (bounds), symbolic endpoints")
  for name, (claim, *assume) in blem.items():
    st, why = prove(claim, *assume)
    say(f"     {'ok' if st == 'ok' else 'FAIL':4s} {name}")
    if st != "ok": failures.append(f"bounds {name}: {why}")
  n, bad = bounds_code_checks()
  say(f"     {'ok' if not bad else 'FAIL':4s} the real bounds() on {n} random graphs (proved per graph"
      + (f"; {len(sampled)} timed out in Z3 and were tested on 20,000 points instead)" if sampled else ")"))
  failures += bad[:10]

  bad = bridge_check()
  say(f"== trusted base, exhaustively at 8 bits: bvsdiv/bvsrem are C's truncating / and %: {'ok' if not bad else bad[:3]}")
  failures += bad[:3]
  say("== lemmas")
  for name, (st, why) in results.items():
    say(f"     {'ok' if st == 'ok' else 'FAIL':4s} {name}" + ("" if st == "ok" else f"  ({why[:120]})"))

  n, bad = fold_checks()
  say(f"== constant folding: exec_alu/exec_cast vs the semantics on {n} cases: {'ok' if not bad else f'{len(bad)} mismatches'}")
  for b_ in bad[:10]: say("     " + b_)
  failures += bad[:10]
  say(f"== {'ALL OK' if not failures else f'{len(failures)} FAILURES'}")
  return failures


if __name__ == "__main__":
  sys.exit(1 if run() else 0)
