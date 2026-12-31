"""Hypothesis soundness fuzzer for the Week 1 i32 symbolic simplifier & interval bounds."""
from __future__ import annotations
from hypothesis import given, settings, strategies as st
from uc.dtype import dtypes
from uc.errors import CompileError
from uc.symbolic import bounds, exec_alu, exec_cast, simplify
from uc.uop import Ops, UOp

X = UOp(Ops.VAR, dtypes.i32, (), (-8, 8, "fx"))
Y = UOp(Ops.VAR, dtypes.i32, (), (-8, 8, "fy"))
Z = UOp(Ops.VAR, dtypes.i32, (), (0, 7, "fz"))

_BIN_I32 = [Ops.ADD, Ops.SUB, Ops.MUL, Ops.MAX, Ops.MIN, Ops.AND, Ops.OR, Ops.XOR]
_CMP_I32 = [Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE]


@st.composite
def i32_expr(draw, max_depth: int = 3) -> UOp:
  if max_depth <= 0:
    kind = draw(st.sampled_from(["x", "y", "z", "c"]))
    if kind == "x": return X
    if kind == "y": return Y
    if kind == "z": return Z
    return UOp.const(dtypes.i32, draw(st.integers(min_value=-16, max_value=16)))
  kind = draw(st.sampled_from(["leaf", "neg", "bin", "divmod", "shift", "where"]))
  if kind == "leaf":
    return draw(i32_expr(0))
  if kind == "neg":
    return UOp(Ops.NEG, dtypes.i32, (draw(i32_expr(max_depth - 1)),))
  if kind == "bin":
    op = draw(st.sampled_from(_BIN_I32))
    a = draw(i32_expr(max_depth - 1))
    b = draw(i32_expr(max_depth - 1))
    return UOp(op, dtypes.i32, (a, b))
  if kind == "divmod":
    op = draw(st.sampled_from([Ops.DIV, Ops.MOD]))
    a = draw(i32_expr(max_depth - 1))
    c = draw(st.sampled_from([1, 2, 3, 4, 5, 7, -2, -3]))
    return UOp(op, dtypes.i32, (a, UOp.const(dtypes.i32, c)))
  if kind == "shift":
    op = draw(st.sampled_from([Ops.SHL, Ops.SHR]))
    a = draw(i32_expr(max_depth - 1))
    k = draw(st.integers(min_value=0, max_value=5))
    return UOp(op, dtypes.i32, (a, UOp.const(dtypes.i32, k)))
  # where(cmp(a, b), t, f)
  cmp_op = draw(st.sampled_from(_CMP_I32))
  ca = draw(i32_expr(max_depth - 1))
  cb = draw(i32_expr(max_depth - 1))
  cond = UOp(cmp_op, dtypes.bool, (ca, cb))
  t = draw(i32_expr(max_depth - 1))
  f = draw(i32_expr(max_depth - 1))
  return UOp(Ops.WHERE, dtypes.i32, (cond, t, f))


def _eval(u: UOp, env: dict[UOp, int]):
  memo: dict[UOp, object] = {}
  for n in u.toposort():
    if n.op is Ops.CONST:
      memo[n] = n.arg
    elif n.op is Ops.VAR:
      memo[n] = env[n]
    elif n.op is Ops.CAST:
      memo[n] = exec_cast(n.src[0].dtype, n.dtype, memo[n.src[0]])
    else:
      memo[n] = exec_alu(n.op, n.src[0].dtype, tuple(memo[s] for s in n.src))
  return memo[u]


@settings(max_examples=120, deadline=None)
@given(expr=i32_expr(3))
def test_symbolic_soundness_and_bounds(expr: UOp):
  lo, hi = bounds(expr)
  simp = simplify(expr)
  slo, shi = bounds(simp)
  pts = [
    {X: xv, Y: yv, Z: zv}
    for xv in (-8, -1, 0, 1, 8)
    for yv in (-8, -1, 0, 1, 8)
    for zv in (0, 3, 7)
  ]
  for env in pts:
    try:
      v_orig = _eval(expr, env)
      v_simp = _eval(simp, env)
    except CompileError:
      continue
    assert v_orig == v_simp, f"unsound rewrite: {expr.render()}\n=>\n{simp.render()}\nat {env}: {v_orig} != {v_simp}"
    assert lo <= v_orig <= hi, f"unsound bounds [{lo}, {hi}] for {v_orig} at {env}"
    assert slo <= v_simp <= shi, f"unsound simp bounds [{slo}, {shi}] for {v_simp} at {env}"
