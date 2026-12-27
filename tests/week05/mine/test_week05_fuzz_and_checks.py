"""Week 5 checks: no div/mod in index_math_simplifies.uir, Hypothesis movement-op fuzzer, and differential test."""
from __future__ import annotations
import math
import pathlib
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from uc.dtype import dtypes
from uc.errors import AssertFailure, CompileError
from uc.parse import Check, parse_uir, shape_of
from uc.rangeify import _KernelCtx, _flat_index, _lower_expr, _build_kernel
from uc.renderer_c import render_kernel_c
from uc.symbolic import simplify
from uc.ir import BufferAlloc, MemSpace
from uc.linearize import StoreStmt
from uc.uop import Ops, UOp
from uc.uir import run_uir

TESTS_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def test_index_math_simplifies_no_div_mod():
  src = (TESTS_ROOT / "week05" / "index_math_simplifies.uir").read_text()
  prog = parse_uir(src)
  # Lower the assertion root directly and inspect generated C
  chk = prog.checks[0]
  nodes = set()
  stk = list(chk.args)
  while stk:
    n = stk.pop()
    if n in nodes: continue
    nodes.add(n)
    stk.extend(n.src)
  buf_allocs = {}
  for i, n in enumerate(sorted((x for x in nodes if x.op is Ops.TENSOR), key=lambda u: u._id)):
    buf_allocs[n] = BufferAlloc(i, math.prod(n.arg[0]), n.dtype, "CPU:0", MemSpace.GLOBAL)
  ctx = _KernelCtx(buf_allocs=buf_allocs)
  out_ranges = tuple(ctx.new_range(d) for d in shape_of(chk.args[0]))
  largs = [simplify(_lower_expr(a, out_ranges, ctx, set())) for a in chk.args]
  out_a = BufferAlloc(len(buf_allocs), math.prod(shape_of(chk.args[0])), dtypes.bool, "CPU:0", MemSpace.GLOBAL)
  flat = _flat_index(out_ranges, shape_of(chk.args[0]))
  eq = UOp(Ops.CMPEQ, dtypes.bool, tuple(largs))
  k = _build_kernel("idx_check", out_ranges, [eq, flat], ctx, lambda: [StoreStmt(out_a, flat, eq)], extra_params=[out_a])
  c_src = render_kernel_c(k)
  fn_body = c_src.split("int uc_kernel(void **args)", 1)[1]
  assert "uc_idiv" not in fn_body, f"unexpected division in generated C:\n{fn_body}"
  assert "uc_imod" not in fn_body, f"unexpected modulo in generated C:\n{fn_body}"
  assert "/" not in fn_body and "%" not in fn_body, f"unexpected / or % in generated C:\n{fn_body}"


def _np_to_uir_lit(arr: np.ndarray) -> str:
  if arr.ndim == 0:
    return str(int(arr.item()))
  return "[" + " ".join(_np_to_uir_lit(x) for x in arr) + "]"


@st.composite
def movement_chain(draw):
  # Start with a small prime-friendly shape
  shape = draw(st.sampled_from([(6,), (2, 3), (3, 2), (2, 2, 3), (5,), (3, 5)]))
  arr = np.arange(1, math.prod(shape) + 1, dtype=np.int32).reshape(shape)
  lines = [f"%x0 = {_np_to_uir_lit(arr)}"]
  cur_arr = arr
  cur_name = "x0"
  n_ops = draw(st.integers(min_value=2, max_value=4))

  for step in range(1, n_ops + 1):
    nm = f"x{step}"
    choices = ["alu_add", "alu_mul", "neg", "flip", "permute", "pad", "shrink"]
    total = math.prod(cur_arr.shape)
    if total > 0:
      choices.append("reshape")
    if any(d == 1 for d in cur_arr.shape):
      choices.append("expand")
    if cur_arr.ndim >= 2 and all(d > 0 for d in cur_arr.shape):
      choices.append("reduce_last")

    op = draw(st.sampled_from(choices))
    if op == "alu_add":
      c = draw(st.integers(min_value=-5, max_value=5))
      lines.append(f"%{nm} = add %{cur_name} (expand {c} [{ ' '.join(map(str, cur_arr.shape)) }])")
      cur_arr = (cur_arr + np.int32(c)).astype(np.int32)
    elif op == "alu_mul":
      c = draw(st.integers(min_value=-3, max_value=3))
      lines.append(f"%{nm} = mul %{cur_name} (expand {c} [{ ' '.join(map(str, cur_arr.shape)) }])")
      cur_arr = (cur_arr * np.int32(c)).astype(np.int32)
    elif op == "neg":
      lines.append(f"%{nm} = neg %{cur_name}")
      cur_arr = (-cur_arr).astype(np.int32)
    elif op == "flip":
      axes = tuple(sorted(draw(st.lists(st.integers(0, cur_arr.ndim - 1), min_size=1, max_size=cur_arr.ndim, unique=True))))
      lines.append(f"%{nm} = flip %{cur_name} [{' '.join(map(str, axes))}]")
      cur_arr = np.flip(cur_arr, axes).copy()
    elif op == "permute":
      perm = draw(st.permutations(list(range(cur_arr.ndim))))
      lines.append(f"%{nm} = permute %{cur_name} [{' '.join(map(str, perm))}]")
      cur_arr = np.transpose(cur_arr, perm).copy()
    elif op == "pad":
      pairs = [(draw(st.integers(0, 2)), draw(st.integers(0, 2))) for _ in cur_arr.shape]
      # Keep array small
      if any(d + b + e > 9 for d, (b, e) in zip(cur_arr.shape, pairs)):
        continue
      ps = " ".join(f"[{b} {e}]" for b, e in pairs)
      lines.append(f"%{nm} = pad %{cur_name} [{ps}]")
      cur_arr = np.pad(cur_arr, pairs).astype(np.int32)
    elif op == "shrink":
      pairs = []
      for d in cur_arr.shape:
        if d <= 1:
          pairs.append((0, d))
        else:
          s = draw(st.integers(0, d - 1))
          e = draw(st.integers(s + 1, d))
          pairs.append((s, e))
      ps = " ".join(f"[{s} {e}]" for s, e in pairs)
      lines.append(f"%{nm} = shrink %{cur_name} [{ps}]")
      cur_arr = cur_arr[tuple(slice(s, e) for s, e in pairs)].copy()
    elif op == "reshape":
      # Pick a valid factorization of total
      divs = [d for d in range(1, total + 1) if total % d == 0]
      d0 = draw(st.sampled_from(divs))
      new_s = (d0, total // d0) if draw(st.booleans()) else (total,)
      lines.append(f"%{nm} = reshape %{cur_name} [{' '.join(map(str, new_s))}]")
      cur_arr = cur_arr.reshape(new_s)
    elif op == "expand":
      new_s = tuple(draw(st.integers(1, 3)) if d == 1 else d for d in cur_arr.shape)
      if math.prod(new_s) > 64:
        continue
      lines.append(f"%{nm} = expand %{cur_name} [{' '.join(map(str, new_s))}]")
      cur_arr = np.broadcast_to(cur_arr, new_s).copy()
    elif op == "reduce_last":
      rop = draw(st.sampled_from(["add", "max", "min"]))
      lines.append(f"%{nm} = reduce %{cur_name} op={rop} pop=1")
      if rop == "add":
        cur_arr = np.sum(cur_arr, axis=-1, dtype=np.int32)
      elif rop == "max":
        cur_arr = np.max(cur_arr, axis=-1).astype(np.int32)
      else:
        cur_arr = np.min(cur_arr, axis=-1).astype(np.int32)
    cur_name = nm

  lines.append(f"%check = assert %{cur_name} {_np_to_uir_lit(cur_arr)}")
  return "\n".join(lines) + "\n"


@settings(max_examples=40, deadline=None)
@given(src=movement_chain())
def test_movement_op_fuzzer(src: str):
  run_uir(src, backend="interp")
  run_uir(src, backend="c")


UIR_FILES_45 = sorted(
  p
  for week in ("week04", "week05")
  for p in (TESTS_ROOT / week).rglob("*.uir")
)


def _outcome(src: str, backend: str) -> str:
  try:
    run_uir(src, backend=backend)
    return "pass"
  except CompileError:
    return "compile-error"
  except AssertFailure:
    return "assert-fail"


@pytest.mark.parametrize("path", UIR_FILES_45, ids=lambda p: str(p.relative_to(TESTS_ROOT)))
def test_week04_05_differential(path: pathlib.Path):
  src = path.read_text()
  r_interp = _outcome(src, "interp")
  r_c = _outcome(src, "c")
  assert r_interp == r_c, f"{path}: interp={r_interp} vs c={r_c}"
