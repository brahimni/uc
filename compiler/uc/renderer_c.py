"""Weeks 3–5: Render Stage 4 LinearProgram / Kernel -> portable C99 source.

Compiles with `clang -O2 -fwrapv -ffp-contract=off -shared -fPIC -lm`.
Guards all C UB traps:
  * INT32_MIN rendered as (-2147483647 - 1)
  * f32 constants rendered with exact C99 hex floats + f suffix
  * f32 max/min propagate NaN (raw fmaxf/fminf drop NaN)
  * i32 div/mod guard INT32_MIN / -1 and INT32_MIN % -1
  * i32 shl uses uint32_t cast to avoid UB on negative left operand
"""
from __future__ import annotations
import itertools
import math
import os
import sys
from uc.dtype import DType, dtypes
from uc.errors import CompileError
from uc.linearize import (
  AccumStmt, AllocStmt, AssertCloseStmt, AssertStmt, ComputeStmt, CopyStmt,
  Kernel, LinearProgram, LoadStmt, LoopStmt, ReduceStmt, ScatterAddStmt, StoreStmt, ZeroStmt,
)
from uc.symbolic import I32_MIN
from uc.uop import Ops, UOp

_PREAMBLE = """\
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline float uc_fmaxf(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}
static inline float uc_fminf(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : fminf(a, b);
}
static inline int32_t uc_idiv(int32_t a, int32_t b) {
  if (a == (-2147483647 - 1) && b == -1) return (-2147483647 - 1);
  return a / b;
}
static inline int32_t uc_imod(int32_t a, int32_t b) {
  if (a == (-2147483647 - 1) && b == -1) return 0;
  return a % b;
}
static inline int32_t uc_shl(int32_t a, int32_t b) {
  return (int32_t)((uint32_t)a << (uint32_t)b);
}
static inline int32_t uc_imax(int32_t a, int32_t b) { return a >= b ? a : b; }
static inline int32_t uc_imin(int32_t a, int32_t b) { return a <= b ? a : b; }
static inline bool uc_feq_assert(float a, float b) {
  return (isnan(a) && isnan(b)) || (a == b);
}
static inline bool uc_isclose(float a, float b, float atol, float rtol) {
  if (isnan(a) && isnan(b)) return true;
  if (isinf(a) && isinf(b)) return (signbit(a) == signbit(b));
  return fabsf(a - b) <= atol + rtol * fabsf(b);
}
static inline float uc_bf16_to_f32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}
static inline uint16_t uc_f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  uint32_t rb = u + 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(rb >> 16);
}
"""


def _ctype(dt: DType) -> str:
  if dt == dtypes.i32: return "int32_t"
  if dt == dtypes.i64: return "int64_t"
  if dt == dtypes.u32: return "uint32_t"
  if dt == dtypes.u16: return "uint16_t"
  if dt == dtypes.bf16: return "uint16_t"
  if dt == dtypes.u8: return "uint8_t"
  if dt == dtypes.i8: return "int8_t"
  if dt == dtypes.f16: return "_Float16"
  if dt == dtypes.f32: return "float"
  if dt == dtypes.bool: return "bool"
  return dt.cname


def _c_const(dt: DType, val) -> str:
  if dt == dtypes.bool:
    return "true" if val else "false"
  if dt == dtypes.i32:
    iv = int(val)
    if iv == I32_MIN:
      return "(-2147483647 - 1)"
    return f"{iv}"
  if dt == dtypes.i64:
    iv = int(val)
    if iv == -(1 << 63):
      return "(-9223372036854775807LL - 1)"
    return f"{iv}LL"
  if dt in (dtypes.u8, dtypes.u16, dtypes.bf16, dtypes.u32):
    return f"{int(val)}u"
  if dt == dtypes.i8:
    return f"(int8_t){int(val)}"
  if dt == dtypes.f16:
    fv = float(val)
    if math.isnan(fv): return "(_Float16)NAN"
    if math.isinf(fv): return "(_Float16)(-INFINITY)" if fv < 0 else "(_Float16)INFINITY"
    return f"(_Float16){fv.hex()}f"
  if dt == dtypes.f32:
    fv = float(val)
    if math.isnan(fv):
      return "NAN"
    if math.isinf(fv):
      return "(-INFINITY)" if fv < 0 else "INFINITY"
    return f"{fv.hex()}f"
  raise CompileError(f"cannot render C literal for {dt}: {val!r}")


def _c_expr(u: UOp, ref) -> str:
  op = u.op
  if op is Ops.CAST:
    sdt, ddt = u.src[0].dtype, u.dtype
    x = ref(u.src[0])
    if sdt == dtypes.bf16:
      xf = f"uc_bf16_to_f32({x})"
      if ddt == dtypes.f32: return xf
      if ddt == dtypes.bool: return f"(({xf}) != 0.0f)"
      return f"(({_ctype(ddt)})({xf}))"
    if ddt == dtypes.bf16:
      return f"uc_f32_to_bf16((float)({x}))"
    if ddt == dtypes.bool:
      return f"(({x}) != 0)"
    if sdt.is_float and ddt.is_int:
      return f"(({_ctype(ddt)})({x}))"
    return f"(({_ctype(ddt)})({x}))"
  if op is Ops.WHERE:
    return f"(({ref(u.src[0])}) ? ({ref(u.src[1])}) : ({ref(u.src[2])}))"
  dt = u.src[0].dtype
  if len(u.src) == 1:
    a = ref(u.src[0])
    if op is Ops.NEG: return f"(-({a}))"
    if op is Ops.NOT: return f"(!({a}))"
    if op is Ops.SQRT: return f"sqrtf({a})"
    if op is Ops.EXP2: return f"exp2f({a})"
    if op is Ops.LOG2: return f"log2f({a})"
    if op is Ops.SIN: return f"sinf({a})"
    if op is Ops.RECIP: return f"(1.0f / ({a}))"
  else:
    a, b = ref(u.src[0]), ref(u.src[1])
    if op is Ops.ADD: return f"(({a}) + ({b}))"
    if op is Ops.SUB: return f"(({a}) - ({b}))"
    if op is Ops.MUL: return f"(({a}) * ({b}))"
    if op is Ops.DIV:
      return f"uc_idiv({a}, {b})" if dt == dtypes.i32 else f"(({a}) / ({b}))"
    if op is Ops.MOD: return f"uc_imod({a}, {b})" if dt == dtypes.i32 else f"(({a}) % ({b}))"
    if op is Ops.MAX:
      if dt == dtypes.i32: return f"uc_imax({a}, {b})"
      if dt.is_int: return f"(({a}) >= ({b}) ? ({a}) : ({b}))"
      if dt == dtypes.f16: return f"(_Float16)uc_fmaxf((float)({a}), (float)({b}))"
      return f"uc_fmaxf({a}, {b})"
    if op is Ops.MIN:
      if dt == dtypes.i32: return f"uc_imin({a}, {b})"
      if dt.is_int: return f"(({a}) <= ({b}) ? ({a}) : ({b}))"
      if dt == dtypes.f16: return f"(_Float16)uc_fminf((float)({a}), (float)({b}))"
      return f"uc_fminf({a}, {b})"
    if op is Ops.CMPLT: return f"(({a}) < ({b}))"
    if op is Ops.CMPEQ: return f"(({a}) == ({b}))"
    if op is Ops.CMPNE: return f"(({a}) != ({b}))"
    if op is Ops.AND:
      return f"(({a}) & ({b}))" if dt.is_int else f"(({a}) && ({b}))"
    if op is Ops.OR:
      return f"(({a}) | ({b}))" if dt.is_int else f"(({a}) || ({b}))"
    if op is Ops.XOR:
      return f"(({a}) ^ ({b}))" if dt.is_int else f"(({a}) != ({b}))"
    if op is Ops.SHL: return f"uc_shl({a}, {b})"
    if op is Ops.SHR: return f"(({a}) >> ({b}))"
  raise CompileError(f"cannot render C op {op.name} on {dt}")


def _emit_body(stmts: list, indent: str, body_lines: list[str], inits: list[str],
               buf_name: dict[int, str], names: dict[UOp, str], ctr, fail_stmt) -> None:
  def get_name(u: UOp) -> str:
    if u not in names:
      names[u] = f"v{next(ctr)}"
    return names[u]

  def ref(u: UOp) -> str:
    if u.op is Ops.CONST:
      return _c_const(u.dtype, u.arg)
    return get_name(u)

  for st in stmts:
    if isinstance(st, AllocStmt):
      a = st.alloc
      ct = _ctype(a.dtype)
      bn = buf_name[a.id]
      body_lines.append(f"{indent}{bn} = ({ct}*)calloc({a.size}, sizeof({ct}));")
      if st.init is not None:
        vals = ", ".join(_c_const(a.dtype, v) for v in st.init)
        inits.append(f"static const {ct} init_{a.id}[{a.size}] = {{{vals}}};")
        body_lines.append(f"{indent}memcpy({bn}, init_{a.id}, {a.size} * sizeof({ct}));")
    elif isinstance(st, CopyStmt):
      a, src = st.dst, st.src
      ct = _ctype(a.dtype)
      body_lines.append(f"{indent}{buf_name[a.id]} = ({ct}*)malloc({a.size} * sizeof({ct}));")
      body_lines.append(f"{indent}memcpy({buf_name[a.id]}, {buf_name[src.id]}, {a.size} * sizeof({ct}));")
    elif isinstance(st, LoadStmt):
      ct = _ctype(st.out.dtype)
      body_lines.append(f"{indent}{ct} {get_name(st.out)} = {buf_name[st.alloc.id]}[{ref(st.idx)}];")
    elif isinstance(st, StoreStmt):
      body_lines.append(f"{indent}{buf_name[st.alloc.id]}[{ref(st.idx)}] = {ref(st.val)};")
    elif isinstance(st, ZeroStmt):
      ct = _ctype(st.alloc.dtype)
      body_lines.append(f"{indent}memset({buf_name[st.alloc.id]}, 0, {st.alloc.size} * sizeof({ct}));")
    elif isinstance(st, ScatterAddStmt):
      body_lines.append(f"{indent}{buf_name[st.alloc.id]}[{ref(st.idx)}] += {ref(st.val)};")
    elif isinstance(st, ComputeStmt):
      ct = _ctype(st.out.dtype)
      body_lines.append(f"{indent}{ct} {get_name(st.out)} = {_c_expr(st.out, ref)};")
    elif isinstance(st, LoopStmt):
      rn = get_name(st.range_uop)
      body_lines.append(f"{indent}for (int32_t {rn} = 0; {rn} < {st.bound}; {rn}++) {{")
      _emit_body(st.body, indent + "  ", body_lines, inits, buf_name, names, ctr, fail_stmt)
      body_lines.append(f"{indent}}}")
    elif isinstance(st, ReduceStmt):
      ct = _ctype(st.out.dtype)
      body_lines.append(f"{indent}{ct} {get_name(st.out)} = {ref(st.init)};")
      _emit_body(st.body, indent, body_lines, inits, buf_name, names, ctr, fail_stmt)
    elif isinstance(st, AccumStmt):
      an = get_name(st.acc)
      vn = ref(st.val)
      dt = st.acc.dtype
      if st.rop == "add":
        body_lines.append(f"{indent}{an} = {an} + ({vn});")
      elif st.rop == "mul":
        body_lines.append(f"{indent}{an} = {an} * ({vn});")
      elif st.rop == "max":
        if dt == dtypes.i32: body_lines.append(f"{indent}{an} = uc_imax({an}, {vn});")
        elif dt.is_int: body_lines.append(f"{indent}{an} = ({an} >= ({vn}) ? {an} : ({vn}));")
        elif dt == dtypes.f16: body_lines.append(f"{indent}{an} = (_Float16)uc_fmaxf((float){an}, (float)({vn}));")
        else: body_lines.append(f"{indent}{an} = uc_fmaxf({an}, {vn});")
      else:
        if dt == dtypes.i32: body_lines.append(f"{indent}{an} = uc_imin({an}, {vn});")
        elif dt.is_int: body_lines.append(f"{indent}{an} = ({an} <= ({vn}) ? {an} : ({vn}));")
        elif dt == dtypes.f16: body_lines.append(f"{indent}{an} = (_Float16)uc_fminf((float){an}, (float)({vn}));")
        else: body_lines.append(f"{indent}{an} = uc_fminf({an}, {vn});")
    elif isinstance(st, AssertStmt):
      if len(st.args) == 1:
        cond = ref(st.args[0])
      elif st.args[0].dtype == dtypes.f32:
        cond = f"uc_feq_assert({ref(st.args[0])}, {ref(st.args[1])})"
      else:
        cond = f"(({ref(st.args[0])}) == ({ref(st.args[1])}))"
      body_lines.append(f"{indent}if (!({cond})) {{ {fail_stmt(st.line)} }}")
    elif isinstance(st, AssertCloseStmt):
      atol_s = _c_const(dtypes.f32, st.atol)
      rtol_s = _c_const(dtypes.f32, st.rtol)
      body_lines.append(
        f"{indent}if (!uc_isclose({ref(st.a)}, {ref(st.b)}, {atol_s}, {rtol_s})) {{ {fail_stmt(st.line)} }}"
      )


def render_c(prog: LinearProgram) -> str:
  """Render a Stage 4 LinearProgram into standalone C99 source exporting `int uc_main(void)`."""
  inits: list[str] = []
  body_lines: list[str] = []
  buf_name = {a.id: f"b{i}" for i, a in enumerate(prog.allocs)}
  for a in prog.allocs:
    body_lines.append(f"  {_ctype(a.dtype)} *{buf_name[a.id]} = NULL;")
  _emit_body(
    prog.body, "  ", body_lines, inits, buf_name, {}, itertools.count(),
    lambda line: f"rc = {line}; goto cleanup;",
  )
  body_lines.append("cleanup:")
  for a in prog.allocs:
    body_lines.append(f"  free({buf_name[a.id]});")
  body_lines.append("  return rc;")

  parts = [_PREAMBLE]
  if inits:
    parts.append("\n".join(inits) + "\n")
  parts.append("int uc_main(void) {\n  int rc = 0;\n" + "\n".join(body_lines) + "\n}\n")
  src = "\n".join(parts)

  if int(os.environ.get("DEBUG", "0")) >= 2:
    print("=== DEBUG=2 Generated C ===", file=sys.stderr)
    print(src, file=sys.stderr)
  return src


def render_kernel_c(kernel: Kernel) -> str:
  """Render a Stage 4 Kernel into alpha-normalized C99 source exporting `int uc_kernel(void **args)`."""
  body_lines: list[str] = []
  buf_name = {a.id: f"b{i}" for i, a in enumerate(kernel.params)}
  for i, a in enumerate(kernel.params):
    ct = _ctype(a.dtype)
    body_lines.append(f"  {ct} *{buf_name[a.id]} = ({ct}*)args[{i}];")
  _emit_body(
    kernel.body, "  ", body_lines, [], buf_name, {}, itertools.count(),
    lambda line: f"return {line};",
  )
  body_lines.append("  return 0;")
  src = _PREAMBLE + f"\nint uc_kernel(void **args) {{\n" + "\n".join(body_lines) + "\n}\n"

  if int(os.environ.get("DEBUG", "0")) >= 2:
    print(f"=== DEBUG=2 Kernel {kernel.name} ===", file=sys.stderr)
    print(src, file=sys.stderr)
  return src
